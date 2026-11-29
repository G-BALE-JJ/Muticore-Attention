"""Close the latest-predecessor chain and annotate it with measured task phases."""
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import re
import struct
import sys

campaign = Path(__file__).resolve().parent
sys.path.insert(0, str(campaign.parents[2] / 'scripts' / 'ltcm_profile'))
from role_attribution import logical_role, tensor_for
sys.path.insert(0, str(campaign.parents[2] / 'experiment'))
from sst_log import open_sst_log

frozen = campaign.parent / 'ltcm_dma_landing_reuse_20261128'


def load(path):
    return json.loads(path.read_text())


def integer_fields(line):
    return {name: int(value) for name, value in re.findall(r'([\w]+)=(\d+)(?: |$)', line.strip())}


def chain_report(path):
    performance = load(path / 'performance.json')
    start = performance['request_start_cycle']
    first_token, = performance['token_ready_cycles']
    elapsed = first_token - start
    with (path / 'trace.csv.tasks.csv').open() as stream:
        tasks = {}
        for row in csv.DictReader(stream):
            task = {name: int(value) for name, value in row.items()}
            tasks[task['task']] = task
    terminal, = (task for task in tasks.values() if task['kind'] == 6 and task['retire_cycle'] == first_token)
    chain = [terminal]
    while chain[-1]['ready_cycle']:
        parent = tasks[chain[-1]['last_dependency']]
        assert parent['retire_cycle'] == chain[-1]['ready_cycle']
        chain.append(parent)
    chain.reverse()

    checks = sorted(load(path / 'manifest.json')['checks'], key=lambda tensor: tensor['address'])
    addresses = [tensor['address'] for tensor in checks]
    totals = Counter()
    stages = defaultdict(Counter)
    gemm_chain = {}
    down_ids = set()
    for task in chain:
        task_id = task['task']
        tensor = tensor_for(task['output_address'], checks, addresses)
        name = tensor['name'] if tensor else ''
        role = logical_role(name, task['kind'])
        tail = name.rsplit('.', 1)[-1]
        layer = re.search(r'\.l(\d+)\.', name)
        if tail in {'gate', 'up', 'down', 'rms1', 'rms2', 'wo', 'logits'} or (tail == 'norm' and task['kind'] != 1):
            role = tail
        elif name.startswith('prefill.logit'):
            role = 'logits'
        elif name == 'prefill.finalnorm':
            role = 'final_norm'
        stage = f'l{layer[1]}.{role}' if layer else role

        ready = task['ready_cycle'] or start
        dispatch = task['dispatch_cycle']
        worker_start = task['worker_start_cycle']
        worker_end = task['worker_end_cycle']
        retire = task['retire_cycle']
        entry = Counter(worker_service=worker_end - worker_start,
                        ready_to_dispatch=dispatch - ready,
                        manager_links=(worker_start - dispatch) + (retire - worker_end),
                        tasks=1)
        totals.update(entry)
        stages[stage].update(entry)
        if task['kind'] == 1:
            gemm_chain[task_id] = dict(stage=stage, name=name, task=task_id, worker=task['worker'],
                                       worker_service=entry['worker_service'])
        if tail == 'down':
            down_ids.add(task_id)
    assert totals['worker_service'] + totals['ready_to_dispatch'] + totals['manager_links'] == elapsed

    with (path / 'program.bin').open('rb') as image:
        _, _, _, initial = struct.unpack('<4Q', image.read(32))
        descriptor = struct.Struct('<40Q')
        for task_id in down_ids:
            image.seek(32 + initial + descriptor.size * task_id)
            task = descriptor.unpack(image.read(descriptor.size))
            source, rows, columns, reduction, row_stride, column_stride = (task[i] for i in (4, 7, 8, 9, 10, 11))
            assert task[3] == 1 and column_stride == 2
            nodes_per_tile = Counter()
            for k in range(0, reduction, 64):
                nodes = set()
                width = min(64, reduction - k) * 2
                for row in range(rows):
                    a = source + row * row_stride + k * column_stride
                    nodes.update(page % 4 for page in range(a // 4096, (a + width - 1) // 4096 + 1))
                nodes_per_tile[len(nodes)] += 1
            gemm_chain[task_id]['a_fallback_layout'] = dict(
                rows=rows, columns=columns, reduction=reduction, row_stride_bytes=row_stride,
                row_fragment_bytes=min(64, reduction) * 2, hbm_nodes_per_tile_histogram=nodes_per_tile)

    flows = defaultdict(list)
    reasons = defaultdict(list)
    gemm = defaultdict(list)
    gm = {}
    hbm = []
    with open_sst_log(path) as stream:
        for line in stream:
            if line.startswith('[GEMM_WINDOW_FLOW]'):
                data = integer_fields(line)
                if data['epoch'] in gemm_chain:
                    flows[data['epoch']].append(data)
            elif line.startswith('[GEMM_WAIT_DIAG]'):
                data = integer_fields(line)
                if data['task'] in gemm_chain:
                    reasons[data['task']].append(data)
            elif line.startswith('[HYBRID_GEMM_DIAGNOSTIC]'):
                data = integer_fields(line)
                if data['task'] in gemm_chain:
                    gemm[data['task']].append(data)
            elif line.startswith('GOLEM_LOCAL_GM_STATS '):
                data = integer_fields(line)
                gm[data.pop('core')] = data
            elif line.startswith('RAMULATOR2_BACKEND_SUMMARY '):
                hbm.append(integer_fields(line))

    window_totals = defaultdict(Counter)
    phase_fields = 'phase_load phase_restore phase_acquire phase_matrix phase_scatter phase_launch phase_drain phase_output phase_finish'.split()
    for task_id, data in gemm_chain.items():
        if task_id not in flows:
            continue
        fields = phase_fields + 'wait_b_dma wait_b_gm wait_a wait_array wait_output'.split()
        flow = Counter()
        for entry in flows[task_id]:
            assert sum(entry[name] for name in phase_fields) == entry['active_cycles']
            flow.update({name: entry[name] for name in fields})
        published = gemm[task_id]
        if published:
            flow['group_program'] = sum(entry['group_program'] for entry in published)
        if reasons[task_id]:
            for entry in reasons[task_id]:
                flow.update({name: value for name, value in entry.items() if name.startswith(('acquire_', 'matrix_'))})
            assert sum(value for name, value in flow.items() if name.startswith('acquire_')) == flow['phase_acquire']
            assert sum(value for name, value in flow.items() if name.startswith('matrix_')) == flow['phase_matrix']
        window_totals[data['stage']].update(flow)
        if task_id in down_ids:
            data['window_flow'] = dict(flow)
    tu = load(path / 'tu_utilization.json')['phases']['prefill']
    config = load(path / 'probe.json') if (path / 'probe.json').exists() else {'local_bytes_per_cycle': 256}
    gm_bounds = {
        f'max_worker_{direction}_service_percent_lower_bound': max(
            100 * (entry[f'gmem_local_{direction}_bytes'] / config['local_bytes_per_cycle']
                   + 2 * entry[f'gmem_local_{direction}_requests']) / elapsed
            for core, entry in gm.items() if core < tu['total_tus'] // 64)
        for direction in ('read', 'write')
    }
    gemm_stages = [stage for stage in stages if stage.endswith(('.gate', '.up', '.down'))]
    aggregate = Counter()
    for stage in gemm_stages:
        aggregate.update(window_totals[stage])
    device_clock = float(config.get('hbm_clock', '1.25GHz').removesuffix('GHz'))
    hbm_request_count = sum(node['read_count'] for node in hbm)
    gm_worker = [entry for core, entry in gm.items() if core < tu['total_tus'] // 64]
    with (path / 'trace.csv.ltcm.csv').open() as stream:
        claims = list(csv.DictReader(stream))
    with (path / 'stats.csv').open() as stream:
        hottest_router_output = max(
            (int(row['Sum.u64']), row['ComponentName'], row['StatisticSubId'])
            for row in csv.DictReader(stream, skipinitialspace=True)
            if row['StatisticName'] == 'send_bit_count' and row['ComponentName'].startswith('rtr_'))
    return dict(
        cycles=elapsed, path=totals, stage_service=stages, window_flow=window_totals,
        critical_ffn_gemm_service_cycles=sum(stages[stage]['worker_service'] for stage in gemm_stages),
        critical_ffn_gemm_flow=aggregate,
        sram_claimed_percent=100 * sum(int(row['claimed_byte_cycles']) for row in claims)
                            / (2 * 1024**2 * sum(int(row['cycles']) for row in claims)),
        down_tasks=[data for task_id, data in gemm_chain.items() if task_id in down_ids],
        tu_occupancy_percent=tu['compute_utilization_percent'],
        hbm_read_bytes=sum(node['read_bytes'] for node in hbm),
        hbm_write_bytes=sum(node['write_bytes'] for node in hbm),
        hbm_total_bytes_per_cycle=sum(node['read_bytes'] + node['write_bytes'] for node in hbm) / elapsed,
        hbm_read_latency_mean_cycles=sum(node['read_count'] * node['avg_read_latency_cycles'] for node in hbm)
                                   / (hbm_request_count * device_clock),
        hbm_read_latency_max_node_p95_cycles=max(node['p95_read_latency_cycles'] for node in hbm) / device_clock,
        hbm_hottest_node_bytes_per_cycle=max(node['read_bytes'] + node['write_bytes'] for node in hbm) / elapsed,
        hottest_router_output_bytes_per_cycle=hottest_router_output[0] / (8 * elapsed),
        hottest_router_output=hottest_router_output[1:],
        local_port_service=gm_bounds,
        local_read_queue_mean_max_worker_cycles=max(row['gmem_local_read_queue_cycles']
                                                    / (1000 * row['gmem_local_read_requests'])
                                                    for row in gm_worker),
        all_allocator_pages_and_entries_returned=(
            all(int(row['claimed_frames_end']) == 0 and int(row['allocations']) == int(row['closes'])
                for row in claims)),
        bitwise_tensors=load(path / 'validation.json')['bitwise_tensors'],
    )


paths = [frozen / name for name in ('s512-reuse', 's1024-reuse')]
paths += [path for path in sorted(campaign.glob('s512-*')) if (path / 'tu_utilization.json').exists()]
reports = {path.name: chain_report(path) for path in paths}
(campaign / 'summary.json').write_text(json.dumps(reports, indent=2) + '\n')
