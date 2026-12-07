"""Attribute archived Prefill latency using task, GEMM, and array traces."""
from bisect import bisect_right
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
ARCHIVE = HERE.parent / 'ltcm_exchange_window_20261129'
sys.path[:0] = [str(ROOT / 'scripts/ltcm_profile'), str(ROOT / 'experiment')]
from role_attribution import tensor_for
from sst_log import open_sst_log

PHASES = ('load', 'restore', 'acquire', 'matrix', 'scatter', 'launch', 'drain', 'output', 'finish')
WINDOW_FIELDS = ['phase_' + phase for phase in PHASES] + [
    'active_cycles', 'wait_b_dma', 'wait_b_gm', 'wait_a', 'wait_array', 'wait_output',
    'output_pending', 'output_compute_overlap',
]
DIAGNOSTIC_FIELDS = ('local_read', 'local_write', 'group_program', 'group_compute', 'transfer_overlap', 'group_overlap')
CHAIN_FIELDS = ('tasks', 'ready_to_dispatch', 'dispatch_to_worker', 'worker_service', 'worker_to_retire',
                'total', 'tu_any_mac', 'tu_no_mac', 'sfu_operation_service', 'sfu_other_worker_cycles',
                'hbm_read_bytes', 'hbm_write_bytes')


def load(path):
    return json.loads(path.read_text())


def csv_out(path, rows):
    rows = list(rows)
    if rows:
        with path.open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=dict.fromkeys(key for row in rows for key in row))
            writer.writeheader()
            writer.writerows(rows)


def fields(line):
    return {k: int(v) for k, v in re.findall(r'(\w+)=(\d+)(?=\s|$)', line)}


def classify(name, kind, operation):
    if kind == 6:
        return 'argmax'
    if kind == 8:
        layer = re.search(r'(?:^|\.)l(\d+)\.', name)
        return f'l{layer[1]}.kv_write' if layer else 'kv_write'
    if name.startswith('prefill.logit'):
        return 'logits'
    match = re.fullmatch(r'prefill\.l(\d+)\.(.+)', name)
    if match:
        layer, suffix = match.groups()
        if suffix.startswith('head'):
            suffix = {'p': 'softmax', 'scale': 'softmax', 'old': 'attn_old',
                      'out': 'attn_update', 'zero': 'attn_zero'}.get(suffix.rsplit('.', 1)[-1],
                                                                    suffix.rsplit('.', 1)[-1])
            if suffix.startswith('head'):
                suffix = 'attn_head'
        return f'l{layer}.{suffix}'
    if name.startswith('prefill.'):
        return name.removeprefix('prefill.')
    return name or f'task_kind_{kind}_op_{operation}'


class Intervals:
    """Merged intervals with prefix lengths for time-window intersections."""
    def __init__(self, intervals):
        merged = []
        for start, end in sorted(intervals):
            if merged and start <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], end)
            else:
                merged.append([start, end])
        self.starts = [start for start, _ in merged]
        self.ends = [end for _, end in merged]
        self.prefix = [0]
        for start, end in merged:
            self.prefix.append(self.prefix[-1] + end - start)

    def length_until(self, cycle):
        count = bisect_right(self.ends, cycle)
        extra = max(0, cycle - self.starts[count]) if count < len(self.ends) else 0
        return self.prefix[count] + extra

    def overlap(self, start, end):
        return self.length_until(end) - self.length_until(start)


def analyze(path, detailed):
    perf = load(path / 'performance.json')
    start = perf['request_start_cycle']
    token, = perf['token_ready_cycles']
    ttft = token - start
    assert not perf['decode_steps'] and ttft == perf['ttft_cycles']
    checks = sorted(load(path / 'manifest.json')['checks'], key=lambda row: row['address'])
    addresses = [row['address'] for row in checks]
    tasks = {}
    with (path / 'trace.csv.tasks.csv').open() as stream:
        for row in csv.DictReader(stream):
            task = {name: int(value) for name, value in row.items()}
            tensor = tensor_for(task['output_address'], checks, addresses)
            name = tensor['name'] if tensor else ''
            task['tensor'] = name
            task['stage'] = classify(name, task['kind'], task['operation'])
            tasks[task['task']] = task
    task, = (task for task in tasks.values() if task['kind'] == 6 and task['retire_cycle'] == token)
    chain = [task]
    while task['ready_cycle']:
        parent = tasks[task['last_dependency']]
        assert parent['retire_cycle'] == task['ready_cycle']
        task = parent
        chain.append(task)
    chain.reverse()

    gemm_ids = {task['task'] for task in chain if task['kind'] == 1}
    windows = defaultdict(Counter)
    diag = defaultdict(Counter)
    reasons = defaultdict(Counter)
    hbm = []
    gm = []
    compute = defaultdict(list)
    vector = defaultdict(list)
    tick_scale = perf['ticks_per_cycle']
    with open_sst_log(path) as stream:
        for line in stream:
            if line.startswith('[RESOURCE_INTERVAL] domain=array resource=compute ') and detailed:
                tokens = line.split()
                worker = int(tokens[3].split('=')[1])
                begin_tick = int(tokens[8].split('=')[1])
                finish_tick = int(tokens[9].split('=')[1])
                assert tokens[8].startswith('start_tick=') and tokens[9].startswith('done_tick=')
                assert begin_tick % tick_scale == finish_tick % tick_scale == 0 and finish_tick >= begin_tick
                compute[worker].append((begin_tick // tick_scale, finish_tick // tick_scale))
                # Array intervals may represent a group. The official TU utilization uses its separate array-cycle count.
            elif line.startswith('[SFU_VECTOR_OP]') and detailed:
                data = fields(line)
                begin, finish = data['submit_tick'], data['done_tick']
                assert finish >= begin and begin % tick_scale == finish % tick_scale == 0
                vector[data['core'], data['op']].append((begin // tick_scale, finish // tick_scale))
            elif line.startswith('[GEMM_WINDOW_FLOW]'):
                data = fields(line)
                if data['epoch'] in gemm_ids:
                    assert sum(data['phase_' + phase] for phase in PHASES) == data['active_cycles']
                    windows[data['epoch']].update({key: data[key] for key in WINDOW_FIELDS})
            elif line.startswith('[GEMM_WAIT_DIAG]'):
                data = fields(line)
                if data['task'] in gemm_ids:
                    reasons[data['task']].update({key: value for key, value in data.items()
                                                  if key.startswith(('acquire_', 'matrix_'))})
            elif line.startswith('[HYBRID_GEMM_DIAGNOSTIC]'):
                data = fields(line)
                if data['task'] in gemm_ids:
                    diag[data['task']].update({key: data[key] for key in DIAGNOSTIC_FIELDS})
            elif line.startswith('RAMULATOR2_BACKEND_SUMMARY '):
                hbm.append(fields(line))
            elif line.startswith('GOLEM_LOCAL_GM_STATS '):
                gm.append(fields(line))
    busy = {worker: Intervals(intervals) for worker, intervals in compute.items()}
    sfu = {key: Intervals(intervals) for key, intervals in vector.items()}
    sfu_ops = dict(qr=1, kr=1, rms1=2, rms2=2, finalnorm=2, residual1=3, residual2=3, swiglu=6)
    empty = Intervals([])
    with (path / 'trace.csv').open() as stream:
        traffic = {(int(row['worker']), int(row['worker_start_cycle']), int(row['worker_end_cycle']),
                    int(row['end_cycle']), int(row['kind'])):
                   {key: int(row[key]) for key in ('hbm_read_bytes', 'hbm_write_bytes')}
                   for row in csv.DictReader(stream)}
    totals = Counter()
    per_stage = defaultdict(Counter)
    flow_stages = defaultdict(Counter)
    details = []
    for task in chain:
        ready = task['ready_cycle'] or start
        dispatch = task['dispatch_cycle']
        worker_start = task['worker_start_cycle']
        worker_end = task['worker_end_cycle']
        retire = task['retire_cycle']
        assert ready <= dispatch <= worker_start <= worker_end <= retire
        parts = dict(tasks=1, ready_to_dispatch=dispatch - ready, dispatch_to_worker=worker_start - dispatch,
                     worker_service=worker_end - worker_start, worker_to_retire=retire - worker_end,
                     total=retire - ready)
        parts.update(traffic[(task['worker'], worker_start, worker_end, retire, task['kind'])])
        if detailed:
            mac = busy.get(task['worker'], empty).overlap(worker_start, worker_end)
            parts.update(tu_any_mac=mac, tu_no_mac=parts['worker_service'] - mac)
            op = sfu_ops.get(task['stage'].rsplit('.', 1)[-1])
            if op:
                sfu_cycles = sfu.get((task['worker'], op), empty).overlap(worker_start, worker_end)
                parts.update(sfu_operation_service=sfu_cycles,
                             sfu_other_worker_cycles=parts['worker_service'] - sfu_cycles)
        totals.update(parts)
        per_stage[task['stage']].update(parts)
        flow = dict(windows[task['task']]) | dict(diag[task['task']]) | dict(reasons[task['task']])
        if flow:
            flow_stages[task['stage']].update(flow)
        details.append(task | {'effective_ready_cycle': ready} | parts | flow)
    assert totals['total'] == ttft
    assert sum(totals[key] for key in CHAIN_FIELDS[1:5]) == ttft

    all_stages = defaultdict(list)
    for task in tasks.values():
        all_stages[task['stage']].append(task)
    stage_spans = {
        stage: dict(all_tasks=len(rows), first_dispatch_cycle=min(row['dispatch_cycle'] for row in rows),
                    last_retire_cycle=max(row['retire_cycle'] for row in rows),
                    first_worker_cycle=min(row['worker_start_cycle'] for row in rows),
                    last_worker_cycle=max(row['worker_end_cycle'] for row in rows),
                    worker_window_union_cycles=Intervals((row['worker_start_cycle'], row['worker_end_cycle'])
                                                        for row in rows).overlap(start, token))
        for stage, rows in sorted(all_stages.items())
    }

    with (path / 'trace.csv.ltcm.csv').open() as stream:
        claims = [{key: int(value) for key, value in row.items()} for row in csv.DictReader(stream)]
    denom = sum(row['cycles'] for row in claims) * 2 * 1024**2
    with (path / 'trace.csv.admission.csv').open() as stream:
        workspace_denials = [row for row in csv.DictReader(stream)
                             if row['event'] == 'reserve' and row['path'] == 'workspace'
                             and row['result'] != 'granted']
    by_reason = defaultdict(list)
    chain_by_id = {str(task['task']): task for task in details}
    for row in workspace_denials:
        by_reason[row['result']].append(row)
    denials = {}
    for reason, rows in sorted(by_reason.items()):
        occupied = sorted(int(row['occupied_frames']) for row in rows)
        requested_pages = [sum((int(request.split(':')[1]) + 4095) // 4096
                               for request in row['requests'].split('|') if request) for row in rows]
        denied_ids = {row['task'] for row in rows}
        denied_on_chain = denied_ids & chain_by_id.keys()
        denials[reason] = dict(attempts=len(rows),
                              attempts_with_page_count_covering_request=sum(
                                  512 - int(row['occupied_frames']) >= pages
                                  for row, pages in zip(rows, requested_pages)),
                              directory_limit_types=dict(Counter(row['directory_limit'] for row in rows)), tasks=len(denied_ids), chain_tasks=len(denied_on_chain),
                              chain_attempts=sum(row['task'] in denied_on_chain for row in rows),
                              chain_dispatch_wait=sum(chain_by_id[key]['ready_to_dispatch'] for key in denied_on_chain),
                              min_free_pages=512 - occupied[-1],
                              median_free_pages=512 - occupied[len(rows) // 2],
                              max_free_pages=512 - occupied[0],
                              attempts_with_128_free_pages=bisect_right(occupied, 512 - 128))
    hbm_count = sum(row['read_count'] for row in hbm)
    assert len(hbm) == 4 and len(claims) == 16
    tu = load(path / 'tu_utilization.json')['phases']['prefill']
    peak_router = (0, '')
    with (path / 'stats.csv').open() as stream:
        for row in csv.DictReader(stream, skipinitialspace=True):
            if row['StatisticName'] == 'send_bit_count' and row['ComponentName'].startswith('rtr_'):
                peak_router = max(peak_router, (int(row['Sum.u64']), row['ComponentName']))
    return dict(
        ttft=ttft, totals=totals, stages=dict(per_stage), flow_stages=dict(flow_stages), stage_spans=stage_spans,
        requests=dict(
            hbm_read_bytes=sum(row['read_bytes'] for row in hbm), hbm_write_bytes=sum(row['write_bytes'] for row in hbm),
            hbm_hottest_node_bytes_per_cycle=max(row['read_bytes'] + row['write_bytes'] for row in hbm) / ttft,
            hbm_mean_read_accelerator_cycles=sum(row['read_count'] * row['avg_read_latency_cycles'] for row in hbm)
                / hbm_count / 1.25,
            hbm_hottest_node_read_p95_accelerator_cycles=max(row['p95_read_latency_cycles'] for row in hbm) / 1.25,
            noc_hottest_egress_bytes_per_cycle=peak_router[0] / (8 * ttft),
            local_read_queue_max_worker_mean=max(
                row['gmem_local_read_queue_cycles'] / (tick_scale * row['gmem_local_read_requests'])
                for row in gm if row['core'] < 16 and row['gmem_local_read_requests']),
        ),
        mean_sram_allocated_percent=100 * sum(row['claimed_byte_cycles'] for row in claims) / denom,
        mean_sram_requested_percent=100 * sum(row['requested_byte_cycles'] for row in claims) / denom,
        peak_sram_worker_percent=100 * max(row['peak_frames'] for row in claims) / 512,
        run_tu_compute_percent=tu['compute_utilization_percent'], workspace_denials=denials,
    ), details


def main():
    reports = {}
    stage_rows = []
    for shape in (512, 1024):
        for policy in ('delayed', 'estimated', 'reused'):
            name = f's{shape}-{policy}'
            path = ARCHIVE / name
            debug = HERE / name
            log = (debug if (debug / 'trace.csv.tasks.csv').exists() and
                   (debug / 'trace.csv.tasks.csv').read_bytes() == (path / 'trace.csv.tasks.csv').read_bytes()
                   and (debug / 'validation.json').exists() else path)
            report, details = analyze(log, detailed=policy == 'reused')
            reports[name] = report
            print(name, report['ttft'], len(details), flush=True)
            if policy == 'reused':
                csv_out(HERE / f'{name}_critical_tasks.csv', details)
                for stage, span in report['stage_spans'].items():
                    parts = dict.fromkeys(CHAIN_FIELDS, 0) | report['stages'].get(stage, {})
                    stage_rows.append(dict(run=name, stage=stage) | span | parts | report['flow_stages'].get(stage, {}))
    csv_out(HERE / 'operator_cycles.csv', stage_rows)
    (HERE / 'latency.json').write_text(json.dumps(reports, indent=2) + '\n')


if __name__ == '__main__':
    main()
