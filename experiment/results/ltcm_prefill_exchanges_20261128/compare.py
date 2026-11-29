"""Compare same-build pure Prefill runs and summarize the common exchange path."""
from collections import Counter, defaultdict
import csv
import filecmp
import json
from pathlib import Path
import re
import struct
import sys

campaign = Path(__file__).resolve().parent
sys.path.insert(0, str(campaign.parents[2] / 'scripts' / 'ltcm_profile'))
from role_attribution import task_image, tensor_for
from timeline import summarize


def group_for(name):
    name = re.sub(r'^prefill\.l\d+\.', '', name)
    if re.fullmatch(r'head\d+', name):
        return 'head_join'
    if re.fullmatch(r'head\d+\.q\d+\..+', name):
        return 'attention_' + name.rsplit('.', 1)[1]
    if re.fullmatch(r'l\d+\.h\d+\.[KV]', name):
        return 'kv_' + name[-1].lower()
    return name.removeprefix('prefill.')


def read_csv(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def audit(shape):
    reference = campaign / f's{shape}-control'
    candidate = campaign / f's{shape}-global'
    paths = {'control': reference, 'candidate': candidate}
    for path in paths.values():
        if not (path / 'tu_utilization.json').is_file():
            return None
    summaries = {name: summarize(path) for name, path in paths.items()}
    control, result = summaries.values()
    assert control['libraries'] == result['libraries']
    assert control['decode_steps'] == result['decode_steps'] == 0
    assert control['prefill_tu_busy_cycles'] == result['prefill_tu_busy_cycles']
    assert (reference / 'program.bin').samefile(candidate / 'program.bin')
    assert (reference / 'golden.bin').samefile(candidate / 'golden.bin')
    for path in paths.values():
        assert not list(path.glob('hbm_*node*.bin'))
    for name in ('schedule.bin', 'residency.bin', 'ltcm_objects.bin', 'ltcm_ffn_groups.bin',
                 'ltcm_attention_continuations.bin', 'resolved_network.json', 'ltcm_peer_activations.bin'):
        assert filecmp.cmp(reference / name, candidate / name, shallow=False), name

    manifest = json.loads((candidate / 'manifest.json').read_text())
    checks = sorted(manifest['checks'], key=lambda tensor: tensor['address'])
    addresses = [tensor['address'] for tensor in checks]
    _, tasks = task_image(candidate)
    traffic = defaultdict(Counter)
    for name, path in paths.items():
        for row, timing in zip(read_csv(path / 'trace.csv'),
                               read_csv(path / 'trace.csv.tasks.csv'), strict=True):
            assert row['worker'] == timing['worker'] and row['end_cycle'] == timing['retire_cycle']
            tensor = tensor_for(int(timing['output_address']), checks, addresses)
            role = group_for(tensor['name']) if tensor else 'other'
            for key in ('hbm_read_bytes', 'hbm_write_bytes'):
                traffic[role][f'{name}_{key}'] += int(row[key])
    sources = defaultdict(Counter)
    rejects = Counter()
    data = read_csv(candidate / 'trace.csv.ltcm.csv.exchanges.csv')
    assert len(data) == manifest['dataflow']['ltcm_prefill_exchanges']
    for row in data:
        task = tasks[int(row['producer'])]
        tensor = tensor_for(task[6], checks, addresses)
        counters = sources[group_for(tensor['name'])]
        counters['planned'] += 1
        if row['state'] == 'ltcm':
            assert 0 < int(row['grant_cycle']) <= int(row['publish_cycle']) <= int(row['close_cycle'])
            counters['admitted'] += 1
            counters['payload_bytes'] += int(row['payload_bytes'])
            counters['retained_hbm_output_bytes' if int(row['keep_hbm']) else 'elided_hbm_output_bytes'] += int(row['bytes'])
        else:
            assert row['state'] == 'hbm' and row['reason'] and int(row['payload_bytes']) == 0
            counters[row['reason']] += 1
            rejects[row['reason']] += 1
    for name, path in paths.items():
        groups = read_csv(path / 'trace.csv.ltcm.csv.peer.csv')
        summaries[name]['ffn_peer_groups'] = sum(row['state'] == 'ltcm' for row in groups)
        summaries[name]['ffn_peer_payload_bytes'] = sum(int(row['payload_bytes']) for row in groups)
    admission = read_csv(candidate / 'trace.csv.admission.csv')
    failed_peer = next((row for row in admission if row['path'] == 'peer_activation'
                        and row['event'] == 'reserve' and row['result'] == 'pages'), None)
    overlap_pages = Counter()
    if failed_peer:
        pivot = int(failed_peer['cycle'])
        worker = int(failed_peer['worker'])
        retired = {int(row['task']): int(row['retire_cycle'])
                   for row in read_csv(candidate / 'trace.csv.tasks.csv')}
        admitted = {int(row['producer']): int(row['grant_cycle']) for row in data
                    if row['state'] == 'ltcm'}
        with (candidate / 'ltcm_prefill_exchanges.bin').open('rb') as stream:
            version, count = struct.unpack('<2Q', stream.read(16))
            assert version == 1 and count == len(data)
            for _ in range(count):
                producer, addr, rows, cols, _, _, elem, _, destinations = struct.unpack('<9Q', stream.read(72))
                for _ in range(destinations):
                    dst, r0, r1, c0, c1, count = struct.unpack('<6Q', stream.read(48))
                    readers = struct.unpack(f'<{count}Q', stream.read(count * 8))
                    if dst != worker or admitted.get(producer, pivot + 1) > pivot:
                        continue
                    if pivot >= max(retired[reader] for reader in readers):
                        continue
                    cells = rows * cols if dst == tasks[producer][1] else (r1-r0) * (c1-c0)
                    tensor = tensor_for(addr, checks, addresses)
                    overlap_pages[group_for(tensor['name'])] += (cells * elem + 4095) // 4096
        summaries['candidate']['first_peer_page_failure'] = dict(
            cycle=pivot, worker=worker, active_exchange_pages_by_source=overlap_pages)
    return dict(prompt=shape, **summaries, exchange_objects=len(data),
                exchange_admitted=sum(group['admitted'] for group in sources.values()),
                exchange_payload_bytes=sum(group['payload_bytes'] for group in sources.values()),
                exchange_hbm_output_elided_bytes=sum(group['elided_hbm_output_bytes'] for group in sources.values()),
                exchange_rejections=rejects, sources=sources, traffic_by_producer_role=traffic)


results = [result for shape in (512, 1024) if (result := audit(shape)) is not None]
(campaign / 'summary.json').write_text(json.dumps(results, indent=2) + '\n')
for item in results:
    control, candidate = (item[key] for key in ('control', 'candidate'))
    print(item['prompt'], control['ttft_cycles'], candidate['ttft_cycles'],
          item['exchange_admitted'], item['exchange_objects'], dict(item['exchange_rejections']))
