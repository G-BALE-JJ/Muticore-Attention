"""Validate the paired Prefill comparison and account for direct activation transfers."""
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import re
import sys

campaign = Path(__file__).resolve().parent
sys.path.insert(0, str(campaign.parents[2] / 'scripts' / 'ltcm_profile'))
from role_attribution import task_image, tensor_for
from timeline import quantiles, summarize
from sst_log import open_sst_log

candidate = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else campaign / 's512-peer'
control = candidate.parent / 's512-control'
frozen = campaign.parent / 'ltcm_dma_landing_reuse_20261128' / 's512-reuse'


def table(path, name):
    with (path / name).open() as stream:
        return list(csv.DictReader(stream))


def json_file(path, name):
    return json.loads((path / name).read_text())


baseline = summarize(control)
trial = summarize(candidate)
for path in (control, candidate):
    for name in ('program.bin', 'golden.bin'):
        assert (path / name).samefile(frozen / name)
    for name in ('schedule.bin', 'residency.bin', 'ltcm_objects.bin', 'ltcm_ffn_groups.bin',
                 'ltcm_attention_continuations.bin', 'resolved_network.json'):
        assert (path / name).read_bytes() == (frozen / name).read_bytes(), name
    assert not list(path.glob('hbm_*node*.bin'))
    validated = json_file(path, 'validation.json')
    assert validated['bitwise_tensors'] == validated['total_tensors']
    assert validated['decode_gemv_tasks'] == 0
assert baseline['libraries'] == trial['libraries']
assert baseline['decode_steps'] == trial['decode_steps'] == 0
assert baseline['prefill_tu_busy_cycles'] == trial['prefill_tu_busy_cycles']

groups = table(candidate, 'trace.csv.ltcm.csv.peer.csv')
assert len(groups) == json_file(candidate, 'manifest.json')['dataflow']['ltcm_peer_activations']
admitted = [row for row in groups if row['state'] == 'ltcm']
assert all(int(row['payload_bytes']) == 1048576 for row in admitted)
attempts = defaultdict(list)
for row in table(candidate, 'trace.csv.admission.csv'):
    if row['path'] == 'peer_activation' and row['event'] == 'reserve':
        attempts[row['task']].append(row['result'])
fallback = Counter(results[-1] for results in attempts.values() if results[-1] != 'granted')
assert len(groups) == len(attempts) and sum(fallback.values()) == len(groups) - len(admitted)
control_neutral = (control / 'trace.csv.tasks.csv').read_bytes() == (frozen / 'trace.csv.tasks.csv').read_bytes()

checks = sorted(json_file(control, 'manifest.json')['checks'], key=lambda t: t['address'])
addresses = [tensor['address'] for tensor in checks]
descriptors = task_image(control)[1]
admitted_readers = {int(row[key]) for row in admitted for key in ('reader0', 'reader1')}


def traffic(path):
    roles = {}
    counters = defaultdict(Counter)
    tasks = {}
    for task, raw in zip(table(path, 'trace.csv.tasks.csv'), table(path, 'trace.csv'), strict=True):
        assert task['retire_cycle'] == raw['end_cycle'] and task['worker'] == raw['worker']
        task_id = int(task['task'])
        tasks[task_id] = {key: int(value) for key, value in task.items()}
        tensor = tensor_for(int(task['output_address']), checks, addresses)
        if not tensor or not re.fullmatch(r'prefill\.l\d+\.(gate|up|swiglu|down)', tensor['name']):
            continue
        if descriptors[task_id][3] not in (1, 2):
            continue
        role = tensor['name'].rsplit('.', 1)[1]
        role = 'admitted_down' if task_id in admitted_readers else role
        roles[task_id] = role
        counters[role].update(read_bytes=int(raw['hbm_read_bytes']), write_bytes=int(raw['hbm_write_bytes']),
                              worker_cycles=int(task['worker_end_cycle']) - int(task['worker_start_cycle']))
    path_cycles = Counter()
    task, = (task for task in tasks.values() if task['kind'] == 6)
    elapsed = task['retire_cycle'] - 1
    while True:
        role = roles.get(task['task'], 'other')
        start = task['ready_cycle'] or 1
        path_cycles[role] += task['retire_cycle'] - start
        if not task['ready_cycle']:
            break
        task = tasks[task['last_dependency']]
    assert sum(path_cycles.values()) == elapsed
    with open_sst_log(path) as stream:
        for line in stream:
            if line.startswith('[GEMM_WINDOW_FLOW]'):
                fields = dict(re.findall(r'(\w+)=([^\s]+)', line))
                role = roles.get(int(fields['epoch']))
                if role:
                    counters[role].update({key: int(fields[key]) for key in
                                            ('phase_load', 'wait_b_dma', 'wait_b_gm', 'wait_a')})
    for row in admitted:
        if path == candidate:
            for key in ('reader0', 'reader1'):
                assert int(row['last_write_ack_cycle']) <= tasks[int(row[key])]['worker_start_cycle']
    return dict(ffn=counters, critical_path=path_cycles)


comparison = dict(control_neutral=control_neutral, planned_groups=len(groups),
                  admitted_groups=len(admitted), fallback=fallback,
                  peer_payload_bytes=sum(int(row['payload_bytes']) for row in admitted),
                  group_grant_to_landing_cycles=quantiles(
                      int(row['last_write_ack_cycle']) - int(row['grant_cycle']) for row in admitted),
                  baseline=baseline, candidate=trial,
                  baseline_traffic=traffic(control), candidate_traffic=traffic(candidate))
(candidate.parent / 'summary.json').write_text(json.dumps(comparison, indent=2) + '\n')
