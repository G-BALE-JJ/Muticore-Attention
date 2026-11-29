"""Compare pure Prefill runs with identical HBM inputs and different FFN schedules."""
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import re
import struct
import sys

campaign = Path(__file__).resolve().parent
sys.path.insert(0, str(campaign.parents[2] / 'scripts' / 'ltcm_profile'))
from role_attribution import task_image, tensor_for
from timeline import quantiles, summarize
from sst_log import open_sst_log


def initial_image_hash(path):
    digest = hashlib.sha256()
    with (path / 'program.bin').open('rb') as stream:
        _, _, _, size = struct.unpack('<4Q', stream.read(32))
        while size:
            block = stream.read(min(size, 4 << 20))
            if not block:
                raise ValueError(f'Truncated HBM input in {path}')
            size -= len(block)
            digest.update(block)
    return digest.hexdigest()


def ffn_detail(path):
    manifest = json.loads((path / 'manifest.json').read_text())
    _, descriptors = task_image(path)
    checks = sorted(manifest['checks'], key=lambda t: t['address'])
    addresses = [tensor['address'] for tensor in checks]
    roles = {}
    for task, desc in enumerate(descriptors):
        if desc[3] not in (1, 2):
            continue
        tensor = tensor_for(desc[6], checks, addresses)
        if tensor and re.fullmatch(r'prefill\.l\d+\.(gate|up|swiglu|down)', tensor['name']):
            roles[task] = tensor['name']
    summary = defaultdict(Counter)
    with (path / 'trace.csv.tasks.csv').open() as tasks, (path / 'trace.csv').open() as traffic:
        for row, io in zip(csv.DictReader(tasks), csv.DictReader(traffic), strict=True):
            assert (row['worker'], row['retire_cycle']) == (io['worker'], io['end_cycle'])
            task = int(row['task'])
            if task in roles:
                stats = summary[roles[task]]
                stats.update(tasks=1, service_cycles=int(row['worker_end_cycle']) - int(row['worker_start_cycle']),
                             hbm_read_bytes=int(io['hbm_read_bytes']), hbm_write_bytes=int(io['hbm_write_bytes']))
                if roles[task].endswith('.down') and int(io['hbm_write_bytes']):
                    stats['tasks_writing_hbm'] += 1
    lifetime = []
    if (path / 'trace.csv.ltcm.csv.windows.csv').exists():
        with (path / 'trace.csv.ltcm.csv.windows.csv').open() as stream:
            for row in csv.DictReader(stream):
                reader = int(row['reader'])
                assert roles[reader].endswith('.down')
                if int(row['grant_cycle']):
                    summary[roles[reader]]['resident_windows'] += 1
                    lifetime.append(int(row['free_cycle']) - int(row['grant_cycle']))
    with open_sst_log(path) as stream:
        for line in stream:
            if not line.startswith('[GEMM_WINDOW_FLOW]'):
                continue
            fields = dict(re.findall(r'(\w+)=([^\s]+)', line))
            task = int(fields['epoch'])
            if task in roles:
                stats = summary[roles[task]]
                stats.update({key: int(fields[key]) for key in
                              ('phase_load', 'wait_b_dma', 'wait_b_gm', 'phase_matrix')})
    with (path / 'trace.csv.admission.csv').open() as stream:
        admission = Counter(row['result'] for row in csv.DictReader(stream)
                            if row['path'] == 'consumer_window' and row['event'] == 'reserve')
    return dict(stages=summary, consumer_window_attempts=admission,
                window_grant_to_free_cycles=quantiles(lifetime))


archive = campaign.parent / 'ltcm_dma_landing_reuse_20261128'
results = []
for shape in (512, 1024):
    baseline = archive / f's{shape}-reuse'
    candidate = campaign / f's{shape}-rows32'
    if not (candidate / 'tu_utilization.json').exists():
        continue
    control = summarize(baseline)
    trial = summarize(candidate)
    assert control['decode_steps'] == trial['decode_steps'] == 0
    assert (baseline / 'golden.bin').samefile(candidate / 'golden.bin')
    assert initial_image_hash(baseline) == initial_image_hash(candidate)
    assert control['libraries'] == trial['libraries']
    assert control['te_partial_c_sram'] == trial['te_partial_c_sram']
    assert json.loads((baseline / 'resolved_network.json').read_text()) == json.loads(
        (candidate / 'resolved_network.json').read_text())
    for run, summary in ((baseline, control), (candidate, trial)):
        summary['ffn_detail'] = ffn_detail(run)
    results.append(dict(prompt=shape, baseline=control, candidate=trial))
(campaign / 'summary.json').write_text(json.dumps(results, indent=2) + '\n')
