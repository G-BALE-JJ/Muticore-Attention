"""Audit the verified Prefill runs from input admission to token completion."""

from bisect import bisect_right
from collections import Counter, defaultdict
import csv
import gzip
import json
from pathlib import Path
from statistics import median
import struct

HERE = Path(__file__).resolve().parent
GROUPS = {
    'Embedding': ('Embed', 'Embedding'),
    'Norm/Residual': ('RMSNorm', 'Residual/Norm', 'Final Norm', 'RMSNorm 1', 'RMSNorm 2',
                      'Residual 1', 'Residual 2', 'Residual + RMSNorm', 'Final RMSNorm'),
    'Q/K/V and Wo': ('Q/K/V', 'Q', 'K', 'V', 'Wo'),
    'RoPE and KV': ('RoPE/KV', 'RoPE Q', 'RoPE K', 'KV copy K', 'KV copy V', 'KV commit'),
    'QK/Softmax/PV': ('QK/Softmax/PV', 'QK', 'Softmax', 'PV', 'Attention scale', 'Attention add'),
    'Attention join': ('Attention join', 'Attention head copy'),
    'FFN': ('Gate/Up/SwiGLU', 'Gate', 'Up', 'SwiGLU', 'Down'),
    'LM Head': ('LM Head',),
    'Argmax': ('Argmax',),
    'Idle': ('Idle',),
}
GROUP_FOR = {part: name for name, parts in GROUPS.items() for part in parts}


def rows(path):
    open_csv = gzip.open if path.suffix == '.gz' else open
    with open_csv(path, 'rt', newline='') as stream:
        yield from csv.DictReader(stream)


def load(path):
    return json.loads(path.read_text())


def operator(label):
    return label[3:] if label.startswith(('L0 ', 'L1 ')) else label


def read_dag(path):
    dag = []
    with path.open('rb') as stream:
        count, = struct.unpack('<Q', stream.read(8))
        for _ in range(count):
            inputs, = struct.unpack('<Q', stream.read(8))
            dag.append(struct.unpack(f'<{inputs}Q', stream.read(8 * inputs)))
        assert not stream.read(1)
    return dag


def resource_windows(path, ttft):
    bands = list(rows(path / 'operator_background.csv'))
    beginnings = [int(band['start_cycle']) for band in bands]
    ltcm = {int(row['cycle']): row for row in rows(path / 'ltcm_utilization.csv')}
    hbm = Counter()
    for row in rows(path / 'hbm_time_series.csv'):
        hbm[int(row['start_cycle'])] += int(row['read_bytes']) + int(row['write_bytes'])
    metrics = defaultdict(Counter)
    for row in rows(path / 'tu_utilization.csv'):
        begin, end = int(row['start_cycle']), int(row['end_cycle'])
        band = bands[bisect_right(beginnings, begin) - 1]
        assert end <= int(band['end_cycle'])
        label = GROUP_FOR[operator(band['dominant_operator_group'])]
        width = end - begin
        metrics[label].update(
            cycles=width,
            tu_percent_cycles=float(row['mean_percent']) * width,
            ltcm_percent_cycles=float(ltcm[begin]['allocated_global_percent']) * width,
            published_byte_cycles=int(ltcm[begin]['published_resident_bytes']) * width,
            hbm_completed_bytes=hbm[begin],
        )
    assert sum(row['cycles'] for row in metrics.values()) == ttft
    idle = sum(100 * row['cycles'] - row['tu_percent_cycles'] for row in metrics.values())
    return {label: dict(
                **row, time_percent=100 * row['cycles'] / ttft,
                tu_mean_percent=row['tu_percent_cycles'] / row['cycles'],
                tu_idle_share_percent=100 * (100 * row['cycles'] - row['tu_percent_cycles']) / idle,
                ltcm_mean_allocated_percent=row['ltcm_percent_cycles'] / row['cycles'],
                ltcm_mean_published_percent=100 * row['published_byte_cycles'] / (32 * 2**20 * row['cycles']),
                hbm_mean_percent=100 * row['hbm_completed_bytes'] / (1280 * row['cycles']))
            for label, row in metrics.items()}


def audit_tasks(path, labels):
    perf = load(path / 'performance.json')
    start, end = perf['request_start_cycle'], perf['token_ready_cycles'][0]
    validation = load(path / 'validation.json')
    assert validation['passed'] and validation['cache_exact']
    assert validation['bitwise_tensors'] == validation['total_tensors']
    tasks = {int(row['task']): {key: int(value) for key, value in row.items()}
             for row in rows(path / 'trace.csv.tasks.csv')}
    dag = read_dag(path / 'schedule.bin')
    assert tasks.keys() == labels.keys() == set(range(len(dag)))
    # A streamed task can issue before all descriptor-level retirements.
    # Its complete input gate is not represented by last_dependency.
    streamed = Counter()
    for task, row in tasks.items():
        if dag[task] and row['dispatch_cycle'] < max(tasks[dep]['retire_cycle'] for dep in dag[task]):
            streamed[labels[task]] += 1

    by_label = defaultdict(list)
    for task, row in tasks.items():
        by_label[labels[task]].append(row)
    milestones = {label: dict(first_dispatch=min(r['dispatch_cycle'] for r in group) - start,
                              last_retire=max(r['retire_cycle'] for r in group) - start)
                  for label, group in by_label.items()}
    terminal = max(tasks, key=lambda task: tasks[task]['retire_cycle'])
    assert tasks[terminal]['retire_cycle'] == end and labels[terminal] == 'Argmax'
    head = max(by_label['LM Head'], key=lambda row: row['retire_cycle'])
    assert head['task'] in dag[terminal]
    head_pairs = []
    for row in by_label['LM Head']:
        for dep in dag[row['task']]:
            if labels[dep] == 'LM Head':
                assert row['worker'] == tasks[dep]['worker']
                assert row['output_address'] != tasks[dep]['output_address']
                assert row['last_dependency'] == dep and row['ready_cycle'] == tasks[dep]['retire_cycle']
                head_pairs.append(row['task'])
    assert len(head_pairs) == 16 and len({tasks[task]['worker'] for task in head_pairs}) == 16
    prior = tasks[head['last_dependency']]
    norm, = [tasks[dep] for dep in dag[head['task']] if labels[dep] == 'Final RMSNorm']
    output = dict(
        head_tasks=len(by_label['LM Head']), serial_same_worker_pairs=len(head_pairs),
        tail_worker=head['worker'], tail_task=head['task'], prior_stripe=prior['task'],
        input_norm_task=norm['task'], norm_retires=norm['retire_cycle'] - start,
        prior_stripe_retires=prior['retire_cycle'] - start, final_stripe_retires=head['retire_cycle'] - start,
        norm_to_prior_stripe_retire=prior['retire_cycle'] - norm['retire_cycle'],
        tail_ready_to_dispatch=head['dispatch_cycle'] - head['ready_cycle'],
        tail_worker_service=head['worker_end_cycle'] - head['worker_start_cycle'],
        ready_to_dispatch_median=median(row['dispatch_cycle'] - row['ready_cycle']
                                        for row in by_label['LM Head']),
    )
    attention = Counter()
    for row in rows(path / 'trace.csv.ltcm.csv.attention.csv'):
        producer, consumer = (operator(labels[int(row[key])]) for key in ('producer', 'consumer'))
        assert (producer, consumer) == ('Attention add', 'Attention scale')
        attention['handoffs'] += 1
        attention.update({key: int(row[key]) for key in (
            'local', 'directory_rejects', 'page_rejects', 'segment_rejects', 'busy_deferrals',
            'consumer_hbm_bytes')})
    return dict(ttft_cycles=end-start, tasks=len(tasks), descriptor_edges=sum(map(len, dag)),
                streamed_before_descriptor_predecessors_retired=dict(streamed),
                milestones=milestones, lm_head=output, attention_add_to_scale=dict(attention),
                hbm_logical_read_bytes=perf['prefill']['hbm_read_bytes'],
                hbm_logical_write_bytes=perf['prefill']['hbm_write_bytes'])


def main():
    result = {}
    for size in (512, 1024):
        profile = HERE / 'resource_profiles' / f's{size}'
        labels = {int(row['task']): row['label'] for row in rows(profile / 'operator_tasks.csv.gz')}
        baseline, both = (HERE / 'runs' / f's{size}-{policy}' for policy in ('baseline', 'both'))
        assert (baseline / 'schedule.bin').read_bytes() == (both / 'schedule.bin').read_bytes()
        control, selected = (audit_tasks(path, labels) for path in (baseline, both))
        windows = resource_windows(profile, selected['ttft_cycles'])
        deltas = {label: row['last_retire'] - control['milestones'][label]['last_retire']
                  for label, row in selected['milestones'].items()}
        result[size] = dict(baseline=control, both=selected, resource_windows=windows,
                            last_retire_delta_cycles=deltas)
    (HERE / 'full_prefill_audit.json').write_text(json.dumps(result, indent=2) + '\n')


if __name__ == '__main__':
    main()
