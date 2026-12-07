"""Verify the same-build grouping comparison and report whole-Prefill results."""

import argparse
from collections import Counter, defaultdict
import csv
import gzip
import importlib.util
import json
from pathlib import Path
import struct

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / 'prefill_down_read_c_20261206'
OLD_ANALYZER = HERE.parent / 'prefill_down_memory_20261206' / 'analyze.py'


def rows(path):
    opener = gzip.open if path.suffix == '.gz' else open
    with opener(path, 'rt', newline='') as stream:
        yield from csv.DictReader(stream)


def load(path):
    return json.loads(path.read_text())


def previous_analysis():
    spec = importlib.util.spec_from_file_location('down_analysis', OLD_ANALYZER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def planned_groups(run):
    with (run / 'ltcm_resident_groups.bin').open('rb') as stream:
        version, count = struct.unpack('<2Q', stream.read(16))
        assert version in (1, 2)
        groups = []
        for _ in range(count):
            _, members = struct.unpack('<2Q', stream.read(16))
            independent, = struct.unpack('<Q', stream.read(8)) if version == 2 else (0,)
            producers = struct.unpack(f'<{members}Q', stream.read(8 * members))
            if independent:
                groups.append(producers)
        assert not stream.read(1)
    return groups


def grouping(run, template, labels):
    groups = planned_groups(run)
    assert not groups or groups == template
    relevant = {producer for group in template for producer in group}
    allocated, closes, rejected = {}, {}, Counter()
    headroom_roles = ('activation', 'weight', 'accumulator', 'score', 'kv', 'dma', 'output', 'cohort')
    attention_denials = Counter()
    attention_producers = set()
    for row in rows(run / 'trace.csv.ltcm.csv.attention.csv'):
        attention_denials['handoffs'] += 1
        attention_denials['local'] += int(row['local'])
        for name in ('directory_rejects', 'page_rejects', 'segment_rejects',
                     'busy_deferrals', 'consumer_read_cycles', 'consumer_hbm_bytes'):
            attention_denials[name] += int(row[name])
        if int(row['directory_rejects']):
            attention_producers.add(int(row['producer']))

    for row in rows(run / 'trace.csv.admission.csv'):
        task = int(row['task'])
        if row['event'] == 'reader_close' and int(row['object_task']) in relevant:
            producer = int(row['object_task'])
            assert producer not in closes
            closes[producer] = (int(row['handles']), int(row['cycle']))
        if row['event'] != 'reserve':
            continue
        if task in attention_producers and row['path'] == 'outputs' and row['result'] == 'directory':
            attention_denials[f"directory_limit_{row['directory_limit']}"] += 1
            attention_denials[f"directory_rejects_{labels[task].split()[0]}"] += 1
            occupied = sum(int(row[f'{role}_entries']) for role in headroom_roles)
            attention_denials['occupied_entries_at_directory_rejection_sum'] += occupied
        if task not in relevant or row['path'] not in ('outputs', 'resident_extend'):
            continue
        if row['result'] != 'granted':
            rejected[row['result']] += 1
            continue
        handles = [int(handle) for request, handle in zip(
            row['requests'].split('|'), row['handles'].split('|'), strict=True)
                   if request.startswith('6:')]
        assert len(handles) == 1 and task not in allocated
        allocated[task] = handles[0]
    assert set(allocated) == set(closes)
    assert all(closes[task][0] == handle for task, handle in allocated.items())
    group_by_operator = defaultdict(Counter)
    for group in template:
        assert len({labels[producer] for producer in group}) == 1
        label = labels[group[0]]
        handles = [allocated[producer] for producer in group if producer in allocated]
        roots = {handle >> 21 for handle in handles}
        group_by_operator[label].update(
            groups=1, members=len(group), admitted_members=len(handles),
            physical_directory_objects=len(roots), saved_entries_at_full_group=max(0, len(handles) - len(roots)))
    return dict(grouping_by_operator=dict(group_by_operator), group_admission_rejections=dict(rejected),
                attention=dict(attention_denials))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--shape', type=int, choices=(512, 1024), action='append')
    parser.add_argument('--workspace', type=Path, default=HERE / 'runs')
    args = parser.parse_args()
    summarize = previous_analysis().summarize
    for size in args.shape or (512, 1024):
        labels = {int(row['task']): row['label'] for row in
                  rows(SOURCE / 'resource_profiles' / f's{size}' / 'operator_tasks.csv.gz')}
        baseline_path, grouped_path = (args.workspace / f's{size}-{policy}'
                                       for policy in ('baseline', 'grouped'))
        template = planned_groups(grouped_path)
        assert template
        result = {}
        timeline = []
        for run, name in ((baseline_path, 'baseline'), (grouped_path, 'grouped')):
            config = load(run / 'manifest.json')['config']
            assert config.pop('ltcm_group_resident_tiles') == (name == 'grouped')
            timing, _, hashes, operators = summarize(run)
            timing.update(grouping(run, template, labels))
            if name == 'baseline':
                base_config, base_hashes, base_operators = config, hashes, operators
            assert (config, hashes) == (base_config, base_hashes)
            for label, row in operators.items():
                baseline_end = base_operators[label]['last_retire']
                timeline.append(dict(policy=name, operator=label, **row,
                                     last_retire_delta_cycles=row['last_retire'] - baseline_end))
            result[name] = timing
        (HERE / f's{size}_summary.json').write_text(json.dumps(result, indent=2) + '\n')
        with (HERE / f's{size}_operators.csv').open('w', newline='') as stream:
            csv_out = csv.DictWriter(stream, fieldnames=timeline[0].keys())
            csv_out.writeheader()
            csv_out.writerows(timeline)
        print(size, {name: data['ttft_cycles'] for name, data in result.items()}, flush=True)


if __name__ == '__main__':
    main()
