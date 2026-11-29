"""Audit actual Prefill tensor views and their producer/consumer worker assignments."""
from bisect import bisect_right
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import re
import sys

campaign = Path(__file__).resolve().parent
sys.path[:0] = [str(campaign.parents[2] / name) for name in ('experiment', 'scripts/ltcm_profile')]
from dataflow_plan import memory_views
from role_attribution import read_publications, task_image


def role(name):
    name = re.sub(r'^prefill\.l\d+\.', '', name)
    if re.fullmatch(r'l\d+\.h\d+\.[KV]', name):
        return 'kv_' + name[-1].lower()
    if re.fullmatch(r'head\d+', name):
        return 'head_join'
    if re.fullmatch(r'head\d+\.q\d+\..+', name):
        return name.rsplit('.', 1)[-1]
    return name.removeprefix('prefill.')


def family(source, target):
    if source == 'rms1' and target in ('q', 'k', 'v'):
        return 'rms1 -> q/k/v'
    if source == 'rms2' and target in ('gate', 'up'):
        return 'rms2 -> gate/up'
    if source == 'embedding' and target in ('rms1', 'residual1'):
        return 'embedding -> rms1/residual1'
    if source in ('residual1', 'residual2'):
        return f'{source} -> readers'
    return None


def union_bytes(rectangles):
    """Measure the union of row and byte-column rectangles."""
    if len(rectangles) == 1:
        row0, row1, col0, col1 = next(iter(rectangles))
        return (row1 - row0) * (col1 - col0)
    intervals = defaultdict(list)
    for row0, row1, col0, col1 in rectangles:
        for row in range(row0, row1):
            intervals[row].append((col0, col1))
    total = 0
    for spans in intervals.values():
        end = 0
        for start, stop in sorted(spans):
            total += max(0, stop - max(start, end))
            end = max(end, stop)
    return total


def audit(path):
    manifest = json.loads((path / 'manifest.json').read_text())
    checks = sorted(manifest['checks'], key=lambda tensor: tensor['address'])
    bases = [tensor['address'] for tensor in checks]
    _, tasks = task_image(path)
    assert manifest['config']['decode'] == 0 and all(task[2] == 0 for task in tasks)
    published = read_publications(path)
    with (path / 'trace.csv.tasks.csv').open() as stream:
        timeline = {int(row['task']): {key: int(value) for key, value in row.items()}
                    for row in csv.DictReader(stream)}
    task, = (row for row in timeline.values() if row['kind'] == 6)
    chain = set()
    while task['ready_cycle']:
        predecessor = timeline[task['last_dependency']]
        chain.add((predecessor['task'], task['task']))
        assert predecessor['retire_cycle'] == task['ready_cycle']
        task = predecessor

    def rectangle(view):
        address, rows, cols, rs, cs, elem = view
        index = bisect_right(bases, address) - 1
        if index < 0:
            return None
        storage = checks[index]
        stride = storage['rs']
        if rs == elem and cs != elem:
            rows, cols, rs, cs = cols, rows, cs, rs
        row, col = divmod(address - storage['address'], stride)
        last = col + cols * elem
        if row + rows > storage['rows'] or last > storage['cols'] * storage['elem']:
            return None
        if cs != elem or (rows != 1 and rs != stride) or elem != storage['elem']:
            return None
        return index, (row, row + rows, col, last)

    writers = defaultdict(list)
    footprints = defaultdict(set)
    producers = {}
    counts = defaultdict(Counter)
    unmatched = Counter()
    all_readers = defaultdict(set)
    for reader, task in enumerate(tasks):
        raw_reads, raw_writes = memory_views(task)
        reads = [(view, rectangle(view)) for view in raw_reads]
        writes = [(view, rectangle(view)) for view in raw_writes]
        primary = writes[0][1] if writes else None
        target = role(checks[primary[0]]['name']) if primary else 'kv_commit' if task[3] == 8 else 'unknown'
        seen = set()
        for _, read in reads:
            if read is None:
                unmatched[(target, 'read')] += 1
                continue
            index, (r0, r1, c0, c1) = read
            candidates = set()
            for bucket in range(r0 // 16, (r1 - 1) // 16 + 1):
                candidates.update(writers[index, bucket])
            for producer, output, (p0, p1, q0, q1) in candidates:
                intersection = (max(p0, r0), min(p1, r1), max(q0, c0), min(q1, c1))
                if intersection[0] >= intersection[1] or intersection[2] >= intersection[3]:
                    continue
                source = role(checks[index]['name'])
                pair = (source, target)
                source_worker = tasks[producer][1]
                remote = source_worker != task[1]
                all_readers[producer, output].add(task[1])
                if (pair, producer, output) not in seen:
                    counts[pair]['remote_edges' if remote else 'local_edges'] += 1
                    if (producer, reader) in chain:
                        counts[pair]['critical_remote_edges' if remote else 'critical_local_edges'] += 1
                    seen.add((pair, producer, output))
                footprints[pair, producer, output, task[1]].add(intersection)

        for output, (view, write) in enumerate(writes):
            if write is None:
                unmatched[(target, 'write')] += 1
                continue
            index, bounds = write
            producers[reader, output] = view[0] in published
            for bucket in range(bounds[0] // 16, (bounds[1] - 1) // 16 + 1):
                writers[index, bucket].append((reader, output, bounds))

    destinations = defaultdict(set)
    family_footprints = defaultdict(set)
    for (pair, producer, output, worker), rectangles in footprints.items():
        stats = counts[pair]
        remote = worker != tasks[producer][1]
        size = union_bytes(rectangles)
        stats['remote_bytes' if remote else 'local_bytes'] += size
        destinations[pair, producer, output].add(worker)
        combined = family(*pair)
        if combined:
            family_footprints[combined, producer, output, worker].update(rectangles)
    for (pair, producer, output), workers in destinations.items():
        stats = counts[pair]
        stats['producer_objects'] += 1
        stats['published_objects'] += producers[producer, output]
        stats['max_reader_workers'] = max(stats['max_reader_workers'], len(workers))
        stats['max_reader_workers_all_edges'] = max(stats['max_reader_workers_all_edges'],
                                                    len(all_readers[producer, output]))
    families = defaultdict(Counter)
    for (label, producer, _, worker), rectangles in family_footprints.items():
        remote = worker != tasks[producer][1]
        families[label]['remote_bytes' if remote else 'local_bytes'] += union_bytes(rectangles)
    return dict(
        paths={'run': str(path.relative_to(campaign.parent)), 'tasks': len(tasks),
               'ttft_cycles': json.loads((path / 'performance.json').read_text())['ttft_cycles']},
        unmatched_views={f'{target} {direction}': n for (target, direction), n in unmatched.items()},
        edges={f'{source} -> {target}': stats for (source, target), stats in sorted(counts.items())},
        grouped_edges={label: stats for label, stats in sorted(families.items())},
    )


archive = campaign.parent / 'ltcm_dma_landing_reuse_20261128'
results = {shape: audit(archive / f'{shape}-reuse') for shape in ('s512', 's1024')}
(campaign / 'edge_audit.json').write_text(json.dumps(results, indent=2) + '\n')
