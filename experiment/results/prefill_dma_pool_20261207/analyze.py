"""Check paired pure-Prefill DMA landing experiments and summarize the entire graph."""

import argparse
from collections import Counter
import csv
import importlib.util
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
OLD_ANALYZER = HERE.parent / 'prefill_down_memory_20261206' / 'analyze.py'


def rows(path):
    with path.open(newline='') as stream:
        yield from csv.DictReader(stream)


def load_previous_analyzer():
    spec = importlib.util.spec_from_file_location('down_analysis', OLD_ANALYZER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def landing_directory_usage(run, begin, end):
    """Integrate allocated DMA handles until their final physical page is free."""
    workloads = []
    for path in sorted(run.glob('trace.csv.ltcm.w*.csv')):
        handles = {}
        for row in rows(path):
            if row['use'] != '5':
                continue
            handle, cycle = int(row['handle']), int(row['cycle'])
            if row['event'] == 'reserve':
                handles.setdefault(handle, [cycle, cycle])
            elif row['event'] == 'free':
                handles[handle][1] = cycle
        changes = Counter({begin: 0, end: 0})
        for start, released in handles.values():
            assert start < released
            start, released = max(start, begin), min(released, end)
            if start < released:
                changes[start] += 1
                changes[released] -= 1
        active = peak = area = 0
        previous = begin
        for cycle, delta in sorted(changes.items()):
            area += (cycle - previous) * active
            active += delta
            peak = max(peak, active)
            previous = cycle
        assert not active
        workloads.append((peak, area))
    return dict(peak_allocated_dma_handles=max(peak for peak, _ in workloads),
                mean_allocated_dma_handles_per_worker=sum(area for _, area in workloads) /
                    (len(workloads) * (end - begin)))


def metrics(run, pooled):
    local = run / 'trace.csv.ltcm.csv'
    dma = list(rows(Path(str(local) + '.dma.csv')))
    assert all(row['mode'] == '0' or all(int(row[key]) == 0 for key in (
        'busy_cycles', 'directory_cycles', 'page_cycles', 'segment_cycles')) for row in dma)
    totals = {key: sum(int(row[key]) for row in dma) for key in (
        'busy_cycles', 'directory_cycles', 'page_cycles', 'segment_cycles')}
    landing = list(rows(Path(str(local) + '.dma_landing.csv')))
    assert all(row['allocations'] == row['releases'] for row in landing)
    totals.update({key: sum(int(row[key]) for row in landing) for key in (
        'allocations', 'reuses', 'idle_page_cycles', 'pooled_transfers', 'single_page_allocations')})
    totals.update({key: max(int(row[key]) for row in landing) for key in (
        'peak_pool_objects', 'peak_pool_pages')})
    assert totals['peak_pool_pages'] <= 16 and bool(totals['pooled_transfers']) == pooled
    if pooled and not totals['single_page_allocations']:
        assert totals['peak_pool_objects'] <= 4
    queue = list(rows(Path(str(local) + '.dma_queue.csv')))
    totals['queued_demand_spans'] = sum(int(row['spans']) for row in queue)
    totals['sum_queued_demand_cycles'] = sum(int(row['spans'])*int(row['wait_cycles']) for row in queue)
    perf = json.loads((run / 'performance.json').read_text())
    totals.update(landing_directory_usage(run, perf['request_start_cycle'], perf['token_ready_cycles'][0]))
    attention = list(rows(Path(str(local) + '.attention.csv')))
    stats = {key: sum(int(row[key]) for row in attention) for key in (
        'directory_rejects', 'page_rejects', 'segment_rejects', 'consumer_hbm_bytes', 'consumer_read_cycles')}
    stats['handoffs'] = len(attention)
    stats['local_handoffs'] = sum(int(row['local']) for row in attention)

    admission = Counter()
    for row in rows(run / 'trace.csv.admission.csv'):
        if row['event'] == 'reserve' and row['result'] not in ('granted', 'busy'):
            admission[f"{row['path']}:{row['result']}"] += 1
    return dict(dma=totals, attention=stats, admission_rejections=dict(admission))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workspace', type=Path, default=HERE / 'runs')
    parser.add_argument('--shape', type=int, choices=(512, 1024), action='append')
    args = parser.parse_args()
    summarize = load_previous_analyzer().summarize
    for size in args.shape or (512, 1024):
        runs = [(name, args.workspace / f's{size}-{name}') for name in ('baseline', 'pool')]
        summary, all_stages = {}, []
        for name, run in runs:
            config = json.loads((run / 'manifest.json').read_text())['config']
            assert config['ltcm_group_resident_tiles']
            assert config.pop('ltcm_dma_landing_pool') == (name == 'pool')
            timing, _, provenance, stages = summarize(run)
            if name == 'baseline':
                reference = (config, provenance)
                baseline_stages = stages
            assert reference == (config, provenance)
            timing.update(metrics(run, pooled=(name == 'pool')))
            summary[name] = timing
            for label, stage in stages.items():
                all_stages.append(dict(policy=name, operator=label, **stage,
                    last_retire_delta_cycles=stage['last_retire'] - baseline_stages[label]['last_retire']))
        (HERE / f's{size}_summary.json').write_text(json.dumps(summary, indent=2) + '\n')
        with (HERE / f's{size}_operators.csv').open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=all_stages[0].keys())
            writer.writeheader()
            writer.writerows(all_stages)
        print(size, {name: data['ttft_cycles'] for name, data in summary.items()}, flush=True)


if __name__ == '__main__':
    main()
