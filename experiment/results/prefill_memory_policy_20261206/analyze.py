"""Check workload equivalence and compare global Prefill latency and memory use."""

import argparse
from collections import Counter, defaultdict
import csv
import importlib.util
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parent / 'prefill_down_memory_20261206'
SPEC = importlib.util.spec_from_file_location('down_memory', PREVIOUS / 'analyze.py')
down_memory = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(down_memory)
POLICIES = ('control', 'direct', 'reclaim', 'coordinated', 'reuse', 'reuse-reclaim', 'reuse-reclaim-kv')


def summarize(run):
    summary, windows, inputs, stages = down_memory.summarize(run)
    stage = stages['LM Head']
    start, end = stage['first_dispatch'], stage['last_retire']
    summary['lm_head_cycles'] = end - start
    tasks = {}
    seen = set()
    reused_a = Counter()
    kv = {}
    with (run / 'sst.log').open() as log:
        for line in log:
            if line.startswith('[LTCM_DYNAMIC] '):
                data = {k: int(v) for k, v in (x.split('=') for x in line.split()[1:])}
                kv.update({k: v for k, v in data.items() if k.startswith('kv_prefetch_')})
            if line.startswith('[HYBRID_FFN_A_REUSE] '):
                data = {k: int(v) for k, v in (x.split('=') for x in line.split()[1:])}
                reused_a.update(hits=data['hit'], nominal_bytes=data['saved_hbm_bytes'])
            if not line.startswith('[PREFILL_GEMV_WEIGHT] '):
                continue
            data = {k: int(v) for k, v in (x.split('=') for x in line.split()[1:])}
            task, n, k = (data[key] for key in ('task', 'nt', 'kt'))
            assert (task, n, k) not in seen
            seen.add((task, n, k))
            assert start <= data['submit'] <= data['landed'] <= data['read'] <= end
            counter = tasks.setdefault(task, Counter())
            counter.update(bytes=data['bytes'],
                           dma_cycles=data['landed'] - data['submit'],
                           local_read_cycles=data['read'] - data['landed'])
    totals = sum(tasks.values(), Counter())
    summary['direct_lm_weight_bytes'] = totals['bytes']
    summary.update(kv)
    summary['a_task_reuse_hits'] = reused_a['hits']
    summary['a_task_reuse_nominal_bytes'] = reused_a['nominal_bytes']
    if tasks:
        assert len(tasks) == 32 and totals['bytes'] == 525_336_576
        summary['direct_lm_weight_dma_worker_cycles'] = totals['dma_cycles']
        summary['direct_lm_weight_local_read_worker_cycles'] = totals['local_read_cycles']
    allocation = list(down_memory.rows(run / 'trace.csv.ltcm.csv'))
    summary['dma_landing_byte_cycles'] = sum(int(x['dma_byte_cycles']) for x in allocation)
    by_cycle = defaultdict(Counter)
    for row in down_memory.rows(run / 'trace.csv.ltcm_samples.csv'):
        by_cycle[int(row['cycle'])].update(
            allocated=int(row['occupied_frames']), dma=int(row['dma_frames']))
    ticks = sorted(by_cycle)
    lm_area = Counter()
    for a, b in zip(ticks, ticks[1:] + [end]):
        duration = min(b, end) - max(a, start)
        if duration > 0:
            lm_area.update({k: v * duration for k, v in by_cycle[a].items()})
    summary['lm_mean_allocated_pages'] = lm_area['allocated'] / (end - start) / 16
    summary['lm_mean_dma_pages'] = lm_area['dma'] / (end - start) / 16
    return summary, stages, inputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workspace', type=Path, default=HERE / 'runs')
    parser.add_argument('--out', type=Path, default=HERE)
    parser.add_argument('--shape', choices=('512', '1024'), action='append')
    parser.add_argument('--policy', choices=POLICIES[1:], action='append')
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for shape in args.shape or ('512', '1024'):
        results, operators = {}, []
        for policy in ('control', *args.policy) if args.policy else POLICIES:
            result, stages, inputs = summarize(args.workspace / f's{shape}-{policy}')
            if policy == 'control':
                control_inputs, control_stages = inputs, stages
            assert inputs == control_inputs, (shape, policy)
            assert bool(result['direct_lm_weight_bytes']) == (policy in ('direct', 'coordinated'))
            baseline = results.get('control', result)
            assert (result['tu_busy_cycles'], result['bitwise_tensors']) == (
                baseline['tu_busy_cycles'], baseline['bitwise_tensors'])
            result['delta_ttft_cycles'] = result['ttft_cycles'] - baseline['ttft_cycles']
            results[policy] = result
            for label, row in stages.items():
                operators.append(dict(policy=policy, operator=label, **row,
                                      retire_delta=row['last_retire'] - control_stages[label]['last_retire']))
            print(shape, policy, result['ttft_cycles'], result['delta_ttft_cycles'], flush=True)
        (args.out / f's{shape}_summary.json').write_text(json.dumps(results, indent=2) + '\n')
        with (args.out / f's{shape}_operators.csv').open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=operators[0])
            writer.writeheader()
            writer.writerows(operators)


if __name__ == '__main__':
    main()
