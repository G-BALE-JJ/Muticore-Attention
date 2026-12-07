"""Compare same-build paired B operand double-buffer Prefill runs."""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
import filecmp
import json
from pathlib import Path
import sys

BASE = Path(__file__).resolve().parent
ARCHIVE = BASE.with_name('ltcm_exchange_window_20261129')
sys.path.insert(0, str(BASE.with_name('prefill_latency_sram_20261129')))
from latency import analyze, fields, load, open_sst_log, csv_out

FLOW = ('phase_load', 'phase_acquire', 'phase_matrix', 'phase_scatter',
        'wait_b_dma', 'wait_b_gm', 'wait_a', 'wait_array', 'group_program',
        'matrix_ack', 'matrix_array_busy', 'group_compute')
TENSORS = {512: 14489, 1024: 53401}
SEMANTICS = ('projection', 'qk', 'pv')


def inspect(shape, policy):
    case = f's{shape}-{policy}'
    path = BASE / case
    validation = load(path / 'validation.json')
    assert validation['passed'] and validation['cache_exact'] and validation['architecture_audit'] == 'PASS', case
    assert validation['bitwise_tensors'] == TENSORS[shape]
    metrics, chain = analyze(path, detailed=True)
    chain_ids = {row['task'] for row in chain}
    count_banks = Counter()
    doubles = {}
    by_semantics = defaultdict(Counter)
    on_chain = defaultdict(Counter)
    with open_sst_log(path) as stream:
        for line in stream:
            if line.startswith('[ARRAY_OPERAND_STORAGE]'):
                counts = fields(line)
                expected = 1 if policy == 'single' else 2
                assert counts['arrays'] == counts['input_contexts'] == 64
                assert counts['operand_banks'] == expected and counts['matrix_contexts'] == 64 * expected
                count_banks[counts['core']] += 1
            elif line.startswith('[TU_B_DOUBLE_BUFFER]'):
                data = fields(line)
                task = data['task']
                semantics = SEMANTICS[data['semantics']]
                assert task not in doubles
                assert data['bank1_launches'] <= data['group_launches']
                doubles[task] = data
                values = {key: data[key] for key in ('overlap', 'a_reuse_wait', 'bank1_launches', 'group_launches')}
                by_semantics[semantics].update(values | {'tasks': 1})
                if task in chain_ids:
                    on_chain[semantics].update(values | {'tasks': 1})
    assert count_banks == {core: 1 for core in range(16)}
    if policy == 'double':
        assert doubles and by_semantics['projection']['overlap'] > 0
        assert sum(row['bank1_launches'] for row in doubles.values()) > 0
    else:
        assert not doubles
    for row in chain:
        if row['task'] in doubles:
            row.update({f'double_b_{k}': v for k, v in doubles[row['task']].items()
                        if k not in ('core', 'task')})
    metrics.pop('stage_spans')
    metrics['toggle_coverage'] = by_semantics
    metrics['critical_toggle_coverage'] = on_chain
    metrics['validation'] = {k: validation[k] for k in ('bitwise_tensors', 'cache_exact', 'architecture_audit')}
    metrics['array_busy_cycles'] = load(path / 'tu_utilization.json')['phases']['prefill']['tu_busy_cycles']
    ffns = [stage for stage in metrics['stages'] if stage.rsplit('.', 1)[-1] in ('gate', 'up', 'down')]
    metrics['critical_ffn'] = {
        key: sum(metrics['flow_stages'].get(stage, {}).get(key, 0) for stage in ffns)
        for key in FLOW
    }
    metrics['critical_ffn'].update({
        key: sum(metrics['stages'][stage][key] for stage in ffns)
        for key in ('total', 'worker_service', 'tu_no_mac')
    })
    print(case, metrics['ttft'], metrics['run_tu_compute_percent'], flush=True)
    return case, metrics, chain


def check_pair(shape):
    paths = {policy: BASE / f's{shape}-{policy}' for policy in ('single', 'double')}
    single, double = paths.values()
    archived = ARCHIVE / f's{shape}-reused'
    source = load(archived / 'provenance.json')['sha256']
    manifest = load(single / 'provenance.json')['sha256']
    changed = {'src/sst/elements/golem/attention/reuseWindowGemm.h',
               'src/sst/elements/golem/tileunit/tileUnitArrayModel.h'}
    shared_sources = {k for k in source if k.startswith(('src/', 'experiment/'))
                      and not k.startswith('experiment/results/') and not k.endswith('.so')}
    assert shared_sources and all(manifest.get(k) == source[k] for k in shared_sources - changed)
    for name in ('program.bin', 'golden.bin'):
        assert all((p / name).samefile(archived / name) for p in paths.values()), name
    for name in ('manifest.json', 'schedule.bin', 'residency.bin', 'ltcm_objects.bin',
                 'ltcm_prefill_exchanges.bin', 'resolved_network.json'):
        assert all(filecmp.cmp(p / name, archived / name, shallow=False) for p in paths.values()), name
    for name in ('performance.json', 'trace.csv', 'trace.csv.tasks.csv', 'trace.csv.ltcm.csv',
                 'trace.csv.admission.csv'):
        assert filecmp.cmp(single / name, archived / name, shallow=False), name
    signatures = [{k: v for k, v in load(p / 'provenance.json')['sha256'].items() if k.endswith('.so')}
                  for p in paths.values()]
    assert signatures[0] and signatures[0] == signatures[1]


def main():
    complete = [(shape, policy) for shape in (512, 1024) for policy in ('single', 'double')
                if (BASE / f's{shape}-{policy}/candidate.json').exists()]
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = [future.result() for future in [
            pool.submit(inspect, *params) for params in complete]]
    comparisons = {}
    reports = {}
    for case, metrics, chain in results:
        reports[case] = metrics
        csv_out(BASE / f'{case}_critical_tasks.csv', chain)
    for shape in (512, 1024):
        labels = [f's{shape}-{policy}' for policy in ('single', 'double')]
        if all(case in reports for case in labels):
            check_pair(shape)
            single, double = [reports[case] for case in labels]
            assert single['array_busy_cycles'] == double['array_busy_cycles']
            comparisons[shape] = dict(
                ttft_saved_cycles=single['ttft'] - double['ttft'],
                ttft_saved_percent=100 * (single['ttft'] - double['ttft']) / single['ttft'],
                enabled_tasks=sum(s['tasks'] for s in double['toggle_coverage'].values()))
    (BASE / 'summary.json').write_text(json.dumps(dict(cases=reports, paired=comparisons), indent=2) + '\n')


if __name__ == '__main__':
    main()
