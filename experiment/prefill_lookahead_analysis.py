"""Compare coordinated and independent lookahead over complete Prefill runs."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
from statistics import median
import sys

from sst_log import open_sst_log

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts' / 'ltcm_profile'))
from role_attribution import task_image, tensor_for


def operator_milestones(run, manifest):
    _, descriptors = task_image(run)
    tensors = sorted(manifest['checks'], key=lambda tensor: tensor['address'])
    bases = [tensor['address'] for tensor in tensors]
    milestones = Counter()
    with (run / 'trace.csv.tasks.csv').open() as stream:
        for row in csv.DictReader(stream):
            task = descriptors[int(row['task'])]
            if task[3] == 8:
                name = f'prefill.l{task[20]}.commit'
            else:
                output = tensor_for(task[6], tensors, bases)
                if output is None:
                    raise ValueError(f'no tensor for task {row["task"]}')
                name = output['name']
                family = name.split('.')
                if len(family) > 3 and family[2].startswith('head'):
                    name = '.'.join((*family[:2], family[-1]))
            milestones[name] = max(milestones[name], int(row['retire_cycle']))
    return dict(sorted(milestones.items()))


def audit(run, reference=None):
    def load(name):
        return json.loads((run / (name + '.json')).read_text())

    validation = load('validation')
    if not (validation['passed'] and validation['cache_exact'] and
            validation['architecture_audit'] == 'PASS' and
            validation['bitwise_tensors'] == validation['total_tensors']):
        raise ValueError(f'invalid Prefill run: {run}')

    inputs = {key: value for key, value in load('provenance')['sha256'].items()
              if key.endswith(('.so', 'program.bin'))}
    inputs = {Path(name).name: digest for name, digest in inputs.items()}
    if reference is not None and inputs != reference:
        raise ValueError(f'library or program differs: {run}')

    performance = load('performance')
    cycles = performance['ttft_cycles']
    token_ready, = performance['token_ready_cycles']
    published_byte_cycles = 0
    with (run / 'trace.csv.ltcm_samples.csv').open() as stream:
        samples = Counter()
        for row in csv.DictReader(stream):
            samples[int(row['cycle'])] += int(row['published_resident_bytes'])
    points = [cycle for cycle in sorted(samples) if cycle < token_ready]
    for start, stop in zip(points, points[1:] + [token_ready]):
        published_byte_cycles += samples[start] * (stop - start)

    with (run / 'trace.csv.ltcm.csv').open() as stream:
        allocations = list(csv.DictReader(stream))
    if any(row['allocations'] != row['closes'] or int(row['claimed_frames_end']) for row in allocations):
        raise ValueError(f'LTCM resources still live: {run}')
    capacity = len(allocations) * (2 << 20)
    allocated = sum(int(row['claimed_byte_cycles']) for row in allocations)
    allocated_denominator = sum(int(row['cycles']) * (2 << 20) for row in allocations)
    counters = {}
    weight_lead = []
    tile_windows = []
    hbm = Counter()
    collected = ('[PREFILL_LOOKAHEAD_ARBITER]', '[HYBRID_KV_REUSE]', '[PREFILL_KV_RELEASE]',
                 '[LTCM_DYNAMIC]')
    with open_sst_log(run) as stream:
        for line in stream:
            prefix = line.partition(' ')[0]
            if prefix not in (*collected, '[PREFILL_FIRST_WEIGHT]', '[PREFILL_TILE_WINDOW]',
                              'RAMULATOR2_BACKEND_SUMMARY'):
                continue
            values = {name: int(value) for token in line.split()[1:]
                      if '=' in token for name, value in [token.split('=', 1)] if value.isdecimal()}
            if prefix == '[PREFILL_FIRST_WEIGHT]':
                weight_lead.append(values['demand'] - values['ack'])
            elif prefix == '[PREFILL_TILE_WINDOW]':
                tile_windows.append(values)
            elif prefix == 'RAMULATOR2_BACKEND_SUMMARY':
                hbm.update({name: values[name] for name in ('read_bytes', 'write_bytes')})
            else:
                counters[prefix[1:-1]] = values

    with (run / 'trace.csv.ltcm.csv.deferred.csv').open() as stream:
        replicas = list(csv.DictReader(stream))
    with (run / 'trace.csv.ltcm.csv.peer_tiles.csv').open() as stream:
        for row in csv.DictReader(stream):
            if not int(row['write_ack_cycle']) <= int(row['last_read_ack_cycle']) <= int(row['close_cycle']):
                raise ValueError(f'peer tile used outside its valid lifetime: {run}: {row}')
    return inputs, {
        'ttft_cycles': cycles,
        'verified_tensors': validation['bitwise_tensors'],
        'logical_hbm_read_bytes': performance['prefill']['hbm_read_bytes'],
        'logical_hbm_write_bytes': performance['prefill']['hbm_write_bytes'],
        'backend_hbm_bytes_per_cycle': sum(hbm.values()) / cycles,
        'allocated_ltcm_percent': 100 * allocated / allocated_denominator,
        'published_ltcm_percent': 100 * published_byte_cycles / (capacity * cycles),
        'first_weights_consumed': len(weight_lead),
        'first_weights_available_on_demand': sum(lead >= 0 for lead in weight_lead),
        'median_first_weight_lead_cycles': median(weight_lead) if weight_lead else None,
        'early_activation_windows': tile_windows,
        'deferred_replicas_available_before_first_dispatch': sum(
            0 < int(row['publish_cycle']) <= int(row['first_dispatch_cycle']) for row in replicas),
        'operator_last_retire_cycle': operator_milestones(run, load('manifest')),
        **counters,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runs', nargs='+', type=Path)
    args = parser.parse_args()
    reference = None
    result = {}
    for run in args.runs:
        reference, result[run.name] = audit(run, reference)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
