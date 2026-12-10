"""Verify Verilator/SST releases and summarize the paired Prefill runs."""

import argparse
import csv
import filecmp
import json
from pathlib import Path
import sys


def read_json(path):
    return json.loads(path.read_text())


def verify_releases(directory):
    expected = []
    for line in (directory / 'events.txt').read_text().splitlines():
        fields = line.split()
        if fields[1] == 'free':
            expected.append(tuple(map(int, (fields[0], fields[2]))))
    with (directory / 'sst-ownership.csv').open() as stream:
        actual = [(int(row['cycle']), int(row['physical_first_frame'])) for row in csv.DictReader(stream)
                  if row['event'] == 'free']
    if not expected or expected != actual:
        raise ValueError(f'Physical release timing mismatch in {directory}')
    return len(expected)


def geometry_metrics(directory):
    validation = read_json(directory / 'validation.json')
    if (not validation['passed'] or not validation['cache_exact'] or validation['architecture_audit'] != 'PASS'
            or validation['bitwise_tensors'] != validation['total_tensors']):
        raise ValueError(f'Numerical or architecture validation failed in {directory}')
    with (directory / 'trace.csv.ltcm.csv').open() as stream:
        workers = list(csv.DictReader(stream))
    if not workers or any(row['allocations'] != row['closes'] or int(row['claimed_frames_end'])
                          for row in workers):
        raise ValueError(f'LTCM did not drain in {directory}')
    performance = read_json(directory / 'performance.json')
    with (directory / 'trace.csv.ltcm_samples.csv').open() as stream:
        samples = list(csv.DictReader(stream))
    totals = [int(row['published_resident_bytes']) for row in samples]
    return (
        performance['ttft_cycles'], performance['prefill']['hbm_read_bytes'],
        performance['prefill']['hbm_write_bytes'], validation['bitwise_tensors'],
        sum(int(row['allocator_busy_cycles']) for row in workers),
        sum(int(row['claimed_byte_cycles']) for row in workers),
        sum(totals) / len(samples),
    )


def pair(control, calibrated):
    def libraries(path):
        return {name: digest for name, digest in read_json(path / 'provenance.json')['sha256'].items()
                if name.endswith('.so')}

    if libraries(control) != libraries(calibrated):
        raise ValueError(f'Libraries differ between {control} and {calibrated}')
    for filename in ('program.bin', 'schedule.bin', 'residency.bin'):
        first, second = control / filename, calibrated / filename
        if not first.samefile(second) and not filecmp.cmp(first, second, shallow=False):
            raise ValueError(f'{filename} differs between {control} and {calibrated}')
    return geometry_metrics(control), geometry_metrics(calibrated)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    parser.add_argument('--releases-only', action='store_true')
    args = parser.parse_args()
    for segments in (4, 8):
        count = verify_releases(args.archive / 'verilator' / f'seg{segments}')
        print(f'{segments} segments, {count} physical releases match', file=sys.stderr)
    if args.releases_only:
        return
    runs = args.archive / 'runs'
    writer = csv.writer(sys.stdout)
    metrics = ('ttft_cycles', 'hbm_read_bytes', 'hbm_write_bytes', 'bitwise_tensors',
               'allocator_busy_worker_cycles', 'claimed_byte_cycles', 'mean_published_bytes_per_sample_worker')
    writer.writerow(['prompt', 'segments'] + [f'{mode}_{metric}' for mode in ('control', 'rtl')
                                              for metric in metrics] + ['ttft_delta_cycles'])
    for prompt in (65, 512, 1024):
        for segments in (4, 8):
            control, calibrated = pair(runs / f's{prompt}-control{segments}', runs / f's{prompt}-rtl{segments}')
            writer.writerow([prompt, segments, *control, *calibrated, calibrated[0] - control[0]])


if __name__ == '__main__':
    main()
