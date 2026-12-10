"""Validate paired LTCM replay artifacts and print per-case measurements as CSV."""

import argparse
import csv
import filecmp
import json
from pathlib import Path
import sys


def load(path):
    return json.loads(path.read_text())


def read_rows(path):
    with path.open(newline='') as stream:
        return list(csv.DictReader(stream))


def summary(run):
    config = load(run / 'manifest.json')['config']
    validation = load(run / 'validation.json')
    assert validation['passed'] and validation['cache_exact'], run
    assert validation['architecture_audit'] == 'PASS', run
    assert validation['bitwise_tensors'] == validation['total_tensors'], run
    performance = validation['performance']
    workers = read_rows(run / 'trace.csv.ltcm.csv')
    assert len(workers) == config['workers'], run
    assert all(int(row['claimed_frames_end']) == 0 and row['allocations'] == row['closes']
               for row in workers), run

    def total(field):
        return sum(int(row[field]) for row in workers)

    page = config['ltcm_page_bytes']
    entries = config['ltcm_directory_entries']
    segments = config['ltcm_segments']
    length = config['ltcm_length_encoding']
    capacity = config['ltcm']['gm_sram']['bytes']
    frames = capacity // page
    frame_bits = (frames - 1).bit_length()
    directory_bits = entries * (2 * frame_bits * segments + segments.bit_length()
                                + ((page - 1).bit_length() if length == 'tail' else 21))
    allocated = total('claimed_byte_cycles')
    attention = read_rows(run / 'trace.csv.ltcm.csv.attention.csv')
    shape = run.name.split('-', 1)[0]
    base = run.parent / f'{shape}-base'
    for filename in ('program.bin', 'schedule.bin', 'residency.bin', 'golden.bin'):
        actual, expected = run / filename, base / filename
        assert actual.samefile(expected) or filecmp.cmp(actual, expected, shallow=False), (run, filename)
    if run.name.endswith('-tail'):
        for filename in ('events.csv', 'trace.csv', 'trace.csv.tasks.csv', 'trace.csv.ltcm.csv',
                         'trace.csv.admission.csv', 'output.bin'):
            assert filecmp.cmp(run / filename, base / filename, shallow=False), (run, filename)
    return dict(
        case=run.name, page_bytes=page, directory_entries=entries, segments=segments, length=length,
        ttft_cycles=performance['ttft_cycles'],
        ttft_delta=performance['ttft_cycles'] - load(base / 'performance.json')['ttft_cycles'],
        bitwise_tensors=validation['bitwise_tensors'],
        directory_geometry_bits=directory_bits, frame_bitmap_bits=2 * frames,
        allocated_percent=100 * allocated / (capacity * total('cycles')),
        rounding_percent=100 * (allocated - total('requested_byte_cycles')) / allocated,
        allocator_busy_percent=100 * total('allocator_busy_cycles') / total('cycles'),
        directory_misses=total('directory_misses'), capacity_misses=total('capacity_misses'),
        segment_misses=total('segment_misses'), multirun_objects=total('multirun_objects'),
        peak_directory_entries=max(int(row['peak_directory_entries']) for row in workers),
        attention_directory_rejects=sum(int(row['directory_rejects']) for row in attention),
        attention_consumer_hbm_bytes=sum(int(row['consumer_hbm_bytes']) for row in attention),
        hbm_read_bytes=performance['prefill']['hbm_read_bytes'],
        hbm_write_bytes=performance['prefill']['hbm_write_bytes'],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runs', type=Path)
    args = parser.parse_args()
    rows = [summary(path.parent) for path in sorted(args.runs.glob('*/validation.json'))
            if (path.parent / 'candidate.json').is_file()
            and (args.runs / (path.parent.name.split('-', 1)[0] + '-base') / 'candidate.json').is_file()]
    if not rows:
        parser.error('no completed cases with a validated baseline')
    writer = csv.DictWriter(sys.stdout, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)


if __name__ == '__main__':
    main()
