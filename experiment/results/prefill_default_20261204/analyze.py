"""Retain compact Prefill runtime evidence and check the matched controls."""
from bisect import bisect_right
from collections import Counter, defaultdict
import csv
import filecmp
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PREVIOUS = HERE.parent / 'prefill_defer_window_c_20261203'
spec = importlib.util.spec_from_file_location('previous_analysis', PREVIOUS / 'analyze.py')
previous = importlib.util.module_from_spec(spec)
spec.loader.exec_module(previous)
placement = previous.placement


def operator_coverage(run):
    checks = sorted(placement.load(run / 'manifest.json')['checks'], key=lambda row: row['address'])
    bases = [row['address'] for row in checks]
    operators = {}
    with (run / 'program.bin').open('rb') as stream:
        _, _, count, payload = struct.unpack('<4Q', stream.read(32))
        stream.seek(payload + 32)
        for id_ in range(count):
            t = struct.unpack('<40Q', stream.read(320))
            if t[2] or t[3] != 1:
                continue
            name = checks[bisect_right(bases, t[6]) - 1]['name'].split('.')[-1]
            operators[id_] = 'LM Head' if t[31] else {1: 'QK', 2: 'PV'}.get(t[16], name)
    counts = defaultdict(Counter)
    for operator in operators.values():
        counts[operator]['tasks'] += 1
    with (run / 'ltcm_gemm_input_tiles.bin').open('rb') as stream:
        version, records = struct.unpack('<2Q', stream.read(16))
        assert version == 1
        for _ in range(records):
            id_, barriers, tiles = struct.unpack('<3Q', stream.read(24))
            counts[operators[id_]]['tile_plans'] += 1
            stream.seek(barriers * 8, 1)
            for _ in range(tiles):
                writers, = struct.unpack('<Q', stream.read(8))
                stream.seek(writers * 8, 1)
        assert not stream.read(1)
    for row in placement.rows(run / 'trace.csv.tasks.csv'):
        id_ = int(row['task'])
        if id_ in operators and int(row['dispatch_cycle']) < int(row['ready_cycle']):
            counts[operators[id_]]['dispatch_before_all_dependencies'] += 1
    with (run / 'sst.log').open() as stream:
        for line in stream:
            tag = line.split(' ', 1)[0]
            if tag not in ('[PREFILL_DIRECT_A]', '[PREFILL_A_SOURCE]'):
                continue
            fields = {key: int(value) for key, value in re.findall(r'(\w+)=(\d+)', line)}
            count = counts[operators[fields['task']]]
            if tag == '[PREFILL_DIRECT_A]':
                count['direct_a_tasks'] += bool(fields['staged'])
                count['direct_a_tiles'] += fields['staged']
            else:
                for key in ('packed', 'strided', 'mixed', 'retained'):
                    count[f'a_{key}_tiles'] += fields[key]
    return dict(sorted(counts.items()))


def retain_images(shape, run, target):
    baseline = HERE.parent / 'prefill_overlap_release_20261202' / f's{shape}-control'
    records = {}
    for name in ('golden.bin', 'output.bin', 'resident_observed.bin'):
        image = run / name
        if not image.exists():
            continue
        base = baseline / name
        reference = str(base.relative_to(ROOT))
        if image.samefile(base) or filecmp.cmp(image, base, shallow=False):
            saved = target / name
            if not saved.exists():
                os.link(base, saved)
            assert saved.samefile(base)
            records[name] = {'shared': reference}
            continue
        patch = target / f'{name}.patch.zst'
        cmd = ['zstd', '-q', f'--patch-from={base}']
        if not patch.exists():
            subprocess.run(cmd + ['-1', '-o', str(patch), '--', str(image)], check=True)
        with subprocess.Popen(cmd + ['-dc', '--long=31', '--', str(patch)],
                              stdout=subprocess.PIPE) as decoded:
            subprocess.run(['cmp', '-s', str(image), '-'], stdin=decoded.stdout, check=True)
            assert decoded.wait() == 0
        records[name] = {'base': reference, 'patch': patch.name, 'verified': 'byte-for-byte'}
    (target / 'images.json').write_text(json.dumps(records, indent=2) + '\n')


def compare(shape):
    control, candidate = (HERE / 'work' / f'{shape}-{variant}' for variant in ('fixed', 'default'))
    assert placement.library_hashes(control) == placement.library_hashes(candidate)
    for file in ('resolved_network.json', 'program.bin', 'golden.bin'):
        assert filecmp.cmp(control / file, candidate / file, shallow=False), file
    summary = {}
    for variant, run in (('fixed', control), ('default', candidate)):
        target = HERE / f's{shape}' / variant
        target.mkdir(parents=True, exist_ok=True)
        validation = placement.load(run / 'validation.json')
        assert validation['passed'] and validation['bitwise_tensors'] == validation['total_tensors']
        assert validation['cache_exact'] and placement.load(run / 'architecture_audit.json')['status'] == 'PASS'
        assert not list(run.glob('hbm_*_node*.bin'))
        for file in ('validation.json', 'performance.json', 'architecture_audit.json', 'provenance.json'):
            shutil.copyfile(run / file, target / file)
        perf = placement.load(run / 'performance.json')
        assert perf['decode_steps'] == 0
        manifest = placement.load(run / 'manifest.json')
        info = {
            'ttft_cycles': perf['ttft_cycles'],
            'bitwise_tensors': validation['bitwise_tensors'],
            'hbm_read_bytes': perf['prefill']['hbm_read_bytes'],
            'hbm_write_bytes': perf['prefill']['hbm_write_bytes'],
            'dependency_edges': manifest['dataflow']['dependency_edges'],
            'plans': {k: v for k, v in manifest['dataflow'].items() if k.startswith('ltcm_')},
        }
        (target / 'settings.json').write_text(json.dumps(manifest['config'], indent=2) + '\n')
        if variant == 'default':
            for suffix in ('peer', 'peer_tiles'):
                name = f'trace.csv.ltcm.csv.{suffix}.csv'
                shutil.copyfile(run / name, target / name)
            info['handoffs'] = placement.handoffs(run)
            info['verified_handoff_tiles'] = placement.check_tile_acknowledgments(run)
            info['c_admissions'] = previous.workspace_admissions(run, target)
            info['ltcm_peak'] = previous.occupancy(run, target)
            info['operator_coverage'] = operator_coverage(run)
        retain_images(shape, run, target)
        summary[variant] = info
    file = HERE / f's{shape}' / 'summary.json'
    file.write_text(json.dumps(summary, indent=2) + '\n')
    print(shape, {variant: data['ttft_cycles'] for variant, data in summary.items()}, flush=True)


if __name__ == '__main__':
    for shape in sys.argv[1:] or ('512', '1024'):
        compare(shape)
