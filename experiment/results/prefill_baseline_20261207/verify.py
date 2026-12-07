"""Verify the public baseline reproduces the accepted scheduling and output."""

import argparse
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent
REFERENCES = {
    65: RESULTS / 'prefill_memory_policy_20261206/runs/s65-default',
    512: RESULTS / 'prefill_down_read_c_20261206/runs/s512-both',
    1024: RESULTS / 'prefill_down_read_c_20261206/runs/s1024-both',
}


def load(path):
    return json.loads(path.read_text())


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def main(workspace):
    result = {}
    for size, ref in REFERENCES.items():
        run = workspace / 'runs' / f's{size}'
        perf = load(run / 'performance.json')
        validation = load(run / 'validation.json')
        assert validation['passed'] and validation['cache_exact']
        assert validation['architecture_audit'] == 'PASS'
        assert validation['bitwise_tensors'] == validation['total_tensors']
        config = load(run / 'manifest.json')['config']
        assert config['ltcm_policy'] == 'segmented'
        assert config['ltcm_down_b_read_order'] and config['ltcm_down_private_c']
        for retired in ('ltcm_dma_landing_pool', 'ltcm_down_prefetch', 'ltcm_down_release',
                        'ltcm_group_resident_tiles', 'ltcm_peer_down_segment_release',
                        'ltcm_prefill_direct_gemv_weight'):
            assert retired not in config
        assert perf == load(ref / 'performance.json'), size
        for file in ('program.bin', 'schedule.bin', 'trace.csv.tasks.csv'):
            assert sha256(run / file) == sha256(ref / file), (size, file)
        assert not list(run.glob('hbm_*_node*.bin'))
        result[size] = {
            'ttft_cycles': perf['ttft_cycles'],
            'bitwise_tensors': validation['bitwise_tensors'],
            'reproduced': str(ref.relative_to(RESULTS)),
        }
    (workspace / 'summary.json').write_text(json.dumps(result, indent=2) + '\n')
    for size, stats in result.items():
        print(f"S{size} {stats['ttft_cycles']:,} cycles | {stats['bitwise_tensors']:,} tensors")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workspace', type=Path, default=HERE)
    main(parser.parse_args().workspace)
