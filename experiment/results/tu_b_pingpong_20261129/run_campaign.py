"""Run isolated single-B and double-B Prefill controls, at most two at once."""
from concurrent.futures import ThreadPoolExecutor
import argparse
from pathlib import Path
import os
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
MODEL = HERE / 'model'
BUILD = HERE / 'build'
ARCHIVE = HERE.parent / 'ltcm_exchange_window_20261129'
WORKLOAD = HERE.parent / 'ltcm_prefill_only_20261127'

RUNNER = """
from pathlib import Path
import sys
import network_build
root = Path(sys.argv.pop(1))
elements = root / 'build/hybrid-elements/src/sst/elements'
network_build.network_libraries = lambda: [
    elements / library / '.libs' for library in ('merlin', 'memHierarchy')
]
import prefill_optimized
double_b = sys.argv.pop(1) == 'double'
prefill_optimized.PREFILL_ENVIRONMENT['GOLEM_EXPERIMENT_TU_DOUBLE_B'] = '1' if double_b else '0'
prefill_optimized.PREFILL_ENVIRONMENT['GOLEM_GEMM_WAIT_DIAG'] = '1'
prefill_optimized.main()
"""


def launch(shape, policy, base_env):
    name = f's{shape}-{policy}'
    env = dict(base_env, HYBRID_REPLAY_IMAGE=str(ARCHIVE / f's{shape}-reused/program.bin'))
    cmd = [sys.executable, '-c', RUNNER, str(ROOT), policy,
           '--prompt', str(shape), '--decode', '0', '--source', str(WORKLOAD / f's{shape}-source'),
           '--out', str(HERE / name), '--ltcm-preset', 'unified', '--ltcm-prefill-residency',
           '--ltcm-dma-landing-reuse', '--compact-artifacts', '--ltcm-prefill-exchanges',
           '--ltcm-prefill-protect', '--ltcm-prefill-delayed-exchanges', '--ltcm-prefill-exchange-window', 'reused']
    print(f'{name} started', flush=True)
    with (HERE / f'{name}.log').open('w') as stream:
        result = subprocess.run(cmd, cwd=MODEL, env=env, stdout=stream, stderr=subprocess.STDOUT)
    print(f'{name} exit {result.returncode}', flush=True)
    return result.returncode


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    available = ('s1024-double', 's512-double', 's1024-single', 's512-single')
    parser.add_argument('cases', nargs='*', metavar='CASE', help=', '.join(available))
    args = parser.parse_args()
    jobs = args.cases or available
    for case in jobs:
        if case not in available:
            parser.error(f'unknown case {case}')
        if (HERE / case).exists():
            parser.error(f'result directory already exists for {case}')
    ld_paths = ['/local/packages/dramsim3', os.environ.get('LD_LIBRARY_PATH')]
    env = dict(os.environ, HYBRID_BUILD_DIRECTORY=str(BUILD), PYTHONPATH=str(MODEL / 'experiment'),
               LD_LIBRARY_PATH=':'.join(v for v in ld_paths if v))
    subprocess.run([sys.executable, str(MODEL / 'experiment/build.py')], cwd=MODEL, env=env, check=True)
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = []
        for job in jobs:
            sequence, buffers = job.split('-')
            futures.append(pool.submit(launch, int(sequence[1:]), buffers, env))
        failures = [future.result() for future in futures]
    return int(any(failures))


if __name__ == '__main__':
    raise SystemExit(main())
