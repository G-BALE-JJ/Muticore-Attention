"""Validate the standard CLI against archived inputs and identical scheduling."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
RESULTS = HERE.parent
CASE_NAMES = ('s65', 's512', 's1024')


def replay(name, workspace):
    size = int(name[1:])
    if size == 65:
        source = RESULTS / 'prefill_memory_policy_20261206/runs/s65-reuse-reclaim_source'
        image = RESULTS / 'prefill_memory_policy_20261206/runs/s65-default/program.bin'
    else:
        source = RESULTS / f'ltcm_prefill_only_20261127/{name}-source'
        image = RESULTS / f'ltcm_exchange_window_20261129/{name}-reused/program.bin'
    env = dict(os.environ, HYBRID_BUILD_DIRECTORY=str(workspace / 'build'),
               GOLEM_LTCM_SAMPLE_OCCUPANCY='1', HYBRID_REPLAY_IMAGE=str(image))
    paths = ['/local/packages/dramsim3', env.get('LD_LIBRARY_PATH')]
    env['LD_LIBRARY_PATH'] = ':'.join(value for value in paths if value)
    print(f'{name} started', flush=True)
    runs = workspace / 'runs'
    with (runs / f'{name}.log').open('w') as log:
        result = subprocess.run([sys.executable, 'experiment/run.py', '--prompt', str(size),
                                 '--source', str(source), '--compact-artifacts', '--out', str(runs / name)],
                                cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
    print(f'{name} exited {result.returncode}', flush=True)
    return result.returncode


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workspace', type=Path, required=True)
    parser.add_argument('shapes', nargs='*', metavar='SHAPE')
    args = parser.parse_args()
    names = args.shapes or CASE_NAMES
    if any(name not in CASE_NAMES for name in names) or len(names) != len(set(names)):
        parser.error('Expected distinct shapes from s65, s512, s1024')
    workspace = args.workspace.resolve()
    runs = workspace / 'runs'
    runs.mkdir(parents=True, exist_ok=True)
    if any((runs / name).exists() for name in names):
        parser.error('A selected run already exists in this workspace')
    with ThreadPoolExecutor(max_workers=len(names)) as pool:
        raise SystemExit(int(any(list(pool.map(partial(replay, workspace=workspace), names)))))
