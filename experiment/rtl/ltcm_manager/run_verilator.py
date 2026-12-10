"""Build and verify the independent single-worker LTCM controller."""
import argparse
import os
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verilator', default='verilator')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for segments in (4, 8):
        directory = (args.out / f'seg{segments}').resolve()
        directory.mkdir(exist_ok=True)
        with (directory / 'build.log').open('w') as log:
            commands = (
                [args.verilator, '--cc', '--exe', '--top-module', 'ltcm_manager',
                 f'-GSEGMENTS={segments}', '--Mdir', str(directory), '-CFLAGS', f'-DTEST_SEGMENTS={segments}',
                 str(HERE / 'ltcm_manager.sv'), str(HERE / 'test_ltcm_manager.cc')],
                ['make', '-C', str(directory), '-f', 'Vltcm_manager.mk', '-j4'],
            )
            for command in commands:
                subprocess.run(command, check=True, stdout=log, stderr=subprocess.STDOUT)
        events = directory / 'events.txt'
        result = subprocess.check_output([directory / 'Vltcm_manager', events], text=True)
        rows = events.read_text().splitlines(keepends=True)
        events.write_text(''.join(sorted(rows, key=lambda row: int(row.split(' ', 1)[0]))))
        (directory / 'timing.txt').write_text(result)
        print(result, end='', flush=True)


if __name__ == '__main__':
    main()
