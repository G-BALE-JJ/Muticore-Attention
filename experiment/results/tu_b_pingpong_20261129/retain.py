"""Byte-check shared artifacts and losslessly archive SST logs."""
from concurrent.futures import ThreadPoolExecutor
import filecmp
import json
import os
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent
REFERENCE = HERE.with_name('ltcm_exchange_window_20261129')


def compress(path):
    archive = path.with_name(path.name + '.zst')
    if not archive.is_file():
        subprocess.run(['zstd', '-q', '-3', '--', str(path)], check=True)
    with subprocess.Popen(['zstd', '-qdc', '--', str(archive)], stdout=subprocess.PIPE) as data:
        matches = subprocess.run(['cmp', '-s', '--', str(path), '-'], stdin=data.stdout).returncode == 0
        data.stdout.close()
        assert data.wait() == 0 and matches, path
    path.unlink()


def retain(path):
    shape = path.name.split('-')[0]
    target = REFERENCE / f'{shape}-reused'
    validation = json.loads((path / 'validation.json').read_text())
    assert validation['passed'] and validation['cache_exact'] and validation['architecture_audit'] == 'PASS'
    assert not list(path.glob('hbm_*node*.bin'))
    for name in ('output.bin', 'resident_observed.bin'):
        actual, archived = path / name, target / name
        if actual.samefile(archived):
            continue
        if filecmp.cmp(actual, archived, shallow=False):
            temporary = actual.with_name('.' + name + '.shared')
            os.link(archived, temporary)
            os.replace(temporary, actual)
    log = path / 'sst.log'
    if log.is_file():
        compress(log)


if __name__ == '__main__':
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs = []
        for path in sorted(HERE.glob('s*')):
            if (path / 'candidate.json').is_file():
                jobs.append(pool.submit(retain, path))
        for future in jobs:
            future.result()
