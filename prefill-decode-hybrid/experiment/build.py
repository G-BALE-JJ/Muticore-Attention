#!/usr/bin/env python3
from pathlib import Path
import subprocess
import hashlib
import os
ROOT = Path(__file__).resolve().parents[1]
BUILD = Path(os.environ.get('HYBRID_BUILD_DIRECTORY',str(ROOT / 'experiment/build'))).resolve()
def build():
    BUILD.mkdir(exist_ok=True)
    (BUILD/'sst_config.h').write_text('// Standalone golem build; no optional external DRAM backends.\n')
    flags = ['g++', '-std=c++17', '-O1', '-shared', '-fPIC', '-Wno-deprecated-declarations',
             '-I/local/sstcore/include', '-I'+str(BUILD), '-I' + str(ROOT / 'src')]
    # Only copied architecture sources. Never link the parent project's install.
    inputs = [ROOT / 'experiment/elements.cpp', ROOT / 'src/sst/elements/golem/sfu/sfu.cc',
              ROOT / 'src/sst/elements/golem/globalmemory/globalmemory.cc',
              ROOT / 'src/sst/elements/golem/requestscheduler/requestscheduler.cc']
    headers = sorted((ROOT / 'src/sst/elements/golem').rglob('*.h'))
    def target(name, sources, deps, extra=()):
        out = BUILD / name
        digest = hashlib.sha256((' '.join(flags) + str(extra)).encode())
        for p in sources + deps:
            digest.update(str(p.relative_to(ROOT)).encode()); digest.update(p.read_bytes())
        sig = out.with_suffix('.sha256')
        if not out.exists() or not sig.exists() or sig.read_text() != digest.hexdigest():
            subprocess.run(flags + [str(p) for p in sources] + list(extra) + ['-o', str(out)], check=True)
            sig.write_text(digest.hexdigest())
    target('libgolem.so', inputs, headers)
    target('libhybrid.so', [ROOT/'src/sst/elements/golem/hybrid/hybridRuntime.cc'], headers+[BUILD/'libgolem.so'],
           ['-L'+str(BUILD), '-Wl,-rpath,'+str(BUILD), '-Wl,--no-as-needed', '-lgolem'])
    return BUILD
if __name__ == '__main__':
    print(build())
