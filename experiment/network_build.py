"""Build copied Merlin and memHierarchy sources in an isolated tree."""
import fcntl
import os
import subprocess
from build import ROOT

TREE=ROOT/'build/hybrid-elements'
def network_libraries():
    logs=ROOT/'experiment/build'
    logs.mkdir(exist_ok=True)
    with (logs/'.network-build.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return _build_network_libraries(logs)

def _build_network_libraries(logs):
    if not (TREE/'Makefile').exists():
        log=logs/'network-configure.log'
        with log.open('w') as f:
            subprocess.run([str(ROOT/'scripts/prepare_local_build.sh'),str(TREE)],stdout=f,stderr=subprocess.STDOUT,check=True)
            subprocess.run(['./autogen.sh'],cwd=TREE,stdout=f,stderr=subprocess.STDOUT,check=True)
            subprocess.run(['./configure','--with-sst-core=/local/sstcore',
                            '--with-ramulator2='+str(ROOT/'deps/ramulator2-2.1')],
                           cwd=TREE,env=dict(os.environ,CXXFLAGS='-O1 -g0'),stdout=f,stderr=subprocess.STDOUT,check=True)
    # Refresh edited copied sources and the embedded golem event ABI.
    golem_source=ROOT/'src/sst/elements/golem'
    golem_copy=TREE/'src/sst/elements/golem'
    # Retired module headers must not survive in the isolated build tree.
    for old in golem_copy.rglob('*.h'):
        if not (golem_source/old.relative_to(golem_copy)).exists():
            old.unlink()
    sources=list(golem_source.rglob('*.h'))
    for library in ('merlin','memHierarchy'):
        sources.extend(p for p in (ROOT/'src/sst/elements'/library).rglob('*')
                       if p.suffix in ('.h','.cc','.hh','.inc'))
    for source in sources:
        target=TREE/source.relative_to(ROOT)
        if not target.exists() or source.read_bytes()!=target.read_bytes():
            target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(source.read_bytes())
    paths=[]
    for library in ('merlin','memHierarchy'):
        directory=TREE/'src/sst/elements'/library
        with (logs/f'build-{library}.log').open('w') as log:
            subprocess.run(['make','-j6'],cwd=directory,stdout=log,stderr=subprocess.STDOUT,check=True)
        paths.append(directory/'.libs')
    return paths
