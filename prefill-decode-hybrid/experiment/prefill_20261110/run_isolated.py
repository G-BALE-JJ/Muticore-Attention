"""Run experiments against a separate build without replacing active libraries."""
import argparse
import json
import os
import sys
import time
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
import build
build.BUILD=HERE/'retain_build'
from replay_pipeline import Replay
from run import run_prepared
p=argparse.ArgumentParser()
p.add_argument('--source',required=True)
p.add_argument('--out',required=True)
p.add_argument('--packed-weights',action='store_true')
p.add_argument('--retain-a',action='store_true')
a=p.parse_args()
os.environ['GOLEM_REUSE_WINDOW_RETAIN_A']='1' if a.retain_a else '0'
program=Replay(a.source,pipeline=True,packed_weights=a.packed_weights)
program.config['retain_a']=a.retain_a
start=time.monotonic()
result=run_prepared(program,a.out,sim_timeout=86400,max_cycles=10000000000)
(Path(a.out)/'host_timing.json').write_text(json.dumps(dict(total_wall_seconds=time.monotonic()-start,
    boundary='Replay preparation, build checks, SST, output collection and validation',
    concurrent_other_runs=True),indent=2)+'\n')
print(json.dumps(result,indent=2))
