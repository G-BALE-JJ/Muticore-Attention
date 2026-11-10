"""Actual same-worker matrix programming / native TU computation overlap."""
import argparse,json
from pathlib import Path
from collections import defaultdict
p=argparse.ArgumentParser();p.add_argument('path',type=Path);p.add_argument('--worker',type=int,default=0);a=p.parse_args()
perf=json.loads((a.path/'performance.json').read_text()) if (a.path/'performance.json').exists() else None
regions={phase:(perf[phase]['start_cycle']*1000,perf[phase]['end_cycle']*1000) for phase in ('prefill','decode')} if perf else {'gemv':(0,1<<63)}
intervals=defaultdict(list)
for line in open(a.path/'sst.log'):
 if '[RESOURCE_INTERVAL]' not in line or 'domain=array ' not in line:continue
 f=dict(x.split('=',1) for x in line.split() if '=' in x)
 if int(f['core'])!=a.worker or f['resource'] not in ('compute','matrix_broadcast'):continue
 start,end=int(f['start_tick']),int(f['done_tick'])
 for phase,(lo,hi) in regions.items():
  s,e=max(start,lo),min(end,hi)
  if s<e:intervals[phase,f['resource']].append((s,e))
def union(x):
 end=-1;total=0
 for s,e in sorted(x):total+=max(0,e-max(s,end));end=max(e,end)
 return total
out=[]
for phase in regions:
 c=intervals[phase,'compute'];w=intervals[phase,'matrix_broadcast'];cc=union(c);ww=union(w)
 out.append(dict(phase=phase,worker=a.worker,any_native_compute_cycles=cc/1000,matrix_programming_cycles=ww/1000,program_compute_overlap_cycles=(cc+ww-union(c+w))/1000))
(a.path/f'worker_{a.worker}_overlap.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(out,indent=2))
