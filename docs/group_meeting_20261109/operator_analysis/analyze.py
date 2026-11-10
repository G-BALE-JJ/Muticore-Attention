"""Read accepted evidence; never rerun or modify simulation. All latencies in cycles."""
import argparse,bisect,csv,json,math,struct
from pathlib import Path
from collections import defaultdict
SCRIPT=Path(__file__).resolve().parent
p=argparse.ArgumentParser();p.add_argument('--source',type=Path);p.add_argument('--out',type=Path);args=p.parse_args()
HERE=(args.out or SCRIPT).resolve();HERE.mkdir(parents=True,exist_ok=True)
SRC=(args.source or SCRIPT.parents[2]/'prefill-decode-hybrid/experiment/optimized_dataflow_20261109/formal').resolve()
perf=json.load(open(SRC/'performance.json')); manifest=json.load(open(SRC/'manifest.json'))
tpc=perf['ticks_per_cycle']; workers=manifest['config']['workers']; tus=workers*64
network=json.load(open(SRC/'resolved_network.json'))
assert workers==16 and network['link_bw']=='100GB/s' and tpc==1000
checks=sorted(manifest['checks'],key=lambda x:x['address']); bases=[c['address'] for c in checks]
def tensor(addr):
 i=bisect.bisect_right(bases,addr)-1
 assert i>=0
 c=checks[i]
 assert addr<c['address']+(c['rows']-1)*c['rs']+(c['cols']-1)*c['cs']+c['elem'],(addr,c)
 return c['name']
rows=[{k:int(v) for k,v in r.items()} for r in csv.DictReader(open(SRC/'trace.csv'))]
def key(r):return tuple(r[k] for k in ('wave','worker','mode','kind','step'))
lookup={key(r):r for r in rows}; assert len(lookup)==len(rows)
with open(SRC/'program.bin','rb') as f:
 h=struct.unpack('<4Q',f.read(32)); f.seek(32+h[3])
 for i in range(h[2]):
  t=struct.unpack('<40Q',f.read(320))
  if t[3]==7:continue
  r=lookup[(t[0],t[1],t[2],t[3],t[30])]
  r['expected']=0;r['mac']=0;r['actual_launches']=0
  if t[3]==1:
   r['expected']=t[7]*math.ceil(t[8]/64)*math.ceil(t[9]/64)
   r['mac']=t[7]*t[8]*t[9]
   if t[16]: op={1:'Attention QK',2:'Attention PV'}[t[16]]
   else:
    name=tensor(t[5]);suffix=name.split('.')[-1]
    op={'q':'QKV','k':'QKV','v':'QKV','o':'WO','gate':'Gate/Up','up':'Gate/Up','down':'Down','lm_head':'LM Head'}[suffix]
  else:op='Other (SFU / data / control)'
  r['op']=op;r['phase']='prefill' if r['step']==0 else 'decode'
assert all('op' in r for r in rows)
byworker={w:sorted([r for r in rows if r['worker']==w],key=lambda r:r['worker_start_cycle']) for w in range(workers)}
starts={w:[r['worker_start_cycle']*tpc for r in rs] for w,rs in byworker.items()}
for rs in byworker.values():
 assert all(a['worker_end_cycle']<=b['worker_start_cycle'] for a,b in zip(rs,rs[1:]))
groups={}
def group(phase,op):
 return groups.setdefault((phase,op),dict(changes=defaultdict(int),busy_ticks=0,resources=defaultdict(lambda:dict(events=0,bytes=0,service_ticks=0))))
# Streaming is deliberate: sst.log is ~828 MB.
for line in open(SRC/'sst.log'):
 if '[RESOURCE_INTERVAL]' not in line or 'domain=array ' not in line:continue
 f=dict(s.split('=',1) for s in line.split() if '=' in s)
 w=int(f['core']); a=int(f['start_tick']); b=int(f['done_tick'])
 j=bisect.bisect_right(starts[w],a)-1
 assert j>=0
 r=byworker[w][j]
 assert b<=r['worker_end_cycle']*tpc,(f,r)
 for op in (r['op'],'TOTAL'):
  g=group(r['phase'],op);res=g['resources'][f['resource']]
  res['events']+=1;res['bytes']+=int(f['bytes']);res['service_ticks']+=b-a
  if f['resource']=='compute':
   n=int(f['client']);assert f['ok']=='1' and b-a==64*tpc and 0<n<=64
   g['busy_ticks']+=(b-a)*n;g['changes'][a]+=n;g['changes'][b]-=n
 if f['resource']=='compute':r['actual_launches']+=int(f['client'])
assert all(r['actual_launches']==r['expected'] for r in rows),'Per-task launch mismatch'

def union_length(intervals):
 end=-1;length=0
 for a,b in sorted(intervals):
  length+=max(0,b-max(a,end));end=max(b,end)
 return length
order=['QKV','WO','Gate/Up','Down','LM Head','Attention QK','Attention PV','Other (SFU / data / control)','TOTAL']
result=[]; resource_output={}
for phase in ('prefill','decode'):
 for op in order:
  rs=[r for r in rows if r['phase']==phase and (op=='TOTAL' or r['op']==op)]
  g=group(phase,op);busy=g['busy_ticks']/tpc
  active=peak=0
  for tick,delta in sorted(g['changes'].items()):
   active+=delta;peak=max(peak,active);assert 0<=active<=tus
  assert active==0
  duration=perf[phase]['latency_cycles']
  window=union_length((r['worker_start_cycle'],r['worker_end_cycle']) for r in rs)
  reads=sum(r['hbm_read_bytes'] for r in rs);writes=sum(r['hbm_write_bytes'] for r in rs)
  perworkerread=[sum(r['hbm_read_bytes'] for r in rs if r['worker']==w) for w in range(workers)]
  perworkerwrite=[sum(r['hbm_write_bytes'] for r in rs if r['worker']==w) for w in range(workers)]
  # 4 HBM-facing NICs, each 100 GB/s = 100 payload B/cycle at 1 GHz.
  # Independent directions; control/header/flit overhead ignored -> optimistic bound.
  hbm_lb=math.ceil(max(reads,writes)/400)
  worker_lb=math.ceil(max(perworkerread+perworkerwrite)/100)
  compute_lb=math.ceil(busy/tus)
  mac=sum(r['mac'] for r in rs)
  rec=dict(phase=phase,operator=op,tasks=len(rs),window_cycles=window,phase_cycles=duration,
   tu_busy_cycles=int(busy),peak_tus=peak,peak_spatial_pct=100*peak/tus,
   window_compute_util_pct=100*busy/(tus*window) if window else 0,
   phase_compute_contribution_pct=100*busy/(tus*duration),
   useful_macs=mac,logical_compute_lb_cycles=math.ceil(mac/(tus*64)),
   padded_compute_lb_cycles=compute_lb,hbm_read_bytes=reads,hbm_write_bytes=writes,
   memory_endpoint_lb_cycles=hbm_lb,worker_endpoint_lb_cycles=worker_lb,
   payload_lb_cycles=max(hbm_lb,worker_lb),combined_lb_cycles=max(compute_lb,hbm_lb,worker_lb),
   reference_cycles=duration if op=='TOTAL' else window)
  rec['reference_over_lb']=rec['reference_cycles']/rec['combined_lb_cycles'] if rec['combined_lb_cycles'] else None
  result.append(rec)
  resource_output[phase+'/'+op]={k:dict(events=v['events'],bytes=v['bytes'],service_cycles=v['service_ticks']/tpc) for k,v in g['resources'].items()}
 for attr,expected in [('tu_busy_cycles',json.load(open(SRC/'tu_utilization.json'))['phases'][phase]['tu_busy_cycles']),('hbm_read_bytes',perf[phase]['hbm_read_bytes']),('hbm_write_bytes',perf[phase]['hbm_write_bytes'])]:
  total=next(x for x in result if x['phase']==phase and x['operator']=='TOTAL')
  assert total[attr]==expected,(phase,attr,total[attr],expected)
  assert sum(x[attr] for x in result if x['phase']==phase and x['operator']!='TOTAL')==expected
with open(HERE/'operator_statistics.csv','w') as f:
 writer=csv.DictWriter(f,fieldnames=list(result[0]));writer.writeheader();writer.writerows(result)
(HERE/'operator_statistics.json').write_text(json.dumps(dict(source=str(SRC),ticks_per_cycle=tpc,workers=workers,tus=tus,rows=result,array_resources=resource_output,validation='Every task TU launch count matches descriptor; phase busy/read/write totals match formal evidence'),indent=2)+'\n')
for r in result:print(r['phase'],r['operator'],f"window={r['window_cycles']:,} U={r['window_compute_util_pct']:.4f}% phase={r['phase_compute_contribution_pct']:.4f}% peak={r['peak_tus']} computeLB={r['padded_compute_lb_cycles']:,} memoryLB={r['payload_lb_cycles']:,} gap={r['reference_over_lb']:.2f}")
