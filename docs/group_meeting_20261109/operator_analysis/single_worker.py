"""Single-worker TU occupancy. Read-only access to accepted simulation evidence."""
import argparse,bisect,csv,json,math,struct
from pathlib import Path
from collections import defaultdict
p=argparse.ArgumentParser();p.add_argument('--worker',type=int,default=0);p.add_argument('--source',type=Path);p.add_argument('--out',type=Path);args=p.parse_args()
HERE=Path(__file__).resolve().parent;SRC=(args.source or HERE.parents[2]/'prefill-decode-hybrid/experiment/optimized_dataflow_20261109/formal').resolve()
perf=json.load(open(SRC/'performance.json'));formal=json.load(open(SRC/'tu_utilization.json'))
assert 0<=args.worker<16
manifest=json.load(open(SRC/'manifest.json'));tpc=perf['ticks_per_cycle'];tus=64
checks=sorted(manifest['checks'],key=lambda c:c['address']);bases=[c['address'] for c in checks]
rs=[{k:int(v) for k,v in r.items()} for r in csv.DictReader(open(SRC/'trace.csv')) if int(r['worker'])==args.worker]
lookup={tuple(r[k] for k in ('wave','worker','mode','kind','step')):r for r in rs};assert len(lookup)==len(rs)
with open(SRC/'program.bin','rb') as f:
 h=struct.unpack('<4Q',f.read(32));f.seek(32+h[3])
 for i in range(h[2]):
  t=struct.unpack('<40Q',f.read(320))
  if t[1]!=args.worker or t[3]==7:continue
  r=lookup[(t[0],t[1],t[2],t[3],t[30])];r['expected']=r['launches']=0
  if t[3]!=1:op='Other (SFU / data / control)'
  elif t[16]:op={1:'Attention QK',2:'Attention PV'}[t[16]]
  else:
   c=checks[bisect.bisect_right(bases,t[5])-1]
   assert t[5]<c['address']+(c['rows']-1)*c['rs']+(c['cols']-1)*c['cs']+c['elem']
   op={'q':'QKV','k':'QKV','v':'QKV','o':'WO','gate':'Gate/Up','up':'Gate/Up','down':'Down','lm_head':'LM Head'}[c['name'].split('.')[-1]]
  if t[3]==1:r['expected']=t[7]*math.ceil(t[8]/64)*math.ceil(t[9]/64)
  r['operator']=op;r['phase']='prefill' if t[30]==0 else 'decode'
rs.sort(key=lambda r:r['worker_start_cycle']);starts=[r['worker_start_cycle']*tpc for r in rs]
assert all(a['worker_end_cycle']<=b['worker_start_cycle'] for a,b in zip(rs,rs[1:]))
groups=defaultdict(lambda:dict(busy=0,events=defaultdict(int)))
for line in open(SRC/'sst.log'):
 if '[RESOURCE_INTERVAL]' not in line or 'domain=array ' not in line or 'resource=compute ' not in line:continue
 fields=dict(s.split('=',1) for s in line.split() if '=' in s)
 if int(fields['core'])!=args.worker:continue
 a,b,n=[int(fields[k]) for k in ('start_tick','done_tick','client')]
 assert fields['ok']=='1' and b-a==64*tpc and 0<n<=64
 j=bisect.bisect_right(starts,a)-1;assert j>=0;r=rs[j]
 assert b<=r['worker_end_cycle']*tpc
 r['launches']+=n
 for op in (r['operator'],'TOTAL'):
  g=groups[(r['phase'],op)];g['busy']+=(b-a)*n;g['events'][a]+=n;g['events'][b]-=n
assert all(r['launches']==r['expected'] for r in rs)
def union(intervals):
 end=-1;total=0
 for a,b in sorted(intervals):total+=max(0,b-max(a,end));end=max(end,b)
 return total
ops=['QKV','WO','Gate/Up','Down','LM Head','Attention QK','Attention PV','Other (SFU / data / control)','TOTAL'];out=[]
for phase in ('prefill','decode'):
 for op in ops:
  jobs=[r for r in rs if r['phase']==phase and (op=='TOTAL' or r['operator']==op)]
  g=groups[(phase,op)];active=peak=0
  for _,delta in sorted(g['events'].items()):
   active+=delta;assert 0<=active<=64;peak=max(peak,active)
  assert active==0
  window=union((r['worker_start_cycle'],r['worker_end_cycle']) for r in jobs);duration=perf[phase]['latency_cycles'];busy=g['busy']/tpc
  out.append(dict(worker=args.worker,phase=phase,operator=op,tasks=len(jobs),tu_count=64,tu_busy_cycles=int(busy),phase_cycles=duration,operator_window_cycles=window,phase_compute_util_pct=100*busy/(64*duration),operator_window_compute_util_pct=100*busy/(64*window) if window else 0,peak_tus=peak,peak_spatial_pct=100*peak/64))
 total=out[-1];expected=formal['phases'][phase]['per_worker_compute_utilization_percent'][str(args.worker)]
 assert abs(total['phase_compute_util_pct']-expected)<1e-10
 assert sum(r['tu_busy_cycles'] for r in out if r['phase']==phase and r['operator']!='TOTAL')==total['tu_busy_cycles']
path=(args.out or HERE/f'worker_{args.worker}').resolve();path.mkdir(parents=True,exist_ok=True)
(path/'statistics.json').write_text(json.dumps(dict(source=str(SRC),worker=args.worker,tu_count=64,ticks_per_cycle=tpc,rows=out,validation='Per-task launches match descriptors; phase utilization matches formal per-worker statistics'),indent=2)+'\n')
with open(path/'statistics.csv','w') as f:
 w=csv.DictWriter(f,fieldnames=list(out[0]));w.writeheader();w.writerows(out)
lines=[f'# Worker {args.worker}：单 worker TU 利用率','',f'固定选择 worker {args.worker}，只统计其 64 个 TU；Prefill 与 Decode 均来自同一次正式验收，Decode 为两步累计。不改变模拟器、执行图或测量边界。','',
'## 阶段统计','',
'| 阶段 | 阶段 cycles | TU 忙周期之和（TU·cycles） | 阶段平均利用率 | 峰值 TU | 峰值空间利用率 |','|---|---:|---:|---:|---:|---:|']
for r in out:
 if r['operator']=='TOTAL':lines.append(f"| {r['phase'].capitalize()} | {r['phase_cycles']:,} | {r['tu_busy_cycles']:,} | {r['phase_compute_util_pct']:.6f}% | {r['peak_tus']} / 64 | {r['peak_spatial_pct']:.3f}% |")
lines+=['','阶段利用率 = 本 worker 的 TU 忙周期之和 / (64 × 完整阶段 cycles)。包含该 worker 等待其他 worker、依赖、数据的空闲周期。','',
'## 分算子统计','',
'| 算子 | Prefill 窗口内利用率 | Prefill 峰值 TU | Decode 窗口内利用率 | Decode 峰值 TU |','|---|---:|---:|---:|---:|']
for op in ops[:-1]:
 a,b=[next(r for r in out if r['phase']==phase and r['operator']==op) for phase in ('prefill','decode')]
 lines.append(f"| {op} | {a['operator_window_compute_util_pct']:.4f}% | {a['peak_tus']} / 64 | {b['operator_window_compute_util_pct']:.4f}% | {b['peak_tus']} / 64 |")
lines+=['',
'算子窗口内利用率 = 该算子在本 worker 上的 TU 忙周期之和 / (64 × 该算子在本 worker 上执行窗口的并集长度)。窗口为 worker_start_cycle 至 worker_end_cycle，包含任务内搬运、计算、写回等服务，排除任务之间空档。没有该算子任务的窗口时返回 0，需结合 CSV 的 tasks 判断。',
'', '注意：阶段平均利用率与算子窗口内利用率使用不同时间窗口，不能直接比较。单 worker 的结果不是把全机百分比乘以 16：分子也只保留该 worker 的工作量。负载均衡时，单 worker 的阶段平均值可能与全机值接近。worker 0 是固定样本，不代表所有 worker；全机峰值不能由它乘以 16 推算。',
'', '## 校验及产物','',
'- 每个任务原生 TU 计算启动数与 program.bin 描述符匹配。',
'- 阶段平均利用率与正式 tu_utilization.json 中 worker 对应条目一致。',
'- [CSV](statistics.csv) / [JSON](statistics.json)。',
'- [占用图 PNG](utilization.png) / [PDF](utilization.pdf) / [可编辑 SVG](utilization.svg)。仅展示空间峰值和 TU 计算利用率，不展示时间利用率。',
'', '复现：`python3 ../single_worker.py --worker '+str(args.worker)+'`；生成图表需 matplotlib，当前环境使用 `PYTHONPATH=/tmp/jjgong-plot-tools`。','']
(path/'REPORT.md').write_text('\n'.join(lines))
print('\n'.join(lines[:18]));print('Operator values:')
for r in out:
 if r['operator']!='TOTAL':print(r['phase'],r['operator'],round(r['operator_window_compute_util_pct'],6),r['peak_tus'])
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'serif','font.serif':['DejaVu Serif'],'font.size':10,'pdf.fonttype':42,'svg.fonttype':'none','savefig.facecolor':'white'})
fig,axs=plt.subplots(2,2,figsize=(10.4,6.5))
for i,(phase,color) in enumerate([('prefill','#527B9F'),('decode','#5C9587')]):
 selected=[r for r in out if r['phase']==phase and r['operator'] in ops[:7]]
 for j,(field,title) in enumerate([('peak_spatial_pct','Peak spatial TU utilization'),('operator_window_compute_util_pct','TU compute utilization within operator windows')]):
  ax=axs[i,j];vals=[r[field] for r in selected];ax.barh(range(7),vals,color=color,height=.62,edgecolor='#303B44',linewidth=.6,zorder=3)
  ax.set_yticks(range(7),ops[:7]);ax.invert_yaxis();limit=max(vals) or 1;ax.set_xlim(0,limit*1.27)
  for y,v in enumerate(vals):ax.text(v+limit*.02,y,f'{v:.2f}%',va='center',fontsize=9)
  ax.set_xlabel('Utilization (%)');ax.set_title(f'{phase.capitalize()}: {title}',fontsize=9.5)
  ax.grid(axis='x',linestyle='--',linewidth=.5,color='#D6DADF',zorder=0);ax.spines[['top','right']].set_visible(False)
fig.suptitle(f'Worker {args.worker} only: 64 TUs',fontsize=12);fig.tight_layout(h_pad=2,w_pad=2,rect=(0,0,1,.96))
for ext in ('png','pdf','svg'):fig.savefig(path/f'utilization.{ext}',dpi=400,bbox_inches='tight')
plt.close(fig)
