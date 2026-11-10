"""Audit paired formal evidence and publish cycle-only tables/figures."""
import argparse,csv,hashlib,json,os,subprocess,sys
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/'experiment'))
from tu_utilization import summarize
OUT=ROOT.parent/'docs/group_meeting_20261109/decode_pipeline_20261110'
p=argparse.ArgumentParser();p.add_argument('--baseline',default='formal_baseline');p.add_argument('--candidate',default='formal_candidate');p.add_argument('--out',type=Path);a=p.parse_args()
OUT=(a.out or OUT).resolve();OUT.mkdir(parents=True,exist_ok=True)
paths={key:HERE/name for key,name in [('baseline',a.baseline),('candidate',a.candidate)]}
perf={};util={};worker={};operators={};overlap={};validation={}
for key,path in paths.items():
 v=json.loads((path/'validation.json').read_text());assert v['passed'] and v['cache_exact'] and v['architecture_audit']=='PASS'
 validation[key]=v
 perf[key]=json.loads((path/'performance.json').read_text())
 print('Summarizing native compute:',key,flush=True)
 util[key]=summarize(path)
 env=dict(os.environ,PYTHONPATH='/tmp/jjgong-plot-tools'+(':'+os.environ['PYTHONPATH'] if os.environ.get('PYTHONPATH') else ''))
 with open(OUT/(key+'_worker.log'),'w') as log:
  subprocess.run([sys.executable,str(ROOT.parent/'docs/group_meeting_20261109/operator_analysis/single_worker.py'),'--source',str(path),'--out',str(OUT/key/'worker_0')],env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
 worker[key]=json.loads((OUT/key/'worker_0/statistics.json').read_text())
 with open(OUT/(key+'_operators.log'),'w') as log:
  subprocess.run([sys.executable,str(ROOT.parent/'docs/group_meeting_20261109/operator_analysis/analyze.py'),'--source',str(path),'--out',str(OUT/key)],stdout=log,stderr=subprocess.STDOUT,check=True)
 operators[key]=json.loads((OUT/key/'operator_statistics.json').read_text())
 subprocess.run([sys.executable,str(HERE/'analyze_overlap.py'),str(path)],stdout=subprocess.DEVNULL,check=True)
 overlap[key]=json.loads((path/'worker_0_overlap.json').read_text())
# Same executable build, hardware / numerics, inputs and oracle.
prov={k:json.loads((p/'provenance.json').read_text())['sha256'] for k,p in paths.items()}
common=set(prov['baseline'])&set(prov['candidate'])
changed=[name for name in common if prov['baseline'][name]!=prov['candidate'][name]]
# Program path keys differ; compare all shared keys (code and libraries) exactly.
assert not changed,changed
assert set(prov['baseline'])-common=={'experiment/decode_pipeline_20261110/'+a.baseline+'/program.bin'}
assert set(prov['candidate'])-common=={'experiment/decode_pipeline_20261110/'+a.candidate+'/program.bin'}
manifest={k:json.loads((p/'manifest.json').read_text()) for k,p in paths.items()}
for field in ('architecture','ltcm','attention_contract','sfu_precision','sfu_nonlinear','norm_reduction','managers','workers','prompt','decode','layers','heads','kv_heads','dim','hidden','intermediate','vocab','seed','hbm_node_mib'):
 assert manifest['baseline']['config'][field]==manifest['candidate']['config'][field],field
assert manifest['baseline']['checks']==manifest['candidate']['checks']
assert validation['baseline']['tokens']==validation['candidate']['tokens']
def digest(path,offset=0,length=None):
 h=hashlib.sha256()
 with open(path,'rb') as f:
  f.seek(offset)
  while length is None or length:
   b=f.read(1<<20 if length is None else min(1<<20,length))
   if not b:break
   h.update(b)
   if length is not None:length-=len(b)
  assert length in (None,0)
 return h.hexdigest()
import struct
initial_hashes={};oracle_hashes={}
for key,path in paths.items():
 with open(path/'program.bin','rb') as f:h=struct.unpack('<4Q',f.read(32))
 initial_hashes[key]=digest(path/'program.bin',32,h[3]);oracle_hashes[key]=digest(path/'golden.bin')
assert len(set(initial_hashes.values()))==len(set(oracle_hashes.values()))==1
for phase in ('prefill','decode'):
 assert util['baseline']['phases'][phase]['tu_busy_cycles']==util['candidate']['phases'][phase]['tu_busy_cycles']
result=dict(unit='cycle',comparison='Same-build, fixed hardware/numerics, unchanged input image and independent oracle',common_source_and_library_hashes=len(common),initial_sha256=initial_hashes,oracle_sha256=oracle_hashes,performance=perf,tu_utilization=util,worker_0=worker,matrix_compute_overlap_worker_0=overlap,validation={k:{f:v[f] for f in ('passed','cache_exact','bitwise_tensors','total_tensors','checked_values','tokens','architecture_audit')} for k,v in validation.items()})
(OUT/'comparison.json').write_text(json.dumps(result,indent=2)+'\n')
rows=[]
for metric in ('ttft_cycles','tpot_cycles','total_latency_cycles'):
 b,c=perf['baseline'][metric],perf['candidate'][metric]
 rows.append(dict(metric=metric,baseline_cycles=b,candidate_cycles=c,reduction_percent=100*(b-c)/b,speedup=b/c))
with open(OUT/'latency.csv','w') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def wr(key,phase,op):return next(r for r in worker[key]['rows'] if r['phase']==phase and r['operator']==op)
cfg=manifest['candidate']['config']
flags=' '.join(flag for key,flag in [('gemv_pipeline','--gemv-pipeline'),('gemv_coalesce','--gemv-coalesce'),('prefill_single_row_n','--prefill-single-row-n'),('prefill_preserve_owner','--prefill-preserve-owner')] if cfg.get(key))
lines=['# Decode 预取与计算流水：同构建端到端验收','',
f"配置：单请求 S={cfg['prompt']}、{cfg['layers']} 层、hidden={cfg['hidden']}、FFN={cfg['intermediate']}、vocab={cfg['vocab']}，Prefill 后 {cfg['decode']} 步 Decode；{cfg['workers']} worker × 64 TU。保持基线的输入、合成权重、FP16 数值契约、NoC/HBM/LTCM/TE/TU/SFU 资源。所有延迟单位为 cycles。",'',
'## 修改内容','',
'- **逐 TU 推进**：权重装载、输入分发完成的 TU 尽早计算，取消每个 K 块“整组权重全齐再统一启动”的屏障。每个 TU 的 K 累加顺序不变。',
'- **编程与计算交错**：同时仅保留一个未完成的权重编程请求，避免把输入分发堵在一串矩阵编程之后；其他 TU 的权重编程可与已启动 TU 的计算重叠。',
'- **有限前瞻**：复用原 4 × 8 KiB GM 权重 staging 槽位。TU 上只有原单 operand context，不覆盖正在计算的 TU 权重；上一轮最后的计算可与下一轮取数重叠。',
'- **宽投影合并搬运**：单 worker N≥2048 且 K 为 64 的整数倍时，一次合并最多 4 个相邻 N 块，降低小 DMA 请求开销。窄矩阵和 K 尾块保留逐块搬运；该策略是经测试的保守选择，不宣称所有形状全局最优。',
'- **Prefill 单行宽投影复用**：M=1、N≥workers×2048、K 对齐时使用同一 N 并行路径，覆盖正式规模的 LM Head；其他多行 Prefill 保持原 reuse-window 路径。',
f'- 本对照实际启用：`{flags}`。其他实验开关关闭；关闭全部开关可在同一构建运行旧规则。默认值保留关闭，避免将局部收益推广到尚未验收的形状。','',
'## 正式端到端结果','',
('**结论：候选端到端延迟改善，可针对本配置显式采用。**' if perf['candidate']['total_latency_cycles']<perf['baseline']['total_latency_cycles'] else '**结论：候选端到端延迟回退，不采用；保留原规则作为默认。**'),' ',
'| 指标 | 原规则 | 新规则 | 延迟下降 |','|---|---:|---:|---:|']
for r in rows:lines.append(f"| {dict(ttft_cycles='Prefill / TTFT',tpot_cycles='平均 TPOT（cycles/token）',total_latency_cycles='完整端到端')[r['metric']]} | {r['baseline_cycles']:,.1f} | {r['candidate_cycles']:,.1f} | {r['reduction_percent']:.3f}% |")
lines+=['','Decode 每步：','','| 步骤 | 原规则 cycles | 新规则 cycles |','|---|---:|---:|']
for b,c in zip(perf['baseline']['decode']['steps'],perf['candidate']['decode']['steps']):lines.append(f"| {b['step']} | {b['latency_cycles']:,} | {c['latency_cycles']:,} |")
lines+=['','## Worker 0 利用率（仅 64 TU）','',
'阶段平均值以完整阶段 cycles 为分母；算子窗口值以本 worker 上该算子服务窗口并集为分母。两者均以 64 TU 归一化。','',
'| 阶段 | 原阶段平均利用率 | 新阶段平均利用率 | 原峰值 TU | 新峰值 TU |','|---|---:|---:|---:|---:|']
for phase in ('prefill','decode'):
 b,c=wr('baseline',phase,'TOTAL'),wr('candidate',phase,'TOTAL')
 lines.append(f"| {phase.capitalize()} | {b['phase_compute_util_pct']:.6f}% | {c['phase_compute_util_pct']:.6f}% | {b['peak_tus']}/64 | {c['peak_tus']}/64 |")
lines+=['','| 算子 | 原 Prefill 窗口内利用率 | 新 Prefill | 原 Decode 窗口内利用率 | 新 Decode |','|---|---:|---:|---:|---:|']
ops=['QKV','WO','Gate/Up','Down','LM Head','Attention QK','Attention PV']
for op in ops:
 vals=[wr(k,phase,op)['operator_window_compute_util_pct'] for phase in ('prefill','decode') for k in ('baseline','candidate')]
 lines.append('| '+op+' | '+' | '.join(f'{v:.4f}%' for v in vals)+' |')
lines+=['','峰值 TU 数下降不等于吞吐下降：旧策略集中启动，新策略分散启动。TU 计算工作量保持不变，应结合平均利用率和端到端周期判断效果。此图不绘制时间利用率。','',
'## 全机利用率（1024 TU，另列以免混淆）','',
'| 阶段 | 原平均 TU 利用率 | 新平均 TU 利用率 | TU 忙工作量相同 |','|---|---:|---:|---:|']
for phase in ('prefill','decode'):
 b,c=util['baseline']['phases'][phase],util['candidate']['phases'][phase]
 lines.append(f"| {phase.capitalize()} | {b['compute_utilization_percent']:.6f}% | {c['compute_utilization_percent']:.6f}% | {b['tu_busy_cycles']:,.0f} TU·cycles |")
lines+=['','## 原生 trace 的重叠证据','',
'以下为 worker 0 上矩阵编程区间与实际 TU 计算区间的交集长度，单位 cycles；区间先取并集，不把多个 TU 重复计时。它不是独占延迟分解。','',
'| 阶段 | 原编程–计算重叠 | 新编程–计算重叠 |','|---|---:|---:|']
for phase in ('prefill','decode'):
 vals=[next(r['program_compute_overlap_cycles'] for r in overlap[k] if r['phase']==phase) for k in ('baseline','candidate')]
 lines.append(f'| {phase.capitalize()} | {vals[0]:,.0f} | {vals[1]:,.0f} |')
lines+=['','## 验收与适用范围','',
'- 两组逐张量逐位验收、KV 完整性及架构审计通过；输入 HBM image 与独立 golden image SHA-256 相同。',
f"- 共同源码/库的 {len(common)} 个 SHA-256 完全一致，只有程序描述符及对应依赖/驻留计划按调度变化；无新增 operand bank、存储容量、DMA 槽位或内存端口。",
f"- 两组生成 token 均为 {validation['candidate']['tokens']}；候选通过 {validation['candidate']['bitwise_tensors']:,}/{validation['candidate']['total_tensors']:,} 张量、{validation['candidate']['checked_values']:,} 值逐位校验。",
'- 20 项 Python 测试、真实 NoC/HBM GEMV 的窄矩阵 / K 尾块 / N 尾块 / 多波次任务及两层小模型对照通过。',
'- 无条件合并搬运曾使小模型回退，未采用；最终规则对窄投影保留逐块策略。实验历史和不完整运行保留作审计，不作为最终性能证据。',
'- 另一个 K=64、vocab=32769 的小模型仍从 107,942 回退到 114,690 cycles；该规则不是所有形状的通用默认优化，因此保持显式启用，正式采用结论仅针对本报告配置。',
'- 与正式 LM Head 同形状的独立真实 GEMV（K=2048、N=128256、16 worker）由 2,904,310 降为 2,808,411 cycles；这只是局部对照，不替代完整请求。',
'- 仍受单行 GEMV 的低权重复用、内存服务、有限 N 并行度等限制，不应据此承诺接近 100% 平均 TU 利用率。完整关键路径停顿占比尚未归因。','',
'## 文件与复现','',
'- [原生事件流水图](pipeline_overlap.png) / [可编辑 SVG](pipeline_overlap.svg)：来自最终微测试前四个 N 块，展示真实编程/计算重叠。',
'- [端到端延迟图](latency.png) / [PDF](latency.pdf) / [可编辑 SVG](latency.svg)。',
'- [Worker 0 算子利用率对比图](worker_0_utilization.png) / [PDF](worker_0_utilization.pdf) / [可编辑 SVG](worker_0_utilization.svg)。',
'- [原规则 worker 0 明细](baseline/worker_0/REPORT.md) / [新规则 worker 0 明细](candidate/worker_0/REPORT.md)。',
'- [完整对照 JSON](comparison.json) / [延迟 CSV](latency.csv)；各规则目录含全部算子流量、计算工作量及下界 CSV/JSON。',
'', '```bash','cd '+str(ROOT),
'HYBRID_HOST_FP16_SIMD=1 HYBRID_REFERENCE_BACKEND=simd OMP_NUM_THREADS=8 \\',
'GOLEM_CRITICAL_PATH_TRACE=1 GOLEM_RESOURCE_TRACE_DOMAINS=array \\',
'python3 experiment/replay_pipeline.py --out experiment/decode_pipeline_20261110/formal_baseline',
'HYBRID_HOST_FP16_SIMD=1 HYBRID_REFERENCE_BACKEND=simd OMP_NUM_THREADS=8 \\',
'GOLEM_CRITICAL_PATH_TRACE=1 GOLEM_RESOURCE_TRACE_DOMAINS=array \\',
'python3 experiment/replay_pipeline.py '+flags+' \\',
'  --out experiment/decode_pipeline_20261110/'+a.candidate,
'PYTHONPATH=/tmp/jjgong-plot-tools python3 experiment/decode_pipeline_20261110/finalize.py','```','',
'重放直接复用已通过验收的原始输入和独立 oracle，不把 oracle 或片上观察数据作为运行输入；重新生成受调度影响的描述符、依赖和驻留计划。其描述符与正常 Program 生成器的一致性已有测试。正式运行使用真实 Merlin/Directory/Ramulator2 路径。','']
(OUT/'REPORT.md').write_text('\n'.join(lines))
# Plots are reproducible from the completed paired evidence only.
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
plt.rcParams.update({'font.family':'serif','font.serif':['DejaVu Serif'],'font.size':10,'pdf.fonttype':42,'svg.fonttype':'none','savefig.facecolor':'white'})
fig,axs=plt.subplots(1,3,figsize=(9,3.5))
for ax,r,title in zip(axs,rows,['Prefill / TTFT','Decode / TPOT','End-to-end']):
 vals=[r['baseline_cycles'],r['candidate_cycles']]
 ax.bar([0,1],vals,color=['#A3AFBB','#5C9587'],edgecolor='#35404A',linewidth=.6,width=.55,zorder=3)
 ax.set_xticks([0,1],['Original','Pipeline']);ax.set_ylim(0,max(vals)*1.22);ax.set_title(title);ax.set_ylabel('Cycles/token' if 'TPOT' in title else 'Cycles')
 ax.ticklabel_format(axis='y',style='sci',scilimits=(0,0));ax.grid(axis='y',linestyle='--',linewidth=.5,color='#D3D8DD',zorder=0);ax.spines[['top','right']].set_visible(False)
 for i,v in enumerate(vals):ax.text(i,v+max(vals)*.03,f'{v:,.1f}' if v%1 else f'{v:,.0f}',ha='center',fontsize=8)
fig.tight_layout(w_pad=2)
for ext in ('png','pdf','svg'):fig.savefig(OUT/f'latency.{ext}',dpi=400,bbox_inches='tight')
plt.close(fig)
fig,axs=plt.subplots(1,2,figsize=(10,4.8))
for ax,phase in zip(axs,('prefill','decode')):
 y=np.arange(len(ops))
 for offset,key,color,label in [(-.18,'baseline','#A3AFBB','Original'),(.18,'candidate','#5C9587','Pipeline')]:
  vals=[wr(key,phase,op)['operator_window_compute_util_pct'] for op in ops]
  ax.barh(y+offset,vals,height=.32,color=color,edgecolor='#35404A',linewidth=.4,label=label,zorder=3)
  vmax=max(wr(k,phase,op)['operator_window_compute_util_pct'] for k in paths for op in ops)
  for yy,v in zip(y+offset,vals):ax.text(v+vmax*.02,yy,f'{v:.3f}%' if vmax<1 else f'{v:.2f}%',va='center',fontsize=7.5)
 ax.set_yticks(y,ops);ax.invert_yaxis();ax.set_xlim(0,vmax*1.25);ax.set_xlabel('TU compute utilization within operator windows (%)');ax.set_title(phase.capitalize()+' — worker 0, 64 TUs');ax.spines[['top','right']].set_visible(False);ax.grid(axis='x',linestyle='--',linewidth=.5,color='#D3D8DD',zorder=0)
axs[0].legend(frameon=False,loc='lower right');fig.tight_layout(w_pad=2)
for ext in ('png','pdf','svg'):fig.savefig(OUT/f'worker_0_utilization.{ext}',dpi=400,bbox_inches='tight')
plt.close(fig)
if a.out is None:(HERE/'REPORT.md').write_text('# Final accepted comparison\n\nSee ['+str(OUT/'REPORT.md')+']('+str(OUT/'REPORT.md')+').\n')
print(OUT/'REPORT.md',flush=True)
