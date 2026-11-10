"""Render analysis report and editable paper figures from audited statistics."""
import json,math
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
HERE=Path(__file__).resolve().parent
d=json.load(open(HERE/'operator_statistics.json'));rows=d['rows'];src=Path(d['source'])
perf=json.load(open(src/'performance.json'))
ops=['QKV','WO','Gate/Up','Down','LM Head','Attention QK','Attention PV']
def select(phase,op):return next(r for r in rows if r['phase']==phase and r['operator']==op)
plt.rcParams.update({'font.family':'serif','font.serif':['DejaVu Serif'],'font.size':10,'axes.linewidth':.7,'pdf.fonttype':42,'svg.fonttype':'none','savefig.facecolor':'white'})
colors={'prefill':'#527B9F','decode':'#5C9587'}
fig,axs=plt.subplots(2,2,figsize=(10.4,6.5))
for i,phase in enumerate(colors):
 rs=[select(phase,o) for o in ops]
 for j,(field,title) in enumerate([('peak_spatial_pct','Peak spatial TU utilization'),('window_compute_util_pct','TU compute utilization within operator windows')]):
  ax=axs[i,j];vals=[r[field] for r in rs];y=np.arange(len(ops))
  ax.barh(y,vals,color=colors[phase],height=.62,edgecolor='#303B44',linewidth=.6,zorder=3)
  ax.set_yticks(y,ops);ax.invert_yaxis();ax.set_xlim(0,max(vals)*1.29)
  for yy,v in zip(y,vals):ax.text(v+max(vals)*.025,yy,f'{v:.3f}%' if v<1 else f'{v:.2f}%',va='center',fontsize=9)
  ax.set_xlabel('Utilization (%)');ax.set_title(f'({"abcd"[i*2+j]}) {phase.capitalize()}: {title}',fontsize=9.7,pad=10)
  ax.grid(axis='x',color='#D6DADF',linestyle='--',linewidth=.5,zorder=0);ax.spines[['top','right']].set_visible(False)
fig.tight_layout(h_pad=2.4,w_pad=2)
for ext in ('png','pdf','svg'):fig.savefig(HERE/f'operator_utilization.{ext}',dpi=400,bbox_inches='tight')
plt.close(fig)
fig,axs=plt.subplots(1,2,figsize=(11,5.4))
for ax,phase in zip(axs,colors):
 rs=[select(phase,o) for o in ops+['TOTAL']];y=np.arange(len(rs))
 for offset,field,color,label in [(-.24,'padded_compute_lb_cycles','#A8B5C1','TU compute lower bound'),(0,'payload_lb_cycles','#74A99A','Memory payload lower bound'),(.24,'reference_cycles','#4B6077','Measured operator window / phase')]:
  ax.barh(y+offset,[r[field] for r in rs],height=.22,color=color,label=label,zorder=3)
 ax.set_yticks(y,ops+['PHASE']);ax.invert_yaxis();ax.set_xscale('log');ax.set_xlim(60,1e8)
 ax.set_xlabel('Cycles (log scale)');ax.set_title(phase.capitalize());ax.spines[['top','right']].set_visible(False);ax.grid(axis='x',which='major',linestyle='--',linewidth=.5,color='#CCD2D8',zorder=0)
handles,labels=axs[0].get_legend_handles_labels();fig.legend(handles,labels,loc='lower center',ncol=3,fontsize=8.5,frameon=False)
fig.tight_layout(rect=(0,.07,1,1),w_pad=2)
for ext in ('png','pdf','svg'):fig.savefig(HERE/f'operator_lower_bounds.{ext}',dpi=400,bbox_inches='tight')
plt.close(fig)

lines=['# Prefill / Decode：算子占用与延迟下界','',
'分析日期：2026-11-10。证据为 2026-11-09 正式通过验收的 optimized_dataflow 运行，未重跑或修改模拟器。',
'', '## 配置与统计边界','',
'- 单请求，输入 S=1024，2 层，hidden=2048，FFN=8192，vocab=128256；Prefill 产生首 token，之后执行 2 步 Decode。',
'- 16 worker × 64 TU = 1024 TU；每 TU 64 CU；原生计算事件每次 64 cycles。1 GHz，1000 ticks/cycle。',
'- Prefill：[1, 44,550,923) cycles；Decode：[44,550,923, 55,665,170) cycles，包含 56 cycles 模式切换。',
'- 所有延迟单位为 cycles。TU busy 的单位为 TU·cycles；它是资源工作量，不能当作单次延迟。',
'- 本报告的利用率均衡量 TU 计算占用，不是“至少一个 TU 活跃”的时间利用率，也不是 SFU/ALU/CU 的有效运算利用率。',
'', '## 阶段总览','',
'| 阶段 | 实测延迟 | TU 忙工作量（TU·cycles） | 平均 TU 计算利用率 | 峰值同时计算 TU | 计算下界 | 内存端点流量下界 | 实测 / 综合下界 |',
'|---|---:|---:|---:|---:|---:|---:|---:|']
for phase in colors:
 r=select(phase,'TOTAL');lines.append(f"| {phase.capitalize()} | {r['phase_cycles']:,} | {r['tu_busy_cycles']:,} | {r['phase_compute_contribution_pct']:.4f}% | {r['peak_tus']}/1024 | {r['padded_compute_lb_cycles']:,} | {r['payload_lb_cycles']:,} | {r['reference_over_lb']:.2f}× |")
lines+=['','Decode 单步补充：','','| 步骤 | 实测 cycles/token | 计算下界 | 内存端点流量下界 |','|---|---:|---:|---:|']
for s in perf['decode']['steps']:
 lb=math.ceil(max(s['hbm_read_bytes'],s['hbm_write_bytes'])/400)
 lines.append(f"| Decode {s['step']} | {s['latency_cycles']:,} | 6,000 | {lb:,} |")
lines+=['',f"平均 TPOT 为 {perf['tpot_cycles']:,.1f} cycles/token。第一步包含 56 cycles 的阶段切换。",'']
for phase in colors:
 lines += [f'## {phase.capitalize()} 算子明细','',
'| 算子 | 执行窗口并集 cycles | TU 忙工作量 | 窗口内 TU 利用率 | 对阶段平均利用率的贡献 | 峰值 TU | 计算下界 | 流量下界 |',
'|---|---:|---:|---:|---:|---:|---:|---:|']
 for op in ops+['Other (SFU / data / control)']:
  r=select(phase,op)
  lines.append(f"| {op} | {r['window_cycles']:,} | {r['tu_busy_cycles']:,} | {r['window_compute_util_pct']:.4f}% | {r['phase_compute_contribution_pct']:.4f}% | {r['peak_tus']} | {r['padded_compute_lb_cycles']:,} | {r['payload_lb_cycles']:,} |")
 lines+=['','同一算子的不同层、不同任务取窗口并集，排除它们之间没有该算子任务执行的空档。不同算子的窗口可以重叠，因此窗口长度、峰值、单算子下界不能直接相加。阶段利用率贡献以统一阶段长度作分母，可以相加闭合。','',
'| 算子 | HBM 读取 bytes | HBM 写入 bytes | 描述符有效 MAC |','|---|---:|---:|---:|']
 for op in ops+['Other (SFU / data / control)','TOTAL']:
  r=select(phase,op);lines.append(f"| {op} | {r['hbm_read_bytes']:,} | {r['hbm_write_bytes']:,} | {r['useful_macs']:,} |")
 lines+=['']
lines+=['## 计算方法与下界含义','',
'1. **TU 计算工作量**：逐条读取原生 `resource=compute` 的 `[start_tick, done_tick)`，乘同时启动的 TU 数 `client`，再除以 1000。每个任务分别核对 `M × ceil(N/64) × ceil(K/64)` 次 TU 启动，与 program.bin 完全一致。',
'2. **算子窗口内利用率**：`TU busy / (1024 × 该算子 worker 服务窗口的并集长度)`。窗口从 worker_start_cycle 到 worker_end_cycle，包含该任务内的搬运、计算、写回等服务。它使用全机 1024 TU 作分母，包含该算子没有使用的 worker/TU。',
'3. **对阶段的贡献**：`TU busy / (1024 × 阶段完整延迟)`。这解释每个算子贡献了多少个百分点，不能把它误读为算子自身效率。',
'4. **峰值空间占用**：对所有 worker 原生 TU 计算区间做事件扫描，取同一时刻活跃 TU 最大值；不把不同时间的 worker 峰值相加。',
'5. **计算下界**：`ceil(TU busy / 1024)`，假设计算工作可完美铺满全机、忽略依赖和搬运。这是当前模型工作量的资源守恒下界。另保存 `ceil(有效 MAC / 65,536)` 作为不计 padding 的运算下界；Prefill 同为 1,974,184，Decode 为 11,985 cycles。不可把计算下界视作当前映射可实现的延迟。',
'6. **访存流量下界**：resolved_network.json 与 real_config.py 中 4 个 HBM 内存端点各为 100 GB/s，在 1 GHz 下为每端点每方向 100 bytes/cycle。乐观地允许读写全双工，`L_HBM端点 = ceil(max(HBM读bytes, HBM写bytes) / 400)`；同时计算 `L_worker端点 = max_worker ceil(max(该worker读bytes, 写bytes)/100)`。表中流量下界取二者最大值。统计针对有效 payload，不含包头、控制、flit 对齐、读请求、ACK、路由竞争、Ramulator 时序和排队，因此是乐观下界，不是完整访存耗时预测。',
'7. **综合下界**：`max(计算下界, 流量下界)`。计算与访存允许理想重叠，不能直接相加。流量取自当前正式运行，包含重复读取；如果未来改变复用、缓存或驻留策略，必须重新计算，不能称作所有算法都无法突破的绝对下界。',
'8. **阶段实测 / 下界**只是离乐观资源下界的距离，不是已经证明可以实现的加速比，也不能把差值全部归为调度开销。单算子以执行窗口并集对比，整阶段以端到端阶段延迟对比。','',
'## 额外的 TU 阵列服务工作量','',
'下表保留权重编程/广播、输入散发、输出汇聚的原生 trace 统计。服务周期为事件时长之和，可能跨 worker 和资源并行、也可能与计算重叠，**不是阶段耗时占比，不能堆叠成延迟分解图**。compute 行服务时长未乘 TU 数，与前文 TU 忙工作量不同。','',
'| 阶段 | 原生资源 | 事件数 | payload bytes | 累计服务 cycles（可重叠） |','|---|---|---:|---:|---:|']
for phase in colors:
 for k,v in d['array_resources'][phase+'/TOTAL'].items():
  lines.append(f"| {phase.capitalize()} | {k} | {v['events']:,} | {v['bytes']:,} | {v['service_cycles']:,.0f} |")
lines+=['','## 如何解释当前利用率','']
for phase in colors:
 r=select(phase,'TOTAL');ceiling=100*r['tu_busy_cycles']/(1024*r['combined_lb_cycles'])
 lines.append(f"- {phase.capitalize()}：当前流量与计算工作量固定时，即使只受上述乐观流量下界限制，阶段平均 TU 计算利用率也至多约 **{ceiling:.3f}%**；当前为 **{r['phase_compute_contribution_pct']:.4f}%**。这个条件上限会随数据流及流量变化，并非硬件的通用利用率上限。")
lines+=['- Prefill：Gate/Up、Down 的 TU 工作量占阶段 TU 工作量约 79.7%，是计算占用分析的重点；同时两者有大量权重/数据流量，应优先核查复用、流水重叠及驻留覆盖。',
'- Decode：LM Head 的窗口覆盖约 59.5% 的完整 Decode 阶段，贡献约 66.8% 的 TU 忙工作量；其窗口内利用率仍仅约 0.121%。应优先检查 LM Head 的权重搬运、预取与 N 并行推进。窗口覆盖不是独占耗时比例。',
'- 这些证据支持“当前流量具有明显的带宽约束”，尚不足以证明实际系统已经打满带宽，也不能把所有非计算周期都判定为 HBM 等待。精确停顿归因需要将 DMA、LTCM、TE、SFU 与依赖事件关联到关键路径。',
'', '## 产物与复现','',
'- [算子占用图 PNG](operator_utilization.png) / [PDF](operator_utilization.pdf) / [可编辑 SVG](operator_utilization.svg)：Prefill 与 Decode 分开展示，只画峰值空间占用和窗口内 TU 计算利用率。',
'- [算子下界图 PNG](operator_lower_bounds.png) / [PDF](operator_lower_bounds.pdf) / [可编辑 SVG](operator_lower_bounds.svg)：按阶段对比计算下界、流量下界与实测窗口。',
'- [统计表 CSV](operator_statistics.csv) / [完整 JSON](operator_statistics.json)，保留 bytes、有效 MAC、各类下界和资源服务量。',
'- [统计脚本](analyze.py)；[报告与绘图脚本](present.py)。统计脚本只读证据。',
'', '```bash',f'python3 {HERE}/analyze.py',f'PYTHONPATH=/tmp/jjgong-plot-tools python3 {HERE}/present.py','```','',
'复核通过：64,851 条执行记录均匹配描述符；每个 GEMM/GEMV 任务的 TU 启动数逐项一致；Prefill/Decode 的 TU 忙工作量、HBM 读写量分别与正式 JSON 闭合。','',
'原始证据目录：`'+str(src)+'`。使用 manifest.json、program.bin（仅描述符）、trace.csv、sst.log、performance.json、tu_utilization.json、resolved_network.json。内存端点设置还核对 experiment/real_config.py；payload 计数语义核对 src/sst/elements/golem/hybrid/networkMemory.h。','']
(HERE/'REPORT.md').write_text('\n'.join(lines))
print(HERE/'REPORT.md')
