"""Publish all completed same-build ablations; incomplete runs are excluded."""
import csv,json,subprocess,sys,os
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
OUT=ROOT.parent/'docs/group_meeting_20261109/decode_pipeline_20261110'
labels={'formal_baseline':'原规则','formal_candidate':'流水＋合并＋Prefill 重新分列','formal_decode_only':'仅 Decode：流水＋合并','formal_owner_preserved':'流水＋合并＋Prefill 保留 worker 归属','formal_stream_only':'仅 Decode：逐 TU 流水，不合并'}
records=[];base=None
for name,label in labels.items():
 path=HERE/name
 v=json.loads((path/'validation.json').read_text());assert v['passed'] and v['cache_exact'] and v.get('architecture_audit')=='PASS',name
 perf=json.loads((path/'performance.json').read_text())
 if base is None:base=perf
 u=json.loads((path/'tu_utilization.json').read_text())
 records.append(dict(variant=name,label=label,ttft_cycles=perf['ttft_cycles'],tpot_cycles=perf['tpot_cycles'],decode_cycles=perf['decode']['latency_cycles'],total_cycles=perf['total_latency_cycles'],reduction_percent=100*(base['total_latency_cycles']-perf['total_latency_cycles'])/base['total_latency_cycles'],worker0_prefill_util_pct=u['phases']['prefill']['per_worker_compute_utilization_percent']['0'],worker0_decode_util_pct=u['phases']['decode']['per_worker_compute_utilization_percent']['0'],passed=True))
with open(OUT/'all_variants.csv','w') as f:
 w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
(OUT/'all_variants.json').write_text(json.dumps(records,indent=2)+'\n')
best=min(records,key=lambda r:r['total_cycles'])
selected=dict(variant=best['variant'],label=best['label'],passed=True,unit='cycle',performance=best,options=dict(gemv_pipeline=best['variant']!='formal_baseline',gemv_coalesce=best['variant'] in ('formal_candidate','formal_decode_only','formal_owner_preserved'),prefill_single_row_n=best['variant'] in ('formal_candidate','formal_owner_preserved'),prefill_preserve_owner=best['variant']=='formal_owner_preserved'),scope='Only the fixed formal workload; alternative shapes may regress')
(OUT/'selected_config.json').write_text(json.dumps(selected,indent=2)+'\n')
(HERE/'selected_config.json').write_text(json.dumps(selected,indent=2)+'\n')
lines=['# Decode / Prefill 单行 LM Head 流水：最终对照','',
'固定同一构建、硬件和数值契约：S=1024，2 层，hidden=2048，FFN=8192，vocab=128256，16 worker × 64 TU，Prefill 后两步 Decode。所有延迟单位为 cycles，TPOT 为 cycles/token。','',
'## 最终结果','',
'| 策略 | TTFT | 平均 TPOT | 完整端到端 | 相对原规则延迟下降 |','|---|---:|---:|---:|---:|']
for r in records:lines.append(f"| {r['label']} | {r['ttft_cycles']:,} | {r['tpot_cycles']:,.1f} | {r['total_cycles']:,} | {r['reduction_percent']:.3f}% |")
lines+=['',('最佳通过验收的规则为 **'+best['label']+'**。' if best['variant']!='formal_baseline' else '**完整规模下原规则仍最快，新候选均不采用，默认保持原规则。**'),
('针对本次正式配置，推荐 **只启用 `--gemv-pipeline`，继续使用原 Prefill 路径，关闭 `--gemv-coalesce` 与 `--prefill-single-row-n`**。' if best['variant']=='formal_stream_only' else '采用配置详见 selected_config.json。'),
'负的“延迟下降”表示回退；不把原生重叠增加或微测试收益当作端到端加速。','',
'## 单 worker 0 利用率','',
'只统计 worker 0 的 64 TU，阶段平均值包含完整阶段的等待周期。','',
'| 策略 | Prefill 平均 TU 利用率 | Decode 平均 TU 利用率 |','|---|---:|---:|']
for r in records:lines.append(f"| {r['label']} | {r['worker0_prefill_util_pct']:.6f}% | {r['worker0_decode_util_pct']:.6f}% |")
lines+=['',
'## 改动与证据','',
'- 最终选定的 Decode 逐 TU 流水在 worker 0 上将矩阵编程/计算重叠从 0 增至 11,456 cycles；阶段平均 TU 利用率由 0.110705% 提升至 0.113717%。原生同时计算峰值由 64 降为 1，体现计算由集中批次改为分散推进，不应将其宣传为空间峰值提升。',
'- 实现逐 TU 就绪启动，保持每个输出的 K 累加顺序；TU 只有原来一个 operand context，计算中不覆盖权重。',
'- 复用原 4 × 8 KiB 权重 staging 槽位，交错提交矩阵编程、输入分发和计算，减少整组就绪屏障。',
'- 测试相邻 N 块合并 DMA，以及 Prefill M=1 的 LM Head 复用相同 N 并行路径。Prefill 的 worker 归属变化另做独立对照。',
'- 宽 GEMV 微测试从 155,589 降至 133,217 cycles，worker 0 编程/计算重叠从 0 增至 6,208 cycles；真实目标 LM Head 独立测试从 2,904,310 降至 2,808,411 cycles。',
'- 上述局部收益未必转化为完整请求收益；HBM/NoC/LTCM 竞争、命令开销和依赖就绪共同影响端到端表现。当前尚未将每类停顿精确分解到关键路径。',
'- 组合候选的 Decode 编程/计算重叠达到 208,145 cycles（worker 0），但其端到端回退，证明“重叠更多”不足以证明吞吐更高。',
'- 各正式对照均通过 66,783 个张量、968,281,347 个数值逐位校验，KV 完整性和架构审计通过；生成 token 均为 [5124, 24428, 60750]。输入与独立 oracle 图像哈希相同，源码和库哈希一致。',
'- 20 项 Python 测试、真实窄矩阵 / K 尾块 / N 尾块 / 多波次 GEMV 及两层小模型对照通过。',
'- 原默认行为保留；正式配置推荐通过 `--decode-mapping parallel_n_prefetch --gemv-pipeline` 显式启用选定的 Decode 流水，继续关闭 Prefill 单行切换与搬运合并。其他形状仍需单独验收。',
'- 实验参数为 `--gemv-pipeline --gemv-coalesce --prefill-single-row-n`，可分别消融。`replay_pipeline.py --prefill-preserve-owner` 额外固定原 Prefill worker 列区间归属。','',
'## 图表与详细报告','',
'- [全部策略延迟图](all_variants_latency.png) / [可编辑 SVG](all_variants_latency.svg)。',
'- [选定正式规则的原生流水图](selected_pipeline_overlap.png) / [可编辑 SVG](selected_pipeline_overlap.svg)。',
'- [合并搬运微测试流水图](pipeline_overlap.png) / [可编辑 SVG](pipeline_overlap.svg)：这是未采用候选的局部重叠示例。',
'- [第一组完整对照及逐算子利用率](combined_details/REPORT.md)。',
'- [仅 Decode 流水＋合并明细](decode_only_details/REPORT.md)。',
'- [Prefill 保留 worker 归属明细](owner_preserved_details/REPORT.md)。',
'- [仅逐 TU 流水、不合并明细](stream_only_details/REPORT.md)。',
'- [全部结果 CSV](all_variants.csv) / [JSON](all_variants.json) / [选定配置](selected_config.json)。','',
'源码、测试、重放与统计脚本位于 `/data/jjgong/LLM/prefill-decode-hybrid/experiment/decode_pipeline_20261110`；正式运行证据在各 `formal_*` 目录。标有 INCOMPLETE 的早期运行不计入结果。','']
(OUT/'REPORT.md').write_text('\n'.join(lines))
(HERE/'REPORT.md').write_text('# 最终验收结果\n\n[完整报告]('+str(OUT/'REPORT.md')+')；[选定配置](selected_config.json)。\n')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'serif','font.serif':['DejaVu Serif'],'font.size':10,'pdf.fonttype':42,'svg.fonttype':'none','savefig.facecolor':'white'})
fig,axs=plt.subplots(1,3,figsize=(12,4.6))
names=['Original','Combined','Decode only','Preserve owner','Stream only']
for ax,field,title in zip(axs,['ttft_cycles','tpot_cycles','total_cycles'],['Prefill / TTFT','Decode / TPOT','End-to-end']):
 vals=[r[field] for r in records];colors=['#A3AFBB']+['#527B9F']*4
 colors[records.index(best)]='#5C9587'
 ax.barh(range(5),vals,color=colors,height=.6,edgecolor='#303B44',linewidth=.6,zorder=3)
 ax.set_yticks(range(5),names);ax.invert_yaxis();ax.set_xlim(0,max(vals)*1.27);ax.ticklabel_format(axis='x',style='sci',scilimits=(0,0));ax.set_xlabel('Cycles/token' if field=='tpot_cycles' else 'Cycles');ax.set_title(title);ax.spines[['top','right']].set_visible(False);ax.grid(axis='x',color='#D6DBDF',linestyle='--',linewidth=.5,zorder=0)
 for i,v in enumerate(vals):ax.text(v+max(vals)*.02,i,f'{v:,.1f}' if v%1 else f'{v:,.0f}',va='center',fontsize=7.5)
fig.tight_layout(w_pad=2)
for ext in ('png','pdf','svg'):fig.savefig(OUT/f'all_variants_latency.{ext}',dpi=400,bbox_inches='tight')
plt.close(fig)
print(OUT/'REPORT.md')
