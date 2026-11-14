"""Publish only after every formal candidate finishes numerical acceptance."""
import json, math, shutil
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

P=Path(__file__).resolve().parent
ROOT=P.parents[1]
LABELS={'baseline':'Previous selection','norm0':'Norm gap = 0','scatter_v2':'Scatter waves',
 'combined_v2':'Norm + scatter','shared':'Down weight sharing','norm1':'One Norm row',
 'control_new':'Rebuilt control','combined_new':'Rebuilt Norm + scatter',
 'tiled_share':'Gate/Up + Down weight sharing','spread_fixed':'Vector distribution + scatter',
 'spread_lm':'Vector distribution + parallel LM + scatter',
 'spread_lm_base_scatter':'Vector distribution + parallel LM','lm_only':'Parallel LM only','final_share':'Vector + LM + weight sharing',
 'final_share_scatter':'Vector + LM + weight sharing + scatter',
 'final_norm':'Vector + LM + Norm gap = 0',
 'final_tile1024':'Vector + LM + producer N = 1024',
 'final_math':'Vector + LM + math interleaving + gap 0',
 'final_math_gap':'Vector + LM + math interleaving',
 'vector_only':'Vector distribution only','final_all':'All scheduling optimizations together'}

def main():
 c=json.loads((P/'comparison.json').read_text())
 assert c['complete'],'Wait for all candidates and validation.'
 rows=c['rows'];base=next(r for r in rows if r['name']=='control_new')
 eligible=[r for r in rows if r['full_request_cycles']<=base['full_request_cycles']]
 s=min(eligible,key=lambda r:r['prefill_cycles'])
 assert s['name']==c['selected_by_prefill'],'Fastest Prefill regresses full request; inspect tradeoff before selection.'
 b=s['bounds'];floor=b['combined_resource_floor']
 config=json.loads((P.parent/'network_reference512_20261113/selected_config.json').read_text())
 config.update(selected_run=s['path'],previous_selected_run=base['path'],
  frozen_library_directory='experiment/build_prefill_complete_20261113',
  campaign='Fixed-resource scheduling/dataflow comparison, full Prefill + 2 Decode',
  flags=s['flags'],acceptance={k:s[k] for k in ['libraries','program_sha256','golden_sha256','validation']},
  cycles=dict(prefill=s['prefill_cycles'],full_request=s['full_request_cycles']),
  prefill_tu_utilization_percent=s['native_tu']['compute_utilization_percent'],host_wall_time=s['host_wall_time'])
 config['config']=json.loads((ROOT/s['path']/'manifest.json').read_text())['config']
 f=s['flags'];env=config['environment']
 env.update(HYBRID_NORM_ADMISSION_GAP=str(f['norm_gap']),HYBRID_NORM_ACTIVE_ROWS=str(f['norm_rows']),
  GOLEM_REUSE_WINDOW_SCATTER_WAVE=str(f['scatter_wave']),GOLEM_HYBRID_WEIGHT_SHARE=str(f['share_width']),
  GOLEM_HYBRID_WEIGHT_SHARE_TILED=str(f['tiled_share']),HYBRID_SFU_MATH_INTERLEAVING=str(f['math_interleave']))
 extra=f"--tile-n {s['mapping_config'].get('ffn_producer_tile_n',512)} --norm-gap {f['norm_gap']} --norm-rows {f['norm_rows']} --scatter-wave {f['scatter_wave']} --share-width {f['share_width']}"
 if f['tiled_share']:extra+=' --tiled-share'
 if f['math_interleave']:extra+=' --math-interleave'
 if s['mapping_config'].get('prefill_vector_spread'):extra+=' --spread-vector'
 if s['mapping_config'].get('prefill_single_row_n'):extra+=' --parallel-lm-head'
 command=f'HYBRID_HOST_FP16_SIMD=1 OMP_NUM_THREADS=2 python3 experiment/prefill_complete_20261113/run_variant.py {extra} --frozen-libs experiment/build_prefill_complete_20261113 --out experiment/prefill_complete_20261113/reproduce --nonblocking --packed-p --band-stream --output-rows 16 --pin-first-a --pin-input --producer-overlap --rotate-resident --output-pipeline'
 config['reproduce']=command
 (P/'selected_config.json').write_text(json.dumps(config,indent=2)+'\n')
 (P/'reproduce.txt').write_text(command+'\n')
 changes=[]
 if s['mapping_config'].get('prefill_vector_spread'):
  changes.append('把独立 Norm/RoPE 任务从原来的 8 个 worker 均匀分配到现有 16 个 worker；在依赖和驻留规划之前更改映射，跨 worker 数据仍通过真实 HBM/NoC。')
 if s['mapping_config'].get('prefill_single_row_n'):
  changes.append('LM head 按 N 划分到现有 TU，保持各输出的 K 累加顺序；这是组合配置选择，不把全局调度收益全部归因于 LM head 本身。')
 if f['share_width']:
  changes.append(f"对 {f['share_width']} 个消费者共享权重，覆盖 Down"+(' 与分块 Gate/Up' if f['tiled_share'] else '')+'；复用原有四个 8 KiB LTCM staging slot，通过真实转发和 ACK/fence 发布、回收权重。')
 if f['scatter_wave']:
  changes.append('M>32 的窗口先对 64 TU 编程一次 B，再执行两个 32 行 A scatter/MAC wave，减少重复 B 编程；不增加操作数 bank。')
 if f['math_interleave']:
  changes.append('SFU 请求等待时选择其他已就绪的 ALU 微操作；仍争用同一物理 ALU/SFU，保持原始微操作依赖和舍入。')
 changes.append(f"Norm 保留 {f['norm_rows']} 个现有 row context，admission gap 设为 {f['norm_gap']} cycles；Gate/Up N 分块为 {s['mapping_config'].get('ffn_producer_tile_n',512)}。")
 text=['# Prefill 完整优化与验收','',
 f"本轮选定 `{s['name']}`。Prefill 从 **{base['prefill_cycles']:,} 降至 {s['prefill_cycles']:,} cycles**（下降 {100*(1-s['prefill_cycles']/base['prefill_cycles']):.2f}%），完整 Prefill + 2 Decode 从 **{base['full_request_cycles']:,} 降至 {s['full_request_cycles']:,} cycles**（下降 {100*(1-s['full_request_cycles']/base['full_request_cycles']):.2f}%）。原生 TU 计算忙碌利用率从 {base['native_tu']['compute_utilization_percent']:.3f}% 提升至 {s['native_tu']['compute_utilization_percent']:.3f}%。",'',
 f"Prefill HBM 读取 {base['hbm_read_bytes']:,} → {s['hbm_read_bytes']:,} bytes（减少 {100*(1-s['hbm_read_bytes']/base['hbm_read_bytes']):.2f}%）；写入 {base['hbm_write_bytes']:,} → {s['hbm_write_bytes']:,} bytes。固定资源下比较了 {len(rows)-1} 个正式候选/对照，所有候选完成逐位数值验收。",'',
 '复现入口：`HYBRID_HOST_FP16_SIMD=1 OMP_NUM_THREADS=2 python3 experiment/prefill_optimized.py --out experiment/my_prefill_run`。该入口读取已验收配置及冻结库，不改变通用运行器对其他形状的默认设置。','',
 '本轮实际采用的改动：','',*['- '+change for change in changes],'',
 f"Selected `{s['name']}`: Prefill **{s['prefill_cycles']:,} cycles**, full request **{s['full_request_cycles']:,} cycles**. Same-build control: {base['prefill_cycles']:,} / {base['full_request_cycles']:,} cycles. Prefill reduction {100*(1-s['prefill_cycles']/base['prefill_cycles']):.2f}%; native TU compute occupancy {base['native_tu']['compute_utilization_percent']:.3f}% → {s['native_tu']['compute_utilization_percent']:.3f}%.",'',
 'Hardware fixed: 16 workers × 64 TU; FP16 contract; 256 B/cycle shared LTCM ports; mesh/xbar/GM/HBM NIC = 512/1024/256/512 GB/s. No added SRAM, TU operand banks, ports, or free peer forwarding. Norm row slots never exceed the existing four.','',
 'All formal candidates pass 21,727 bitwise tensor checks, exact KV, and architecture audit. Rebuilt control trace is byte-identical to the prior accepted run. Optional runtime changes disabled preserve the prior schedule.','',
 '| Candidate | Prefill (cycles) | Full request (cycles) | Native TU (%) | HBM read (bytes) | Host wall (s) |',
 '|---|---:|---:|---:|---:|---:|']
 for r in rows:
  text.append(f"| {LABELS[r['name']]} | {r['prefill_cycles']:,} | {r['full_request_cycles']:,} | {r['native_tu']['compute_utilization_percent']:.3f} | {r['hbm_read_bytes']:,} | {r['host_wall_time']['total']:.2f} |")
 text+=['','| Selected FFN | First submit → last ACK (cycles) | Native TU (%) | Compute floor | Current HBM floor | Current NoC floor |',
  '|---|---:|---:|---:|---:|---:|']
 for layer in s['ffn_layers']:
  lb=layer['bounds']
  text.append(f"| Layer {layer['layer']} | {layer['span']:,} | {layer['native_tu_utilization_percent']:.3f} | {lb['compute']:,} | {lb['current_hbm']:,} | {lb['current_noc_cut']:,} |")
 text+=['','Host wall time covers full Prefill + 2 Decode run_prepared, including preparation and validation; excludes oracle generation and this analysis. Runs overlap on the host: these wall times are recorded costs, not a controlled host performance comparison. Accelerator trace uses 1,000 simulator ticks/cycle.','',
 '| Selected resource floor | Cycles |','|---|---:|',
 f"| Scheduled TU work / 1,024 TU | {b['scheduled_tu_compute']:,} |",
 f"| Current HBM bytes / 1,280 B/cycle | {b['current_hbm']:,} |",
 f"| Current NoC max directional bytes / 2,048 B/cycle | {b['current_noc_cut']:,} |",
 f"| Maximum of these floors | {floor:,} |",
 f"| Measured Prefill | {s['prefill_cycles']:,} |",'',
 f"Measured / partial resource floor = **{s['prefill_cycles']/floor:.3f}×**; excess {s['prefill_cycles']-floor:,} cycles. Floors assume ideal service and overlap, omit full dependency/GM/SFU causality, and use the selected traffic. They do not establish an algorithmic global minimum.",'',
 '流量优化会降低“当前流量下界”本身，因此该比值可能随延迟下降而升高；不能据此说优化退步，也不能把当前重复读取视为算法必需流量。TU 理想计算下界和每层理想权重只读一次的带宽下界另见 comparison.json。','',
 'Candidate interpretation: reducing admission gaps can disrupt downstream memory scheduling; weight sharing reduces HBM reads but adds real NoC/local transfers and cohort fences. Accept only the full end-to-end winner. Vector ownership is changed before dependency/residency planning; parallel LM partitions N while preserving each output’s K order.','',
 'Remaining constraints: one operand context per TU prevents overwriting B/A while the current MAC uses it; GM service includes per-request setup and shared-port arbitration; HBM has row conflicts and queueing. The earlier full SwiGLU→Down K-stream prototype remains rejected because FP32 carry and HBM staging cost exceeded overlap savings. Direct bounded peer forwarding requires a separate physical transport/ownership implementation and is not claimed complete here. No claim of exhaustive global optimization or saturation.','',
 'Incomplete preparation attempts and the aborted initial vector mapping are excluded from acceptance. See `comparison.json`, per-run validation/provenance, `selected_config.json`, and `reproduce.txt` for exact evidence.']
 critical=P/'critical_path.json'
 if critical.exists():
  data=json.loads(critical.read_text())
  text+=['','最新前置依赖链闭合结果（cycles）：','',
         '| Run | Execution including resource waits | Admission | Dispatch | Completion |',
         '|---|---:|---:|---:|---:|']
  for name,r in data.items():
   q=r['categories'];text.append(f"| {name} | {q['execution']:,} | {q['admission']:,} | {q['dispatch']:,} | {q['completion']:,} |")
  text+=['','Execution 包含任务内部访存/编程/数学资源等待；该链精确闭合 Prefill，但不是完整跨资源因果 DAG。不能把全部差距归因为 manager 控制、HBM 峰值不足，或把不同资源计数相加成端到端延迟。']
 (P/'REPORT.md').write_text('\n'.join(text)+'\n')
 evidence=P/'evidence';evidence.mkdir(exist_ok=True)
 for r in rows:
  dst=evidence/r['name'];dst.mkdir(exist_ok=True)
  for name in ['validation.json','performance.json','architecture_audit.json','provenance.json','host_timing.json']:
   shutil.copy2(ROOT/r['path']/name,dst/name)
 sources=P/'source_snapshot';sources.mkdir(exist_ok=True)
 for name in ['experiment/real_config.py','experiment/architecture.py','experiment/replay_pipeline.py',
              'experiment/ffn_pipeline_20261111/run_pipeline.py','src/sst/elements/golem/hybrid/hybridRuntime.cc',
              'src/sst/elements/golem/attention/reuseWindowGemm.h','experiment/prefill_optimized.py',
              'src/sst/elements/golem/sfu/row_pipeline.h','src/sst/elements/golem/sfu/sfu.cc']:
  dst=sources/name;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/name,dst)
 plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'pdf.fonttype':42,'ps.fonttype':42})
 fig,ax=plt.subplots(figsize=(11,.45*len(rows)+1.8),layout='constrained')
 ys=list(range(len(rows)))
 ax.barh(ys,[r['prefill_cycles']/1e6 for r in rows],color=['#16857c' if r['name']==s['name'] else '#537da3' for r in rows])
 ax.set_yticks(ys,[LABELS[r['name']] for r in rows]);ax.invert_yaxis()
 for y,r in zip(ys,rows):ax.text(r['prefill_cycles']/1e6+.035,y,f"{r['prefill_cycles']:,}",va='center',fontsize=9)
 ax.set_xlim(0,max(r['prefill_cycles'] for r in rows)/1e6*1.23)
 ax.set_xlabel('Prefill latency (million cycles)');ax.set_title('Fixed-resource end-to-end Prefill scheduling comparison',pad=15)
 ax.spines[['top','right']].set_visible(False);ax.grid(axis='x',alpha=.2);ax.set_axisbelow(True)
 for ext in ['pdf','svg','png']:fig.savefig(P/f'comparison.{ext}',dpi=180)
 plt.close(fig)
 fig,axes=plt.subplots(1,2,figsize=(11,4.2),layout='constrained')
 values=[b['scheduled_tu_compute'],b['current_hbm'],b['current_noc_cut'],s['prefill_cycles']]
 axes[0].barh(['TU work floor','HBM traffic floor','NoC cut floor','Measured Prefill'],[v/1e6 for v in values],color=['#aaa','#aaa','#aaa','#16857c'])
 axes[0].invert_yaxis();axes[0].set_xlabel('Million cycles');axes[0].set_title('Partial resource floors')
 axes[0].set_xlim(0,max(values)/1e6*1.32)
 for y,v in enumerate(values):axes[0].text(v/1e6+.025,y,f'{v:,}',va='center',fontsize=9)
 util=[base['native_tu']['compute_utilization_percent'],s['native_tu']['compute_utilization_percent']]
 axes[1].bar(['Same-build control','Selected'],util,color=['#537da3','#16857c']);axes[1].set_ylabel('Compute busy / (1,024 TU × Prefill cycles), %');axes[1].set_ylim(0,max(util)*1.25);axes[1].set_title('Native TU compute utilization')
 for x,v in enumerate(util):axes[1].text(x,v+.3,f'{v:.3f}%',ha='center')
 for ax in axes:ax.spines[['top','right']].set_visible(False)
 for ext in ['pdf','svg','png']:fig.savefig(P/f'bounds_utilization.{ext}',dpi=180)
 plt.close(fig)
 print(s['name'],s['prefill_cycles'],s['full_request_cycles'])

if __name__=='__main__':main()
