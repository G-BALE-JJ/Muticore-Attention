# Decode 预取与计算流水：同构建端到端验收

配置：单请求 S=1024、2 层、hidden=2048、FFN=8192、vocab=128256，Prefill 后 2 步 Decode；16 worker × 64 TU。保持基线的输入、合成权重、FP16 数值契约、NoC/HBM/LTCM/TE/TU/SFU 资源。所有延迟单位为 cycles。

## 修改内容

- **逐 TU 推进**：权重装载、输入分发完成的 TU 尽早计算，取消每个 K 块“整组权重全齐再统一启动”的屏障。每个 TU 的 K 累加顺序不变。
- **编程与计算交错**：同时仅保留一个未完成的权重编程请求，避免把输入分发堵在一串矩阵编程之后；其他 TU 的权重编程可与已启动 TU 的计算重叠。
- **有限前瞻**：复用原 4 × 8 KiB GM 权重 staging 槽位。TU 上只有原单 operand context，不覆盖正在计算的 TU 权重；上一轮最后的计算可与下一轮取数重叠。
- **宽投影合并搬运**：单 worker N≥2048 且 K 为 64 的整数倍时，一次合并最多 4 个相邻 N 块，降低小 DMA 请求开销。窄矩阵和 K 尾块保留逐块搬运；该策略是经测试的保守选择，不宣称所有形状全局最优。
- **Prefill 单行宽投影复用**：M=1、N≥workers×2048、K 对齐时使用同一 N 并行路径，覆盖正式规模的 LM Head；其他多行 Prefill 保持原 reuse-window 路径。
- 本对照实际启用：`--gemv-pipeline --gemv-coalesce --prefill-single-row-n --prefill-preserve-owner`。其他实验开关关闭；默认值保留关闭，避免将局部收益推广到尚未验收的形状。

## 正式端到端结果

**结论：候选端到端延迟回退，不采用；保留原规则作为默认。**
 
| 指标 | 原规则 | 新规则 | 延迟下降 |
|---|---:|---:|---:|
| Prefill / TTFT | 44,550,922.0 | 44,809,268.0 | -0.580% |
| 平均 TPOT（cycles/token） | 5,557,123.5 | 6,485,465.5 | -16.705% |
| 完整端到端 | 55,665,169.0 | 57,780,199.0 | -3.800% |

Decode 每步：

| 步骤 | 原规则 cycles | 新规则 cycles |
|---|---:|---:|
| 1 | 5,555,623 | 6,463,703 |
| 2 | 5,558,624 | 6,507,228 |

## Worker 0 利用率（仅 64 TU）

阶段平均值以完整阶段 cycles 为分母；算子窗口值以本 worker 上该算子服务窗口并集为分母。两者均以 64 TU 归一化。

| 阶段 | 原阶段平均利用率 | 新阶段平均利用率 | 原峰值 TU | 新峰值 TU |
|---|---:|---:|---:|---:|
| Prefill | 4.431352% | 4.405803% | 64/64 | 64/64 |
| Decode | 0.110705% | 0.094858% | 64/64 | 2/64 |

| 算子 | 原 Prefill 窗口内利用率 | 新 Prefill | 原 Decode 窗口内利用率 | 新 Decode |
|---|---:|---:|---:|---:|
| QKV | 8.1444% | 8.1444% | 0.1110% | 0.1131% |
| WO | 7.8920% | 7.8920% | 0.1042% | 0.1083% |
| Gate/Up | 6.9751% | 6.9751% | 0.1231% | 0.1239% |
| Down | 3.7049% | 3.7366% | 0.0619% | 0.0617% |
| LM Head | 0.1515% | 0.1268% | 0.1241% | 0.0965% |
| Attention QK | 3.5002% | 3.5002% | 0.1434% | 0.1429% |
| Attention PV | 4.6595% | 4.6595% | 0.1452% | 0.1443% |

峰值 TU 数下降不等于吞吐下降：旧策略集中启动，新策略分散启动。TU 计算工作量保持不变，应结合平均利用率和端到端周期判断效果。此图不绘制时间利用率。

## 全机利用率（1024 TU，另列以免混淆）

| 阶段 | 原平均 TU 利用率 | 新平均 TU 利用率 | TU 忙工作量相同 |
|---|---:|---:|---:|
| Prefill | 4.431298% | 4.405749% | 2,021,564,416 TU·cycles |
| Decode | 0.107970% | 0.092515% | 12,288,000 TU·cycles |

## 原生 trace 的重叠证据

以下为 worker 0 上矩阵编程区间与实际 TU 计算区间的交集长度，单位 cycles；区间先取并集，不把多个 TU 重复计时。它不是独占延迟分解。

| 阶段 | 原编程–计算重叠 | 新编程–计算重叠 |
|---|---:|---:|
| Prefill | 1,258,583 | 1,356,030 |
| Decode | 0 | 209,359 |

## 验收与适用范围

- 两组逐张量逐位验收、KV 完整性及架构审计通过；输入 HBM image 与独立 golden image SHA-256 相同。
- 共同源码/库的 93 个 SHA-256 完全一致，只有程序描述符及对应依赖/驻留计划按调度变化；无新增 operand bank、存储容量、DMA 槽位或内存端口。
- 两组生成 token 均为 [5124, 24428, 60750]；候选通过 66,783/66,783 张量、968,281,347 值逐位校验。
- 20 项 Python 测试、真实 NoC/HBM GEMV 的窄矩阵 / K 尾块 / N 尾块 / 多波次任务及两层小模型对照通过。
- 无条件合并搬运曾使小模型回退，未采用；最终规则对窄投影保留逐块策略。实验历史和不完整运行保留作审计，不作为最终性能证据。
- 另一个 K=64、vocab=32769 的小模型仍从 107,942 回退到 114,690 cycles；该规则不是所有形状的通用默认优化，因此保持显式启用，正式采用结论仅针对本报告配置。
- 与正式 LM Head 同形状的独立真实 GEMV（K=2048、N=128256、16 worker）由 2,904,310 降为 2,808,411 cycles；这只是局部对照，不替代完整请求。
- 仍受单行 GEMV 的低权重复用、内存服务、有限 N 并行度等限制，不应据此承诺接近 100% 平均 TU 利用率。完整关键路径停顿占比尚未归因。

## 文件与复现

- [原生事件流水图](pipeline_overlap.png) / [可编辑 SVG](pipeline_overlap.svg)：来自最终微测试前四个 N 块，展示真实编程/计算重叠。
- [端到端延迟图](latency.png) / [PDF](latency.pdf) / [可编辑 SVG](latency.svg)。
- [Worker 0 算子利用率对比图](worker_0_utilization.png) / [PDF](worker_0_utilization.pdf) / [可编辑 SVG](worker_0_utilization.svg)。
- [原规则 worker 0 明细](baseline/worker_0/REPORT.md) / [新规则 worker 0 明细](candidate/worker_0/REPORT.md)。
- [完整对照 JSON](comparison.json) / [延迟 CSV](latency.csv)；各规则目录含全部算子流量、计算工作量及下界 CSV/JSON。

```bash
cd /data/jjgong/LLM/prefill-decode-hybrid
HYBRID_HOST_FP16_SIMD=1 HYBRID_REFERENCE_BACKEND=simd OMP_NUM_THREADS=8 \
GOLEM_CRITICAL_PATH_TRACE=1 GOLEM_RESOURCE_TRACE_DOMAINS=array \
python3 experiment/replay_pipeline.py --out experiment/decode_pipeline_20261110/formal_baseline
HYBRID_HOST_FP16_SIMD=1 HYBRID_REFERENCE_BACKEND=simd OMP_NUM_THREADS=8 \
GOLEM_CRITICAL_PATH_TRACE=1 GOLEM_RESOURCE_TRACE_DOMAINS=array \
python3 experiment/replay_pipeline.py --gemv-pipeline --gemv-coalesce --prefill-single-row-n --prefill-preserve-owner \
  --out experiment/decode_pipeline_20261110/formal_owner_preserved
PYTHONPATH=/tmp/jjgong-plot-tools python3 experiment/decode_pipeline_20261110/finalize.py
```

重放直接复用已通过验收的原始输入和独立 oracle，不把 oracle 或片上观察数据作为运行输入；重新生成受调度影响的描述符、依赖和驻留计划。其描述符与正常 Program 生成器的一致性已有测试。正式运行使用真实 Merlin/Directory/Ramulator2 路径。
