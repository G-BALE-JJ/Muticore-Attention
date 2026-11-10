# Decode / Prefill 单行 LM Head 流水：最终对照

固定同一构建、硬件和数值契约：S=1024，2 层，hidden=2048，FFN=8192，vocab=128256，16 worker × 64 TU，Prefill 后两步 Decode。所有延迟单位为 cycles，TPOT 为 cycles/token。

## 最终结果

| 策略 | TTFT | 平均 TPOT | 完整端到端 | 相对原规则延迟下降 |
|---|---:|---:|---:|---:|
| 原规则 | 44,550,922 | 5,557,123.5 | 55,665,169 | 0.000% |
| 流水＋合并＋Prefill 重新分列 | 44,888,699 | 6,494,599.5 | 57,877,898 | -3.975% |
| 仅 Decode：流水＋合并 | 44,550,922 | 6,639,016.0 | 57,828,954 | -3.887% |
| 流水＋合并＋Prefill 保留 worker 归属 | 44,809,268 | 6,485,465.5 | 57,780,199 | -3.800% |
| 仅 Decode：逐 TU 流水，不合并 | 44,550,922 | 5,409,936.0 | 55,370,794 | 0.529% |

最佳通过验收的规则为 **仅 Decode：逐 TU 流水，不合并**。
针对本次正式配置，推荐 **只启用 `--gemv-pipeline`，继续使用原 Prefill 路径，关闭 `--gemv-coalesce` 与 `--prefill-single-row-n`**。
负的“延迟下降”表示回退；不把原生重叠增加或微测试收益当作端到端加速。

## 单 worker 0 利用率

只统计 worker 0 的 64 TU，阶段平均值包含完整阶段的等待周期。

| 策略 | Prefill 平均 TU 利用率 | Decode 平均 TU 利用率 |
|---|---:|---:|
| 原规则 | 4.431352% | 0.110705% |
| 流水＋合并＋Prefill 重新分列 | 4.398149% | 0.094725% |
| 仅 Decode：流水＋合并 | 4.431352% | 0.092664% |
| 流水＋合并＋Prefill 保留 worker 归属 | 4.405803% | 0.094858% |
| 仅 Decode：逐 TU 流水，不合并 | 4.431352% | 0.113717% |

## 改动与证据

- 最终选定的 Decode 逐 TU 流水在 worker 0 上将矩阵编程/计算重叠从 0 增至 11,456 cycles；阶段平均 TU 利用率由 0.110705% 提升至 0.113717%。原生同时计算峰值由 64 降为 1，体现计算由集中批次改为分散推进，不应将其宣传为空间峰值提升。
- 实现逐 TU 就绪启动，保持每个输出的 K 累加顺序；TU 只有原来一个 operand context，计算中不覆盖权重。
- 复用原 4 × 8 KiB 权重 staging 槽位，交错提交矩阵编程、输入分发和计算，减少整组就绪屏障。
- 测试相邻 N 块合并 DMA，以及 Prefill M=1 的 LM Head 复用相同 N 并行路径。Prefill 的 worker 归属变化另做独立对照。
- 宽 GEMV 微测试从 155,589 降至 133,217 cycles，worker 0 编程/计算重叠从 0 增至 6,208 cycles；真实目标 LM Head 独立测试从 2,904,310 降至 2,808,411 cycles。
- 上述局部收益未必转化为完整请求收益；HBM/NoC/LTCM 竞争、命令开销和依赖就绪共同影响端到端表现。当前尚未将每类停顿精确分解到关键路径。
- 组合候选的 Decode 编程/计算重叠达到 208,145 cycles（worker 0），但其端到端回退，证明“重叠更多”不足以证明吞吐更高。
- 各正式对照均通过 66,783 个张量、968,281,347 个数值逐位校验，KV 完整性和架构审计通过；生成 token 均为 [5124, 24428, 60750]。输入与独立 oracle 图像哈希相同，源码和库哈希一致。
- 20 项 Python 测试、真实窄矩阵 / K 尾块 / N 尾块 / 多波次 GEMV 及两层小模型对照通过。
- 原默认行为保留；正式配置推荐通过 `--decode-mapping parallel_n_prefetch --gemv-pipeline` 显式启用选定的 Decode 流水，继续关闭 Prefill 单行切换与搬运合并。其他形状仍需单独验收。
- 实验参数为 `--gemv-pipeline --gemv-coalesce --prefill-single-row-n`，可分别消融。`replay_pipeline.py --prefill-preserve-owner` 额外固定原 Prefill worker 列区间归属。

## 图表与详细报告

- [全部策略延迟图](all_variants_latency.png) / [可编辑 SVG](all_variants_latency.svg)。
- [选定正式规则的原生流水图](selected_pipeline_overlap.png) / [可编辑 SVG](selected_pipeline_overlap.svg)。
- [合并搬运微测试流水图](pipeline_overlap.png) / [可编辑 SVG](pipeline_overlap.svg)：这是未采用候选的局部重叠示例。
- [第一组完整对照及逐算子利用率](combined_details/REPORT.md)。
- [仅 Decode 流水＋合并明细](decode_only_details/REPORT.md)。
- [Prefill 保留 worker 归属明细](owner_preserved_details/REPORT.md)。
- [仅逐 TU 流水、不合并明细](stream_only_details/REPORT.md)。
- [全部结果 CSV](all_variants.csv) / [JSON](all_variants.json) / [选定配置](selected_config.json)。

源码、测试、重放与统计脚本位于 `/data/jjgong/LLM/prefill-decode-hybrid/experiment/decode_pipeline_20261110`；正式运行证据在各 `formal_*` 目录。标有 INCOMPLETE 的早期运行不计入结果。
