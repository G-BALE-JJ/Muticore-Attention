# Decode N 分块多 TU 调度验收

## 验收设置

在独立实验区的真实 SST NoC/HBM 路径中，对比当前 Decode N tile 分派（`serial_n`）与同一 worker 内多个 TU 并行处理独立 N tile（`parallel_n`）。两组使用相同源码构建、FP16 配置、合成权重、HBM/NoC 带宽和单请求输入；只有 Decode N 映射不同。输出的 269 个检查张量逐位一致。

测试模型为 1 manager、4 workers、8 query heads、2 KV heads、head_dim=256，hidden=2048，FFN=2048，vocab=2048，prompt=17 tokens，decode=2 tokens，1 layer。关键矩阵的逻辑形状如下：

| Decode 算子 | A | B | 输出 |
|---|---:|---:|---:|
| Q、Wo、Gate、Up、Down | 1×2048 | 2048×2048 | 1×2048 |
| K、V | 1×2048 | 2048×512 | 1×512 |
| LM head | 1×2048 | 2048×2048 | 1×2048 |
| 单 head QK（KV 长度 17/18） | 1×256 | 256×17/18 | 1×17/18 |
| 单 head PV（KV 长度 17/18） | 1×17/18 | 17/18×256 | 1×256 |

FFN、hidden 和 vocab 的输出 N=2048，各自是 32 个 64 列 tile。当前 N 分派将每 8 个 tile（512 列）合并给一个 worker，因此每个这样的 GEMV 同时使用该 worker 内 8 个 TU。K 维仍按 64 元素切块，复用同一 TU 的累加上下文。

## 真实端到端结果

所有延迟单位为 cycle。TTFT 是 Prefill 延迟；TPOT 是两步 Decode 的平均值。

| Decode 映射 | TTFT | TPOT | Decode 合计 | 总延迟 | 每步 GEMV task 数 | 每组最大 TU |
|---|---:|---:|---:|---:|---:|---:|
| `serial_n` | 4,210,942 | 1,100,231 | 2,200,462 | 6,411,404 | 224 | 1 |
| `parallel_n` | 4,210,942 | 1,106,668.5 | 2,213,337 | 6,424,279 | 48 | 8 |

`parallel_n` 的 TPOT 比基线高 6,437.5 cycles（0.59%），总延迟高 12,875 cycles（0.20%）。它将两步 GEMV task 数从 448 降至 96，但没有降低实际 GEMV MAC 区间周期总和：两者均为 860,160 TU-cycles，逻辑 MAC 均为 54,677,504。Decode 的 TU 时间利用率分别为 0.1527% 和 0.1518%。在整个 Decode 阶段，至少有一个 TU 处于 MAC 计算的 worker 时间占比从 9.77% 降到 1.57%，符合更少 worker 承担更宽 TU 组的映射预期。

所以，这次验证确认了“一个 worker 内将独立 N tile 分派给多个 TU”的功能和数值正确性，也确认 task/control 数明显下降；在当前仿真模型、维度和内存系统下，它没有带来吞吐提升。计算工作总量和 array MAC 周期没有减少，权重读取/编程与等待仍主导 Decode 延迟。现阶段应保留它作为可选 Decode mapping，不应据此声称性能优于 serial N 分派。

## 更宽规模尝试

另尝试 dim=256、FFN/vocab=4096、prompt=65 的真实仿真。它在 Prefill 普通 GEMM（M=17、N=4096、K=2048）处触发 runtime 的一百万周期无完成保护，未进入 Decode，因此不作为验收数据，也不能据此判断多 TU Decode 调度。2048 维配对实验已完成真实 NoC/HBM、Ramulator2 和逐位输出验收。

## 结果文件

- `results/wide2048_trace_serial_n/`：串行基线和 array MAC 区间追踪。
- `results/wide2048_trace_parallel_n/`：多 TU 映射和 array MAC 区间追踪。
- `results/wide2048_serial_n/`、`results/wide2048_parallel_n/`：同配置独立重跑，端到端延迟与追踪组一致。
- `results/wide4096_serial_n/`：未通过 watchdog 的规模尝试，仅用于记录限制。

## 预取优化尝试与模型结构核对（2026-11-03）

为降低 Decode 等待，尝试在当前 K tile 的 TU 计算期间，将下一个 K tile 的输入和权重读入现有 GM staging 区，再沿用现有矩阵编程、累加和输出路径。该策略不新增存储或带宽。以下三项使用同一源码构建、相同真实 Merlin/Directory/Ramulator2 HBM 配置、相同输入和合成权重；每项 269 个检查张量均逐位相同：

| 映射 | TTFT | TPOT | Decode 合计 | 总延迟 | 每步 GEMV task |
|---|---:|---:|---:|---:|---:|
| `serial_n` | 4,210,942 | 1,100,231 | 2,200,462 | 6,411,404 | 224 |
| `parallel_n`（预取关闭） | 4,210,942 | 1,106,668.5 | 2,213,337 | 6,424,279 | 48 |
| `parallel_n_prefetch` | 4,210,942 | 1,142,159 | 2,284,318 | 6,495,260 | 48 |

预取版比同构建 `parallel_n` 慢 35,490.5 cycles（TPOT +3.21%），而 HBM 总读取量与并行无预取版相同（Decode 共 109,815,540 bytes）。因此该优化未隐藏足够的传输时间，增加了访存并行带来的竞争；精确瓶颈是在 HBM、NoC 还是 GM 本地队列，当前证据还不能进一步区分。`parallel_n_prefetch` 保留为显式实验选项，默认 `parallel_n` 关闭预取；不应把预取版作为性能优化结果。

### 是否采用主项目的 LLaMA 结构

算子图采用 LLaMA Decoder 的主要组织方式：Embedding、RMSNorm、Q/K/V、RoPE、GQA、同址 KV Cache、Attention 输出投影与残差、SwiGLU（SiLU×Up）、Down 投影、Final RMSNorm 和 LM head。但这不是 LLaMA-3.2-1B 的真实模型实例或 checkpoint：当前验收配置为 1 层、8 个 Q heads、2 个 KV heads、head_dim=256、hidden=2048、FFN=2048、vocab=2048；embedding 和 LM head 使用独立的确定性合成权重。

主项目的 LLaMA-3.2-1B 技术笔记记录官方结构为 16 层、32 个 Q heads、8 个 KV heads、head_dim=64、hidden=2048、FFN=8192、vocab=128256，且 word embedding 与 LM head tied。当前配置仅 hidden size 相同，层数、头数、head_dim、FFN、词表、权重与 tying 均不匹配；也未运行 tokenizer 或真实预训练权重。更准确的描述是“采用 LLaMA 风格 Decoder 算子图的小规模合成 workload”，而非“参考了主项目的完整 LLaMA 模型结构并完成验证”。

复现结果位于 `results/wide2048_prefetch_serial_n_samebuild/`、`results/wide2048_parallel_n_no_prefetch_samebuild/`、`results/wide2048_parallel_n_prefetch_samebuild/`；全部记录 269 项张量逐位通过。
