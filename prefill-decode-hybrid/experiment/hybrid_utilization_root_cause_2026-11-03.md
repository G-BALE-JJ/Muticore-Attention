# Prefill / Decode 利用率低的系统分析

## Prefill 2D 排布优化更新（2026-11-03）

针对下文中短 M 行 GEMM 每个 worker 只启用 2–5 个 TU 的问题，新增 `adaptive_2d` Prefill 映射并设为默认：当 M≤64 时，各 worker 处理相同的完整 M 行区间、并拥有互不重叠的 N tile；当 M>64 时，仍按最多 64 行的 M tile 分配 worker。Attention 排布保持原状，GEMM 继续使用原有 `ReuseWindowGemm`，没有增加计算资源。`--prefill-mapping row_m` 可复现旧 M-only 排布。

用 1 manager / 4 workers、64 TU/worker、prompt=17、hidden=2048、FFN=2048、vocab=2048、1 层、真实 Merlin/Directory/MemController/Ramulator2 HBM 对照：

| Prefill 映射 | 最大投影 compute group | 阶段 TU 时间利用率 | 活跃 TU MAC 密度 | TTFT / Prefill 周期 | Prefill HBM 读 | array launches |
|---|---:|---:|---:|---:|---:|---:|
| `row_m` | 5 / 64 TU | 0.5815% | 99.18% | 4,206,720 | 197,645,906 B | 23,616 |
| `adaptive_2d` | 17 / 64 TU | 1.9474% | 99.18% | 1,256,229 | 59,512,402 B | 6,720 |

两种映射提交完全相同的 397,545,472 个 Prefill 逻辑 MAC，数值验收均为 185/185 tensors 逐位一致、KV cache 完全一致。`adaptive_2d` 将投影每个 compute group 的 TU 数从 2–5 提高到 17（受 4 worker × 512-N 分块约束），Prefill 阶段 TU 利用率提高约 3.35 倍，TTFT 降低约 70.1%，HBM 读取降低约 69.9%。主因是同一份 N 范围被 worker 切开并行处理，避免了 M-only 分片在各 worker 重复读取完整权重；`ReuseWindowGemm` 的 K/N 窗口机制仍然使用。

该测试说明排布修复有效，但整阶段 TU 时间利用率仍只有 1.95%。四个 worker 的 N 分块每块为 512 列，因此每个 projection task 至多 17 TU；Attention 的 compute groups 仍是 17 TU。此外，阶段总周期还包含 HBM/NoC 传输、SFU、调度和 wave 屏障。接下来若要提高这一大矩阵场景的利用率，应优先测量更大 prompt（让每个 worker 承担满 64 行 M tile），以及在不破坏窗口复用的前提下探索 worker 内 N tile 并发；不能把本次 3.35 倍提升外推为阵列饱和。

Trace 输出：`experiment/results/prefill_util_trace_row_m_20261103` 与 `experiment/results/prefill_util_trace_adaptive_2d_20261103`；复跑命令在 `experiment/README.md` 中。

## 结论

当前低利用率有两类不同原因，不能只归因于 TU 数量：

- **Prefill：M 行切分令每个 worker 只启用少量 TU，N 方向仍在既有 TU 上分窗口处理；同时跨 worker 重复读取相同投影权重，并在每个全局 wave 之间排空。**本次 17-token、4-worker 用例的主投影每个 worker 通常只有 5 个 TU 活动。活跃 TU 的 MAC 密度接近满载，但 64 个 TU 中大多数没有分配到工作。
- **Decode：M=1 时串行映射每个 GEMV 仅启动 1 个 TU；N 并行把一个 worker 的任务拓宽到最多 8 个 TU，但没有增加总 MAC 数。预取又未能隐藏传输等待，反而让本次端到端时间变长。**
- **软件串行化没有消除。**当前会并行派发同一 wave 中不同 worker 的任务，但 runtime 必须等所有 worker 完成、内存排空后，才能派发下一 wave。模型图中的算子也依赖前一算子的输出并按顺序生成，没有跨算子/跨层流水。

因此提高并行度有帮助空间，尤其是 Prefill 的 N 方向；但有效问题是工作映射、权重搬运和 wave 屏障，不是单纯增加 worker/TU 数。当前数据也不足以把全部剩余时间精确归因到 HBM、NoC、GM、TE 或 SFU。

## 测量口径

使用真实 Merlin / Directory / MemController / Ramulator2 HBM 配置，4 workers、1 manager、hidden=2048、heads=8、kv_heads=2、head_dim=256、FFN=2048、vocab=2048、prompt=17、1 层、2 Decode steps。对 `wide2048_trace_serial_n` 与 `wide2048_trace_parallel_n` 按 worker task 时间窗重新关联实际 `array/compute` 区间；端到端数字来自相同配置的真实网络/HBM验收。TU 利用率定义为实际 MAC 区间的 TU-cycles 除以 `worker数 × 64 TU × 阶段周期`。活跃 TU MAC 密度以逻辑 M×N×K 除以实际 TU-cycles×64 估算。

该定义统计整个 Prefill/Decode 阶段，包含 embedding、SFU、Attention、传输、任务切换和屏障时间，适合回答“整体阵列为什么没忙起来”，不表示阵列启动时的瞬时效率。

## 阶段数据

| 模式 | 阶段 | 阶段周期 | TU 利用率 | 活跃 TU MAC 密度 | worker 有计算的时间占比 | GEMM/GEMV tasks | HBM 读字节 |
|---|---|---:|---:|---:|---:|---:|---:|
| `serial_n` | Prefill | 4,210,942 | 0.5810% | 99.18% | 8.97% | 45 | 197,645,906 |
| `serial_n` | Decode | 2,200,462 | 0.1527% | 99.32% | 9.77% | 448 | 111,257,332 |
| `parallel_n` | Prefill | 4,210,942 | 0.5810% | 99.18% | 8.97% | 45 | 197,645,906 |
| `parallel_n` | Decode | 2,213,337 | 0.1518% | 99.32% | 1.57% | 96 | 109,815,540 |

Prefill 有 397,545,472 个逻辑 MAC，实际 MAC 区间累计 6,262,784 TU-cycles。Decode 有 54,677,504 个逻辑 MAC，两种 N 映射的 MAC 总量都是 860,160 TU-cycles。`parallel_n` 将 Decode 每步 GEMV task 从 224 降至 48，主投影最多同时启用每 worker 8 个 TU；它减少控制任务和阵列计算的墙钟区间，却没有减少总 TU-cycles，TPOT 也从 1,100,231 增至 1,106,668.5 cycles。

在并行 Decode 追踪里，主投影的阵列区间 TU 组宽为 8；短 Attention 算子仍为每组 1 TU。并行化主要改变投影映射，未改变 Attention 任务形状。

## 大矩阵任务运行期 TU 利用率

以下口径只看真实 `array/compute` 区间，排除阶段空闲、HBM/NoC 等待、SFU、调度和 wave 间隔：任务运行期 TU 利用率 = Σ(区间周期 × 该区间参与 TU 数) / (Σ区间周期 × 64)。它回答“阵列正在做这个大矩阵任务时，单 worker 的 64 个 TU 有多少在做 MAC”，不同于整阶段利用率。每个活跃 TU 内部的 MAC 密度仍约为 99%，即已启用的 TU 基本处于有效计算状态。

| 路径/任务 | worker 实际任务矩阵 M×N×K | 每个 compute interval 的 TU 数 | 任务运行期 TU 利用率 |
|---|---:|---:|---:|
| Prefill 主投影（3 个 5 行 worker 分片） | 5×2048×2048 | 5 / 64 | 7.81% |
| Prefill 主投影（1 个尾分片） | 2×2048×2048 | 2 / 64 | 3.12% |
| Prefill K/V 投影（5 行分片） | 5×512×2048 | 5 / 64 | 7.81% |
| Prefill Attention QK/PV（按 head 分片） | 17×17×256、17×256×17 | 17 / 64 | 26.56% |
| Decode `serial_n` 主投影 | 1×64×2048 | 1 / 64 | 1.56% |
| Decode `parallel_n` 主投影 | 1×512×2048 | 8 / 64 | 12.50% |

因此，即使只看大投影实际执行期间，当前主 Prefill GEMM 的 TU 利用率仍约 7.81%，Decode 并行 N 主投影约 12.50%；它们偏低不是因为整阶段统计把短任务算进分母，而是 worker 任务映射本身分别只给 5 个和 8 个 TU 分配了 MAC。Prefill 的直接限制是 worker 分片后 M=5；Decode 的直接限制是 M=1 且每个 task 仅分到 8 个 N tile。现有 `wide2048` 结果没有覆盖 M/N/K 都足够大、可以让单 worker task 映射到 64 TU 的 Prefill 形状，因此不能据此断言 64-TU 饱和时的利用率。

## Prefill 根因

**1. M 方向分片让每个 worker 只用少量 TU。** `Program.row_jobs()` 按 worker 数切 M 行。本例 prompt=17、workers=4，投影 GEMM 被分为约 5、5、5、2 行的 worker 任务。`ReuseWindowGemm` 把任务的每行映射到一个 TU；array trace 中主要投影计算区间以 5-TU 组为主，尾任务更窄。每 worker 配置 64 TU，却在这些投影上通常只启用 5 个左右。

**2. N 维没有成为 worker 内的主要并行轴。** Prefill GEMM 把完整 N 交给每个 M 分片，`ReuseWindowGemm` 每次让四个 N tiles 共用输入窗口，并在同一组行 TU 上逐窗口推进。它节省了输入重读和 GM 缓冲，但没有把更多 N tiles 同时分配给剩余 TU。因此“活跃 TU 的 MAC 密度约 99%”与“整个阶段 TU 利用率约 0.58%”并不矛盾：工作中的 TU 很有效率，绝大多数 TU 没有得到任务。

**3. M 切片导致重复权重搬运。** 按本例 45 个 Prefill GEMM task 中的矩阵形状核算，逻辑权重 payload 约 193,077,248 bytes；按同一 wave、同一权重地址和形状去重后约 54,560,768 bytes，约 3.54 倍。主要投影在四个 worker 上各自读取完整权重矩阵；每个 worker 的 GM 是私有的，没有跨 worker 的权重广播或共享缓存。Prefill HBM 总读取计数约 197.6 MB，逻辑权重 payload 与该总量同一量级。这里的 3.54 是任务映射下的有效重复因子，不等于 DRAM 命令、缓存命中或 NoC flit 的精确放大率。

**4. 全局 wave 屏障保留了软件串行化。** runtime 只在 `drained()` 后才取下一个 wave；`drained()` 要求全部 worker 任务、GM 与 DMA 完成。一个 GEMM 的行分片能并行，但下一算子不能和当前算子的尾部重叠。17 行分成 5/5/5/2 行也会让后续 wave 等待较慢 worker。图编译器按 RMSNorm、QKV、RoPE/KV、Attention、Wo、FFN 等依赖顺序生成波次，当前没有跨算子流水。

**5. 阶段大部分时间不在 MAC 区间，但尚未完整拆分等待归属。** task trace 中 Prefill worker service 累计为 14,103,817 worker-cycles，约为可用 worker-time（4×4,210,942）的 83.7%；实际 array compute 约 1,511,424 worker-cycles，归一化后约 8.97%。因此 worker task 活跃时间远高于阵列 MAC 时间，非 MAC 路径很重要。已有 GM/WCP/array 资源追踪确认传输和矩阵编程存在，但不同资源区间会重叠；现有数据不能把剩余周期简单相加或可靠地分成 HBM、NoC、GM 本地端口、SFU、TE 队列各占多少。

## Decode 根因

**1. 串行 N 映射的 TU 宽度是 1。** Decode 的 M=1。基线每个输出 64 列 tile 被映射成一个 GEMV task，单个 task 启动 1/64 worker TU；N=2048 有 32 个 tile，任务分布到 workers 后再按波次继续。

**2. N 并行提高单个 task 的宽度，但没有增加可用 MAC 总量。** 同一 worker 中最多把 8 个 N tiles 映射到 8 个 TU。每步 GEMV task 从 224 降至 48，输出和 KV 均逐位一致；但总逻辑 MAC 和总 TU-cycles 不变，TPOT 反而高 0.59%。说明本配置中任务/阵列发射开销不是端到端的唯一主瓶颈。阵列计算墙钟区间降低后，权重读取、矩阵编程、输入 scatter、GM/WCP 等等待成为剩余关键路径候选。

**3. 预取实验否定了“简单提前读取即可隐藏等待”。** 在当前 K tile 计算时预取下一 tile 的输入/权重，保持同一真实 HBM 配置并逐位通过；但 TPOT 从并行无预取的 1,106,668.5 增至 1,142,159 cycles（+3.21%）。因此当前 staging/访问并发下该预取策略引入了资源竞争，没有转化为延迟收益。该功能默认关闭，只作为显式实验选项。

**4. 短 Attention 工作仍窄。** QK/PV 的 N/K 形状与单 token、短 KV 长度有关，并非 2048 宽投影；它不会自动因为大投影启用 8 TU 而变宽。全阶段利用率受这些窄任务、SFU 和波次等待共同影响。

## 软件串行化现状

已经消除/减少的部分：同一 wave 内发给不同 worker 的 GEMV/GEMM 可以并行；`parallel_n` 还能让一个 worker 的多个 TU 同时执行独立 N tiles；Prefill reuse window 对 B 权重和 A 输入做有限预取/复用。

仍然存在的部分：runtime 的全系统 wave drain 屏障；同一个 worker 同时只运行一个 task；Prefill 以 M 行切 worker、同一 worker 的 N tiles 逐窗口推进；K 累加必须沿既有 TU context 保持顺序；Attention/SFU/投影按依赖阶段提交，没有跨阶段流水。故软件串行化有所减少，但没有消除。

## 建议优先级

1. **先验证 Prefill 二维 tiling：** 将一组输入行（完整或成块 M）广播/分发到各 worker，每 worker 负责互不重叠的 N 区间。目标是每 worker 为同一 N 子块计算更多 M 行，让活跃 TU 从约 5 增至约 17，同时将完整权重在 worker 间切分，减少重复读取。保持 FP16 累加边界与 ReuseWindow 的数值契约不变，先用逐位测试，再配对真实 HBM 测 TTFT 和读流量。
2. **再测 wave barrier 的贡献：** 增加每 wave 的慢 worker、任务时间和等待区间统计；只在依赖无关的工作之间尝试异步推进，不能破坏写回 ACK、KV 可见性和模式切换排空契约。
3. **为 Decode 做容量/并发敏感性实验：** 固定硬件资源，比较 N tile 组宽 1/2/4/8 与真实 HBM 关键路径，检查更宽分组是否仍被搬运/编程限制。不要仅以 task 数降低作为成功标准。
4. **把 workload 扩到目标模型形状后再下架构结论：** 当前 1 层合成 workload 与 LLaMA-3.2-1B 只有 hidden size 相同；FFN、词表、head_dim、层数及真实权重均不匹配。它适合定位映射和控制问题，不代表目标 LLM 的最终利用率。

## 证据与边界

- 利用率区间：`results/wide2048_trace_serial_n/`、`results/wide2048_trace_parallel_n/`。
- 端到端同构建预取配对与模型结构核对：`decode_parallel_n_evaluation.md`。
- 阶段指标和全局 wave dispatch/drain：`hybridRuntime.cc` 的 `tick()`；任务形状/worker 分片：`experiment/program.py` 的 `row_jobs()` 与 `gemm()`；Prefill 四 N tile reuse window：`reuseWindowGemm.h`。
- 数值结果：serial、parallel N、parallel N prefetch 均检查 269 个张量逐位一致。资源区间日志是诊断追踪，约 0.8GB/次；报告只引用已收集结果，不要求常规重跑全量资源日志。

本报告用周期（cycle）作为时间单位。TU 利用率不包括未建模的 CPU 指令、tokenizer 或初始化时间；也不把并行 worker 的 service cycles 相加当作端到端时延。
