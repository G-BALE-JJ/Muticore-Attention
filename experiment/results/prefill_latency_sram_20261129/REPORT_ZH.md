# 纯 Prefill 首 token 关键路径与 SRAM 占用

S512 和 S1024 使用 H2048、2 层、16 workers。主剖析取最新跨核副本实验的 `reused` 组，它要求副本预计在窗口内可用且至少还有两个未派发读者。对照取同一构建的 `delayed` 组。测量从请求进入加速器到首 token 写回 ACK 且 manager 收到完成通知，使用 SST 实测的加速器 cycles。计算密集阶段与访存等待均沿实测时间戳划分。[实验配置与对照](../ltcm_exchange_window_20261129/REPORT_ZH.md)

## 端到端延迟

从首 token 对应的 Argmax 沿最后完成的依赖回溯。当一个任务等待多个并行前驱，只计最后完成的那条依赖。下表按算子累计落在这条链上的时间，从该任务前驱完成计到该任务退休。并行任务和其他 worker 的资源竞争可能改变哪个前驱最后完成。详细 CSV 也列出每个算子在全图的任务数、首任务和末任务时间、所有 worker 执行区间的并集。各算子的全图窗口可以重叠。 [算子时间明细](operator_cycles.csv) · [S512 逐任务链](s512-reused_critical_tasks.csv) · [S1024 逐任务链](s1024-reused_critical_tasks.csv)

| 算子在首 token 依赖链上的时间（cycles） | S512 | S1024 |
|---|---:|---:|
| Embedding | 15,402 | 30,314 |
| 两层 RMSNorm | 512,861 | 1,012,160 |
| Q、K、V 投影 | 457,187 | 332,465 |
| RoPE、KV 复制和提交 | 33,327 | 315,854 |
| Attention QK | 20,308 | 133,307 |
| Softmax | 195,073 | 776,042 |
| Attention PV | 76,701 | 376,196 |
| Attention 在线状态更新 | 89,964 | 242,372 |
| Attention 每头结果和拼接 | 142,730 | 533,305 |
| Wo | 203,438 | 351,723 |
| 残差 | 40,379 | 44,500 |
| FFN Gate | 780,888 | 1,468,988 |
| FFN Up | 753,072 | 1,421,156 |
| SwiGLU | 26,439 | 28,978 |
| FFN Down | 679,451 | 2,147,281 |
| 最后的 RMSNorm | 128,036 | 254,381 |
| LM Head | 717,707 | 625,328 |
| Argmax | 1,249 | 1,247 |
| **实测 TTFT** | **4,874,212** | **10,095,597** |

| 同一条链按发生位置统计（cycles） | S512 | S1024 |
|---|---:|---:|
| 任务依赖齐备至派发 | 51,419 | 171,716 |
| 派发至 worker 开始 | 9,370 | 32,346 |
| worker 开始至完成 | 4,804,199 | 9,859,301 |
| worker 完成至 manager 退休 | 9,224 | 32,234 |
| **实测 TTFT** | **4,874,212** | **10,095,597** |

首 token 后的收尾分别为 32 和 24 cycles，整段请求耗时分别为 4,874,244 和 10,095,621 cycles。原延后落地组的 TTFT 分别为 4,919,309 和 10,051,807 cycles。S1024 的原延后落地组同样有 696,863 cycles 的关键 Down A 装载，两个组的 FFN B 编程 ACK 时间相同。 [同构建原始测量](latency.json)

S1024 的 Q/K/V 在依赖链上的占比下降，主要是在多个任务并行时，最后到达的前驱转到其他算子。这里的数字描述对首 token 的贡献。单个算子执行区间和全图完成窗口可从明细查到。四个块内 RMSNorm 和最终 RMSNorm 合计占 TTFT 的 13.15% 和 12.55%。对应 worker 区间中 SFU 的提交到完成分别覆盖 616,680 和 1,233,360 cycles，约占 RMSNorm worker 区间的 96% 和 98%。SFU 提交到完成包含内部队列和执行。[关键链复算](latency.py)

## 供数与重叠

Gate、Up、Down 三类 GEMM 合计占首 token 依赖链的 **45.41% 和 49.90%**。关键 GEMM 在其 worker 执行区间中，所在 worker 的 TU 完全没有 MAC 的时间分别为 **53.14% 和 58.84%**。全图按实际 TU 忙周期和 1,024 个 TU 容量统计，MAC 利用率分别为 **19.96% 和 19.55%**。两种比例的分母不同。[阵列与任务计时汇总](latency.json)

| 关键链上的 Gate、Up、Down 内部计时（cycles） | S512 | S1024 |
|---|---:|---:|
| A 窗口装载 | 34,486 | 726,754 |
| B 等待 DMA 或共享转发完成 | 215,018 | 469,348 |
| B 等待 LTCM 取数或快照可用 | 189,467 | 330,217 |
| B 编程阶段 | 1,075,552 | 2,194,478 |
| 其中 B 编程提交至 ACK | 491,520 | 983,040 |
| A scatter 阶段 | 466,974 | 934,668 |
| B 预取在途且本任务已有 MAC | 1,031,270 | 2,060,916 |
| 输出待确认且本任务已有 MAC | 174,259 | 248,357 |

这些内部计数的时间可能相交。B 编程阶段包括旧 MAC 仍在跑的时间，A scatter 也可能与同一个 tile 的第一波 MAC 重叠。外层 TTFT 只使用任务时间戳闭合，内部计数用于定位机制。 [GEMM 时间记录与重叠计数](../../../src/sst/elements/golem/attention/reuseWindowGemm.h#L185)

- **两种长度共有 TU 侧的串行边界。** B 预取和计算已重叠，每个 TU 仍只有一份操作数上下文。下一块 B 编程要等上一轮占用同一组 TU 的 MAC 完成。B 编程 ACK 后才能 scatter 新 A，再启动 MAC。仅 B 编程请求到 ACK，已经是 491,520 和 983,040 cycles。当前 tile 的这部分时间无法被同组上一轮 MAC 覆盖。 [单 bank 配置](../../../src/sst/elements/golem/tileunit/tileUnitArrayModel.h#L78) · [B 编程和 A scatter 顺序](../../../src/sst/elements/golem/attention/reuseWindowGemm.h#L427)
- **S512 的关键 Down 已经绕开整窗 A 装载。** 原延后落地组的两层关键 Down 累计记录了 246,775 cycles 的 A 装载，最新组只剩 34 cycles，Down 在关键链上少了 243,564 cycles，整个 TTFT 少了 45,097 cycles。最新组两个 Down 的跨核副本最后一次写 ACK 分别在对应任务开始前 443 和 238 cycles 到达。运行时拿到已有的 LTCM 地址后直接读。等待数据到齐的约束仍在，部分搬运已移到生产期间。 [S512 对照副本轨迹](../ltcm_exchange_window_20261129/s512-delayed/trace.csv.ltcm.csv.peer.csv) · [S512 最新副本轨迹](../ltcm_exchange_window_20261129/s512-reused/trace.csv.ltcm.csv.peer.csv) · [读取路径](../../../src/sst/elements/golem/hybrid/hybridRuntime.cc#L3172)
- **S1024 仍有明显的 A 供数缺口。** 两层关键 Down 的 A 装载分别为 406,396 和 304,570 cycles，合计 710,966 cycles，占 TTFT 的 7.04%。两项描述符的 A 行距是 16 KiB。每个 A tile 在回退到 HBM 时读取 64 行、每行 128 B。4 KiB 页在四个 HBM 节点轮转，同一 tile 的片外行片段具有相同的节点余数。混合读取要等各片段到齐，装载路径随后等写入 LTCM scratch 的 ACK 才推进到下一 tile。局部回包延迟会被这种串行依赖反复暴露。 [行片段混合读取](../../../src/sst/elements/golem/hybrid/hybridRuntime.cc#L717) · [A 窗口装载状态机](../../../src/sst/elements/golem/attention/reuseWindowGemm.h#L315)
- **S1024 的 Attention 也是关键链的一大段。** QK、Softmax、PV 和在线更新及拼接合计 2,061,222 cycles，占 20.42%。其中 Softmax 累计 776,042 cycles，PV 累计 376,196 cycles。PV 内 B 的 DMA 或转发等待 245,187 cycles，因此长序列的供数问题也出现在 Attention 链上。 [逐算子和 GEMM 计数](operator_cycles.csv)
- **LM Head 在 S512 更突出。** 它累计 717,707 cycles，占 TTFT 的 14.72%。S1024 为 625,328 cycles，占 6.19%。两种长度的关键 LM Head 任务各读取 32 MiB HBM 数据。LM Head 使用不同的 GEMV 状态机。当前 trace 可核对 HBM 字节及 TU 的 MAC 区间，细分 HBM 等待、编程和 scatter 的耗时还缺对应计时。 [GEMV 状态机](../../../src/sst/elements/golem/hybrid/parallelNGemv.h) · [S512 关键任务](s512-reused_critical_tasks.csv) · [S1024 关键任务](s1024-reused_critical_tasks.csv)

| 带宽与回包指标 | S512 | S1024 |
|---|---:|---:|
| 四节点实际 HBM 读写平均（B/cycle） | 349.58 | 285.83 |
| 最忙 HBM 节点读写平均（B/cycle） | 88.10 | 76.06 |
| 最忙 NoC 路由器出口平均（B/cycle） | 86.44 | 70.26 |
| HBM 后端读平均（加速器 cycles） | 66.40 | 57.08 |
| 各 HBM 节点读 P95 的最大值（加速器 cycles） | 129.60 | 129.60 |
| 本地 LTCM 读排队均值最大的 worker（cycles） | 15.61 | 15.47 |

整段 HBM 均值相当于模型 1,280 B/cycle 乐观上界的约 27% 和 22%。当前数据指向生产者到消费者的回包与落地 ACK、以及 TU 操作数上下文这两种串行依赖。整段平均带宽无法辨认单个 bank 或短时间窗的饱和。上一版 S512 的同构建对照中，仅加倍 NoC 带宽少 0.41%，NoC 和 HBM 一起提速少 12.73%。当时 HBM 提速同时改变了服务时间和带宽，这两个数值属于上一版调度。 [当前逐项原始计数](latency.json) · [上一版资源对照](../prefill_critical_path_20261128/REPORT_ZH.md)

## SRAM 占用

SRAM 指每 worker 由 LTCM 分配器管理的 2 MiB、512 个 4 KiB 页，16 workers 共 32 MiB。申请成功提交后开始计入分配，从逐页归还处扣减。因此目录项中的待回收页和数据还未到齐的预留页都计入占用。申请字节与占用页之间的小差值反映页取整。图表的横轴覆盖请求开始到首 token，1,000 个时间区间按周期精确积分后显示。竖虚线为依赖链上两层最后任务的退休点。单 worker 峰值采用分配器原计数。 [占用重建程序](sram.py)

图上排为 16 workers 的平均和各时间区间的最低至最高 worker，占用曲线的阴影可见核间不均衡。中排按分配器对象用途分层。下排为各区间内目录用满的 worker·cycle 比例，并标出用满时仍剩至少 128 个物理页的比例。 [SRAM 占用曲线](sram_utilization.png) · [曲线数据](sram_curve.csv)

S512 有 74 次目录拒绝，发生在 13 个工作区任务。S1024 有 1,554 次目录拒绝，发生在 312 个任务。落在关键链上的 S512 和 S1024 任务分别有 0 个和 10 个。S1024 这 10 个任务完整的就绪到派发时间总共 2,424 cycles，包含其他可能的派发等待。目录确实限制了局部申请，首 token 直接计到这些任务的派发等待较少。S1024 每次拒绝时，空闲页数都够容纳该申请按页取整的总大小，空闲页中位数为 368 页，即 1.44 MiB。物理目录上限为 64 项。多对象申请一次要新增多个目录项，因此目录尚余少量项时也会拒绝。 [分配器目录检查](../../../src/sst/elements/golem/ltcm/ltcmManager.cc#L48) · [S1024 准入原始轨迹](../ltcm_exchange_window_20261129/s1024-reused/trace.csv.admission.csv)

| 物理 LTCM 占用统计 | S512 | S1024 |
|---|---:|---:|
| 平均分配占用 | 43.43% | 50.60% |
| 平均申请字节占比 | 43.40% | 50.59% |
| 16 workers 同时占用的峰值 | 94.27% | 85.84% |
| 单 worker 峰值 | 97.66%（500 页） | 88.28%（452 页） |
| 全局占用低于 25% 的时间 | 43.89% | 27.77% |
| 全局占用达到 75% 的时间 | 27.62% | 38.24% |
| Output 对象的平均占用 | 26.76% | 32.18% |
| 目录用满的 worker·cycle 占比 | 0.008% | 1.44% |

两个规模的平均占用都被阶段变化拉低。S512 两段 FFN 的 Output 对象形成 90% 以上的高占用区，约占 TTFT 的 12.65%。它的跨核 Down 副本按 Output 分配，每份为 1 MiB。S1024 的占用高于 75% 的时间更长，全局峰值反而更低。S1024 出现目录卡住申请时，物理页通常仍有较大余量。Output 表示分配器的用途分类，包含驻留输出和若干交接副本。 [Output 对象分类](../../../src/sst/elements/golem/hybrid/hybridRuntime.cc#L1387) · [每 worker 统计及精确峰值](sram_summary.json)

## 复核与文件保留

两组回放开启现有 LTCM 物理占用事件记录，并使用原实验的模拟器库、程序镜像、任务图和内存配置。首 token 时间、逐任务时间线、分配器统计及准入事件与原实验逐字节相同。S512 的 14,489 个张量和 S1024 的 53,401 个张量均逐位通过，KV 精确，架构审计通过。重建的 16 workers 每类分配器字节周期积分与原始计数精确一致。 [时序与回放复核](sram.py)

占用轨迹已无损压缩，逐节点临时镜像由验证流程清理。程序、oracle 和经逐字节核对一致的输出文件通过硬链接复用。相对于原归档新增约 110 MiB。复算可在项目根目录运行 `python3 experiment/results/prefill_latency_sram_20261129/latency.py`，再用装有 NumPy、Matplotlib 的 Python 运行同目录的 `sram.py`。
