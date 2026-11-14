# Prefill 完整优化与验收

本轮选定 `final_share_scatter`。Prefill 从 **5,889,203 降至 5,137,315 cycles**（下降 12.77%），完整 Prefill + 2 Decode 从 **8,226,623 降至 7,516,277 cycles**（下降 8.63%）。原生 TU 计算忙碌利用率从 16.517% 提升至 18.934%。

Prefill HBM 读取 2,678,190,848 → 1,715,712,512 bytes（减少 35.94%）；写入 54,766,340 → 62,106,116 bytes。固定资源下比较了 20 个正式候选/对照，所有候选完成逐位数值验收。

复现入口：`HYBRID_HOST_FP16_SIMD=1 OMP_NUM_THREADS=2 python3 experiment/prefill_optimized.py --out experiment/my_prefill_run`。该入口读取已验收配置及冻结库，不改变通用运行器对其他形状的默认设置。

本轮实际采用的改动：

- 把独立 Norm/RoPE 任务从原来的 8 个 worker 均匀分配到现有 16 个 worker；在依赖和驻留规划之前更改映射，跨 worker 数据仍通过真实 HBM/NoC。
- LM head 按 N 划分到现有 TU，保持各输出的 K 累加顺序；这是组合配置选择，不把全局调度收益全部归因于 LM head 本身。
- 对 2 个消费者共享权重，覆盖 Down 与分块 Gate/Up；复用原有四个 8 KiB LTCM staging slot，通过真实转发和 ACK/fence 发布、回收权重。
- M>32 的窗口先对 64 TU 编程一次 B，再执行两个 32 行 A scatter/MAC wave，减少重复 B 编程；不增加操作数 bank。
- Norm 保留 4 个现有 row context，admission gap 设为 1024 cycles；Gate/Up N 分块为 512。

Selected `final_share_scatter`: Prefill **5,137,315 cycles**, full request **7,516,277 cycles**. Same-build control: 5,889,203 / 8,226,623 cycles. Prefill reduction 12.77%; native TU compute occupancy 16.517% → 18.934%.

Hardware fixed: 16 workers × 64 TU; FP16 contract; 256 B/cycle shared LTCM ports; mesh/xbar/GM/HBM NIC = 512/1024/256/512 GB/s. No added SRAM, TU operand banks, ports, or free peer forwarding. Norm row slots never exceed the existing four.

All formal candidates pass 21,727 bitwise tensor checks, exact KV, and architecture audit. Rebuilt control trace is byte-identical to the prior accepted run. Optional runtime changes disabled preserve the prior schedule.

| Candidate | Prefill (cycles) | Full request (cycles) | Native TU (%) | HBM read (bytes) | Host wall (s) |
|---|---:|---:|---:|---:|---:|
| Previous selection | 5,889,203 | 8,226,623 | 16.517 | 2,678,190,848 | 867.06 |
| Norm gap = 0 | 5,922,631 | 8,293,563 | 16.424 | 2,678,240,000 | 1165.12 |
| Scatter waves | 5,998,381 | 8,309,591 | 16.216 | 2,678,223,616 | 1168.27 |
| Norm + scatter | 6,117,219 | 8,453,886 | 15.901 | 2,678,240,000 | 1132.04 |
| Down weight sharing | 5,943,792 | 8,268,457 | 16.365 | 2,409,804,544 | 1054.86 |
| One Norm row | 6,080,642 | 8,444,540 | 15.997 | 2,678,240,000 | 1119.59 |
| Rebuilt control | 5,889,203 | 8,226,623 | 16.517 | 2,678,190,848 | 1143.58 |
| Rebuilt Norm + scatter | 6,117,219 | 8,453,886 | 15.901 | 2,678,240,000 | 1152.72 |
| Gate/Up + Down weight sharing | 5,878,853 | 8,226,623 | 16.546 | 1,705,161,472 | 1011.50 |
| Vector distribution + scatter | 5,455,715 | 7,851,782 | 17.829 | 2,688,725,760 | 1120.15 |
| Vector distribution + parallel LM + scatter | 5,406,175 | 7,729,756 | 17.993 | 2,688,791,040 | 1131.95 |
| Vector distribution + parallel LM | 5,241,132 | 7,594,614 | 18.559 | 2,688,913,920 | 1103.96 |
| Parallel LM only | 5,876,927 | 8,226,623 | 16.551 | 2,678,256,128 | 1148.68 |
| Vector + LM + weight sharing | 5,174,555 | 7,508,498 | 18.798 | 1,715,712,512 | 1019.53 |
| Vector + LM + weight sharing + scatter | 5,137,315 | 7,516,277 | 18.934 | 1,715,712,512 | 1031.34 |
| Vector + LM + Norm gap = 0 | 5,229,461 | 7,584,580 | 18.601 | 2,688,758,272 | 1185.57 |
| Vector + LM + producer N = 1024 | 5,507,244 | 7,908,819 | 17.662 | 2,688,791,040 | 1145.62 |
| Vector + LM + math interleaving + gap 0 | 5,210,956 | 7,554,138 | 18.667 | 2,688,791,040 | 1092.21 |
| Vector + LM + math interleaving | 5,211,553 | 7,554,138 | 18.665 | 2,689,020,416 | 1138.42 |
| Vector distribution only | 5,226,377 | 7,610,867 | 18.612 | 2,688,848,640 | 1088.11 |
| All scheduling optimizations together | 5,158,815 | 7,499,432 | 18.855 | 1,715,712,512 | 869.83 |

| Selected FFN | First submit → last ACK (cycles) | Native TU (%) | Compute floor | Current HBM floor | Current NoC floor |
|---|---:|---:|---:|---:|---:|
| Layer 0 | 1,318,983 | 29.812 | 393,216 | 367,821 | 225,280 |
| Layer 1 | 1,306,234 | 30.103 | 393,216 | 367,821 | 225,280 |

Host wall time covers full Prefill + 2 Decode run_prepared, including preparation and validation; excludes oracle generation and this analysis. Runs overlap on the host: these wall times are recorded costs, not a controlled host performance comparison. Accelerator trace uses 1,000 simulator ticks/cycle.

| Selected resource floor | Cycles |
|---|---:|
| Scheduled TU work / 1,024 TU | 972,712 |
| Current HBM bytes / 1,280 B/cycle | 1,388,921 |
| Current NoC max directional bytes / 2,048 B/cycle | 837,751 |
| Maximum of these floors | 1,388,921 |
| Measured Prefill | 5,137,315 |

Measured / partial resource floor = **3.699×**; excess 3,748,394 cycles. Floors assume ideal service and overlap, omit full dependency/GM/SFU causality, and use the selected traffic. They do not establish an algorithmic global minimum.

流量优化会降低“当前流量下界”本身，因此该比值可能随延迟下降而升高；不能据此说优化退步，也不能把当前重复读取视为算法必需流量。TU 理想计算下界和每层理想权重只读一次的带宽下界另见 comparison.json。

Candidate interpretation: reducing admission gaps can disrupt downstream memory scheduling; weight sharing reduces HBM reads but adds real NoC/local transfers and cohort fences. Accept only the full end-to-end winner. Vector ownership is changed before dependency/residency planning; parallel LM partitions N while preserving each output’s K order.

Remaining constraints: one operand context per TU prevents overwriting B/A while the current MAC uses it; GM service includes per-request setup and shared-port arbitration; HBM has row conflicts and queueing. The earlier full SwiGLU→Down K-stream prototype remains rejected because FP32 carry and HBM staging cost exceeded overlap savings. Direct bounded peer forwarding requires a separate physical transport/ownership implementation and is not claimed complete here. No claim of exhaustive global optimization or saturation.

Incomplete preparation attempts and the aborted initial vector mapping are excluded from acceptance. See `comparison.json`, per-run validation/provenance, `selected_config.json`, and `reproduce.txt` for exact evidence.

最新前置依赖链闭合结果（cycles）：

| Run | Execution including resource waits | Admission | Dispatch | Completion |
|---|---:|---:|---:|---:|
| control_new | 5,867,091 | 154 | 11,145 | 10,813 |
| final_share_scatter | 5,109,720 | 1,966 | 13,011 | 12,618 |

Execution 包含任务内部访存/编程/数学资源等待；该链精确闭合 Prefill，但不是完整跨资源因果 DAG。不能把全部差距归因为 manager 控制、HBM 峰值不足，或把不同资源计数相加成端到端延迟。


## 最终 FFN 直连尝试

曾实现过一个软件 runtime 直连实验，但该路径不符合硬件建模要求，现已从正式 runtime 撤回。它把 SwiGLU 结果通过软件回调写入 LTCM，再由 Down 读取，不能代表真实硬件生产者/消费者通道。历史运行在功能校验阶段失败，首个差异出现在 token 512 的 Attention K/V；证据保留在 `direct_kstream_report.json` 和 `kstream_direct_v4/validation.json`，不作为性能或正确性结论。

当前验收版本仍是 `final_share_scatter`：所有 21,727 个张量逐位通过、KV exact、架构审计 PASS。后续若继续优化，必须在硬件模型中增加并建模真实的生产者/消费者通道、数据搬运带宽、背压和 ACK 生命周期；在此之前不应使用软件缓冲区宣称降低延迟。

## 现有硬件架构内的完整优化结论

在不增加 FIFO、端口、片上通道或硬件 ACK 的约束下，已完成现有调度旋钮的正式组合复核：Norm admission、scatter wave、Gate/Up/Down 权重共享、向量 worker 分布、LM head 并行、producer pipeline、输入驻留、输出重叠和数学交错均已覆盖。Prefill 最优仍为 `final_share_scatter`（5,137,315 cycles）；完整请求最优为 `final_all`（7,499,432 cycles），但其 Prefill 为 5,158,815 cycles，因此不替换 Prefill 正式版本。两者互不支配，差异来自 Norm gap 与数学交错改变了后续 HBM/GM 队列时序。

剩余差距主要来自现有硬件的单 operand 上下文、共享 GM/LTCM 端口、矩阵编程 ACK、scatter/输出提交和跨层依赖。没有合规的现有硬件路径可以把 SwiGLU 输出直接喂给 Down；软件 runtime 缓冲方案已撤回，不计入优化结果。
