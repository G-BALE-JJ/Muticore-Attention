# Prefill 首 token 关键路径诊断

基线为全图驻留、混合读取和 DMA 落地页逐页复用。工作负载为 H2048、两层、16 workers 的纯 Prefill。TTFT 从请求开始计到首 token 退休。沿各任务最后退休的前驱回溯，两条链的执行、派发等待和控制传输之和均与实测 TTFT 相等。共享资源的等待记在受阻的任务内。[基线实验](../../../docs/LTCM_PREFILL_ONLY_EVALUATION_ZH.md#prefill-dma-落地页逐页复用) · [复算程序](analyze.py) · [数据汇总](summary.json)

| 关键路径统计 | S512 | S1024 |
|---|---:|---:|
| TTFT cycles | 5,109,650 | 9,947,654 |
| worker 执行区间 cycles | 5,049,858 | 9,704,202 |
| 任务就绪到派发 cycles | 41,994 | 177,005 |
| manager 派发和完成往返 cycles | 17,798 | 66,447 |
| FFN Gate、Up、Down GEMM 执行区间 cycles | 2,554,825 | 5,025,390 |
| 其中 Down 的 A 装载 cycles | 506,718 | 732,512 |
| 其中 FFN B 到达前及落地后读取的暴露等待 cycles | 302,614 | 805,991 |
| 其中 FFN B 编程所在阶段 cycles | 1,097,944 | 2,192,556 |
| B 编程 ACK 等待 cycles，包含于上行 | 491,520 | 983,040 |
| FFN A scatter 所在阶段 cycles | 467,408 | 934,746 |
| RMSNorm 执行区间 cycles | 639,949 | 1,260,631 |
| LM head 执行区间 cycles | 644,795 | 646,854 |
| LTCM 平均占用 | 26.25% | 50.60% |
| TU 实际计算忙占比 | 19.04% | 19.85% |

Down 的输入 A 具有 16 KiB 行跨度。一个 64×64 FP16 tile 跨 64 个 128 B 行片段。4 KiB 页轮转到四个 HBM 节点，16 KiB 的行跨度让同一 tile 的片外行片段落到同一个节点。核对两种规模的关键 Down 描述符时，128 个 K tile 都具有这一地址特征。当前 gather 等所有片段完成，接着写入 A scratch，等写 ACK 后再启动下一块 A 的装载。此依赖出现在进入 TU 之前。[混合读取及输入准备](../../../src/sst/elements/golem/hybrid/hybridRuntime.cc#L570) · [HBM 映射与 DMA](../../../src/sst/elements/golem/hybrid/networkMemory.h#L8) · [GEMM 装载顺序](../../../src/sst/elements/golem/attention/reuseWindowGemm.h#L317)

另一个串行边界在 TU。当前每个 TU 使用一个操作数 bank。下一块 B 的编程等待上一组 MAC 结束。编程 ACK 到达后才能 scatter A，随后启动 MAC。矩阵阶段包含上一组计算尚未完成的时间。各阶段等待和计算有重叠，局部减少的周期与 TTFT 差值分别记录。[矩阵与输入编程](../../../src/sst/elements/golem/attention/reuseWindowGemm.h#L427)

片外带宽的整段平均值约为 348 和 287 B/cycle，占当前模型 1280 B/cycle 乐观上界的 27.2% 和 22.4%。最忙的 HBM 节点分别为 88.5 和 76.7 B/cycle。最忙的 NoC 路由器出口按计数为 86.6 和 71.5 B/cycle。小请求集中、短时排队和关键依赖等待需要结合对照解释。HBM 读请求在后端内的最忙节点 P95 约为 125 和 129 个加速器 cycles。此计数从后端接纳开始，完整的 DMA 路径还包含 NoC、目录和片上落地。[S512 基线](../ltcm_dma_landing_reuse_20261128/s512-reuse/sst.log) · [S1024 基线](../ltcm_dma_landing_reuse_20261128/s1024-reuse/sst.log)

## S512 同构建资源敏感性

### 同一个 Down 任务的输入从哪里来

S512 第一层任务 `8465` 在 worker 12 上执行。它与 worker 4 上的 `8464` 各算一半输出列，读取同一份 64×8192 FP16 激活。寻址范围内有 64 个 SwiGLU 生产任务，worker 4 和 12 各生产 32 片，每片 16 KiB。每一片都有跨 worker 读者。当前 planner 只允许所有读者均在生产者所在 worker 的输出作为 LTCM 驻留候选，因此 64 片均经 HBM 交接。这个决定发生在运行时申请页之前。[当前驻留条件](../../../experiment/dataflow_plan.py#L432) · [任务描述符与基线轨迹](../ltcm_dma_landing_reuse_20261128/s512-reuse/trace.csv.tasks.csv)

任务 `8465` 把 1 MiB 输入分成 4 个 256 KiB K 窗口，供 4 个输出列组使用。第一个 K 窗口固定在本地并复用 3 次，余下 3 个窗口在每个输出列组重新装载。实际 A 读取量为 13 × 256 KiB，即 **3.25 MiB**。单次 A 装载先收齐一个 tile 的片段，再写入 scratch。写确认后才开始下一 tile。32 个 tile 都装完后，才进入该 K 窗口的计算。基线中这个任务执行 622,946 cycles，其中 A 装载占 281,607 cycles。[窗口推进](../../../src/sst/elements/golem/attention/reuseWindowGemm.h#L286) · [基线阶段记录](../ltcm_dma_landing_reuse_20261128/s512-reuse/sst.log)

| 同一个任务 `8465` | A 装载 cycles |
|---|---:|
| 基线 | 281,607 |
| NoC 提速 | 282,836 |
| LTCM 端口提速 | 270,840 |
| TU 广播及 scatter 提速 | 284,126 |
| NoC 和 HBM 一起提速 | 186,212 |

S1024 的两个关键 Down 具备同核生产且只有一个读者的映射，两个输入的 64 片均进入候选。第一层实际发布 47 片，第二层 49 片。其余片在生产时受页余量、目录项或分段约束，走 HBM。对同一个 A tile 的 gather 仍需等待本地和片外片段全部完成。S512 的源头是跨核交接，S1024 的这两个样本在准入阶段才出现回退。[S1024 准入轨迹](../ltcm_dma_landing_reuse_20261128/s1024-reuse/trace.csv.admission.csv)

### 首 token 对照

四组回放使用同一套冻结的程序、任务依赖、oracle 和模拟器库。NoC 配置改变链路、交叉开关、GM NIC 和 HBM NIC 速率。HBM 加速将控制器及其每周期推进的 Ramulator2 从 1.25 GHz 提到 2.5 GHz。LTCM 加速将 1R/1W 端口各自的传输率从 256 提到 512 B/cycle。TU 供数加速将 B 广播和 A scatter 的传输率从 256 提到 512 B/cycle。[回放程序](replay_probe.py)

| 配置 | TTFT cycles | 缩短 cycles | 缩短比例 | TU 计算忙占比 |
|---|---:|---:|---:|---:|
| 基线 | 5,109,650 | 0 | 0% | 19.04% |
| NoC 提速 | 5,088,781 | 20,869 | 0.41% | 19.11% |
| LTCM 端口提速 | 4,968,938 | 140,712 | 2.75% | 19.58% |
| TU 广播及 scatter 提速 | 5,000,050 | 109,600 | 2.14% | 19.45% |
| NoC 和 HBM 一起提速 | 4,459,460 | 650,190 | 12.73% | 21.81% |

在已提速的 NoC 上加快 HBM 服务，TTFT 再缩短 629,321 cycles。NoC 单独提速时，HBM 后端平均读耗时为 63.8 个加速器 cycles。一起提速时为 30.0 cycles，相比基线的 HBM 实际读、写字节数相同。两层关键 Down 的 A 装载合计从 506,718 降到 349,166 cycles。当前证据将主要敏感性定位到 HBM 服务和等待回包的依赖。时钟探针同时改变了 HBM 服务延迟和峰值，幅度适用于 S512。S1024 的结论来自实测关键链及地址映射。[仅 NoC 配置](s512-noc2x/probe.json) · [联合配置](s512-external2x/probe.json)

LTCM 端口提速后，最忙 worker 的平均本地读排队从 11.92 降到 2.57 cycles，TTFT 缩短 2.75%。TU 供数提速后，FFN 关键链上 B 编程 ACK 等待从 491,520 降到 294,912 cycles，B 等到可用的阶段从 314,902 增到 907,608 cycles。加快阵列装填后，关键链暴露了更多 B 在传输和本地读取上的等待。[分阶段计数](summary.json)

S1024 的历史完整输入保留实验把平均 LTCM 占用从 50.47% 提到 77.52%，TTFT 从 9,959,757 增到 10,012,841 cycles。按 tile 组织交接和预取时，性能指标应能区分数据占用空间、数据在消费者需要前可读，以及计算能否随批启动。当前适合在全图共用的生产者到消费者接口上评估这些边界。[历史完整驻留实验](../../../docs/LTCM_PREFILL_ONLY_EVALUATION_ZH.md#prefill-完整输入的保留式驻留)

四组通过 14,489 个张量的逐位验证、精确 KV 和架构审计，所有 LTCM 页与目录项均归还。逐节点 HBM 临时镜像已删除，输入、oracle 和逐字节相同的物理 HBM 输出与基线共用。
