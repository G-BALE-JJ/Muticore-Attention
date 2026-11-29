# 面向 Hybrid 多核 LLM 推理的 LTCM 块级内存管理方案

版本：2026-11-19  
范围为主项目的 Hybrid TE/SFU 多 worker 架构。  
依据：SMOOTH 论文、当前源码与已有 Prefill/Decode 验收报告

## 1. 先澄清当前 SFU 存储模型

当前架构的 SFU 模型确实配置了 row buffer 和 descriptor staging 两类**内部在途容量**，但这不等于项目已经冻结了两块独立的物理 SRAM。它们与 2 MiB/worker 的 GM/LTCM 不是同一个存储池，也不能被 LTCM 块管理器分配。

| 资源 | 当前参数 | 当前是否计时建模 | 实现边界 |
|---|---:|---|---|
| SFU row buffer | 65,536 B/执行副本 | 有容量/流水时序模型 | `SFURowPipeline` 用 `rowBytes_`、`rowUsed_` 做容量准入；row read/write 使用独立的 `TensorHardwarePipeline`，延迟为 1 cycle，读 32 elements/cycle，写 16 elements/cycle |
| SFU descriptor staging | 262,144 B/执行副本 | 有在途容量模型 | `SFURowPipeline` 以 `stagingUsed_`、`stagingBytes_` 做在途 job 容量和 admission backpressure；job 完成后释放 |
| SFU row contexts | 4 个 | 是 | 由 `vector_row_contexts=4` 配置，并受 `vector_fifo_elements / vector_lanes` 限制 |
| SFU beat/register pool | 64 elements FIFO，实际按 lane beat 管理 | 是 | 有 beat capacity、占用、回收、backpressure 和读/算/写端口流水线 |
| SFU 特殊函数 ROM | 22,528 B/bank × 4 bank | 是 | PWL ROM 吞吐和端口通过 special pipeline 建模 |

当前默认 `execution_replicas=1`，因此上表容量就是每个 worker 的总容量；若配置多个 execution replica，row/staging 容量按副本数复制。参数来源是 [architecture.py](../experiment/architecture.py) 和 [sfu.h](../src/sst/elements/golem/sfu/sfu.h)。

这里需要更严格地说：当前实现对 row buffer 的容量/端口流水和 staging 的在途容量/backpressure 做了 cycle-level 约束；但它不是已经综合完成的 RTL SRAM 宏，也不是一个可由 CPU/SFU 指令直接寻址的独立 `Memory` 组件。RMSNorm 的输入和 gamma 先通过 `globalMem_` 的 DMA 进入 `scratch_addr`，随后由 `rd_from_globalmem` 取出并复制到 `SFURowPipeline::Job` 的 C++ vector；因此 stagingBytes 是当前模型的内部工作集/在途容量约束，不能直接宣称为已经存在的额外物理 SRAM。

因此，本计划的第一阶段只管理 worker 的 GM/LTCM 动态区域。SFU row/staging 继续使用现有容量模型，并单独采集其 high-water、admission backpressure、row read/write wait 和 staging lifetime；不把它们合并到 LTCM bitmap 中。若后续要做真实硬件规格，必须另行决定这些容量由寄存器/beat buffer、banked SRAM，还是直接由 LTCM 流式供数实现，不能从当前参数自动推导出物理 SRAM。

## 2. 当前 LTCM 约束

每个 worker 的 GM/LTCM 当前为：

- 容量 2 MiB；
- 1 个读端口、1 个写端口；
- 每端口 256 B/cycle；
- 基础服务延迟 2 cycles；
- 本地队列深度 64；
- 单请求和 DMA burst 最大 4,096 B；
- DMA read 最大在途数 16。

`golem.LTCM` 复用现有 `GlobalMemoryImplement` 的 DMA/NoC 路径。不能通过本计划增加端口、容量、队列或带宽。TE partial-C 和 SFU 私有存储保留现有所有权与时序。

## 3. 目标和创新点

目标是让已完成最后一次真实读取的数据尽快释放，并利用释放出的空间隐藏后续搬运，而不是单纯降低 HBM 字节数。

本方案相对 SMOOTH 做三点适配和扩展：

1. **两级生命周期。** 每个块同时维护逻辑消费者计数和物理在途计数；两者都归零后才可复用，避免跨 TE/SFU、DMA 和 NoC 的迟到请求覆盖旧数据。
2. **多核压力感知预取。** 预取器同时查看本地 LTCM 队列、全局 NoC credit、HBM 在途请求和后继任务使用距离；每个 worker 有本地 credit，系统有全局预取 credit。
3. **细粒度生命周期、连续段传输。** 物理分配使用 4 KiB 块；相邻块先在描述符中合并为连续段，但发射到当前 LTCM 时仍拆成不超过 4 KiB 的真实请求，避免改变现有请求上限。逻辑地址可以非连续，传输仍尽量连续。

## 4. Profiling 设计：必须先做，但不必等到完美才开始优化

第一步先加入只读 profiling。Profiler 默认关闭，开启时不能改变任务依赖、地址布局和请求排序；正式性能结果必须使用关闭 profiler 的同构建运行。

### 4.1 统计对象

每个 worker、每个阶段（QKV/Attention/Wo/FFN/Decode）、每种数据类型（A/B/P/scale/weight/KV/output）分别统计：

```text
allocated_bytes, live_bytes, reclaimable_bytes, free_bytes
largest_free_run, allocation_failures, fragmentation
read_queue_depth, write_queue_depth, outstanding_dma, outstanding_noc
read_queue_wait, write_queue_wait, dma_wait, dependency_wait
prefetch_bytes, useful_prefetch_bytes, wasted_prefetch_bytes
```

定义：

```text
occupancy = allocated_bytes / 2 MiB
fragmentation = 1 - largest_free_run / free_bytes
early_reclaim_opportunity = reclaimable_bytes / 2 MiB
prefetch_useful_ratio = useful_prefetch_bytes / prefetch_bytes
```

### 4.2 事件

对每个 resident 块记录：

```text
allocate → write_submit → write_ack → publish
→ first_read → last_read → reclaim → reuse
```

对每个预取请求记录：

```text
prefetch_submit → prefetch_ack → first_use → last_use/evict
```

详细 trace 只记录分配失败、回收、预取、未使用淘汰和等待原因。每 1,000 accelerator cycles 记录一次低频快照，避免逐周期完整日志改变仿真开销。

### 4.3 建议新增接口

建议新增 `LTCMProfiler`，通过以下开关控制：

```text
GOLEM_LTCM_PROFILE=0|summary|events|full
```

初步落点：

- `src/sst/elements/golem/hybrid/hybridRuntime.cc`：任务、真实 ACK、消费者完成和等待原因；
- `src/sst/elements/golem/ltcm/ltcm.h` 及其真实后端：本地请求提交/开始/完成和队列；
- `src/sst/elements/golem/sfu/row_pipeline.h`：row/staging 使用量和 backpressure；
- `experiment/dataflow_plan.py`：计划中的消费者集合、块数量和预计最后使用者；
- 新增 `scripts/ltcm_profile/analyze.py`：生成 occupancy、碎片、生命周期和预取收益报告。

Profiler 的第一版只输出 JSON/CSV，不改变二进制任务格式，也不把验证副本作为运行时输入。

## 5. 块管理方案

### 5.1 物理块

第一版固定 `block_size=4096`。每个 2 MiB worker GM 有 512 个块，bitmap 仅需 64 B。只将当前允许动态复用的 GM 区域加入 bitmap；固定的 KV、TE、SFU 和已有不可复用区域继续排除。

每个 resident tensor 保存块段列表，而不是只保存一个连续区间：

```text
logical tensor → [(physical_start, run_length), ...]
```

相邻块在 DMA 前合并成一个请求，最大不超过当前 4 KiB 请求上限或由现有接口支持的连续请求边界；不得擅自扩大硬件请求上限。

### 5.2 两级生命周期状态

每个块维护：

```text
state
logical_use_count
physical_inflight_count
generation
producer
consumer_mask
```

状态为：

```text
FREE → RESERVED → FILLING → READY → IN_USE
IN_USE → RECLAIMABLE → FREE
```

只有以下条件同时满足才能从 `RECLAIMABLE` 变为 `FREE`：

```text
logical_use_count == 0
physical_inflight_count == 0
所有真实写入 ACK 已完成
没有未登记的跨 lane reader
```

Attention 的 P 和 scale 继续维护独立 reader 集合。最大任务编号不能作为跨 lane 完成 fence。

## 6. 压力感知预取

预取优先级：

| 优先级 | 内容 |
|---|---|
| P0 | 当前任务立即需要的数据 |
| P1 | 下一个 tile 必需的数据 |
| P2 | 后续一个 tile 的数据 |
| P3 | 预测性数据 |

预取必须同时满足：

```text
存在明确的后继消费者
目标块已经 RESERVED
空闲空间高于保留水位
LTCM 读/写队列未超过高水位
全局 NoC/HBM credit 足够
不会占用当前输出排空所需的写 credit
```

初始实验参数作为可调配置，不视为最终硬件常数：

```text
free_low_watermark  = 20%
free_high_watermark = 35%
read_queue_high     = 75%
lookahead           = 1 tile
global_prefetch_credit = 每 worker 1~2 个 4 KiB 块
```

预取数据只有在真实写 ACK 后才发布给计算；被预取但从未使用的数据必须计入污染率。

## 7. 按阶段实施

### Phase 0：事实冻结和基线（1 个工作日）

工作：

- 固定当前 `final_share_scatter`、baseline、S256/S512/S1024 配置；
- 固定计算库、传输库、oracle 和硬件参数；
- 在文档中记录 GM/LTCM、TE C、SFU row/staging 的独立容量和端口；
- 明确 profiler 开关默认为关闭。

输出：配置 hash、源码 hash、基线 latency、bitwise/KV/audit 结果。

### Phase 1：只读 profiling（3~5 个工作日）

工作：

- 实现 `LTCMProfiler` 和 SFU row/staging counters；
- 输出周期快照和关键事件 trace；
- 实现 `scripts/ltcm_profile/analyze.py`；
- 运行 baseline/selected 的 S256/S512/S1024 Prefill+Decode。

通过条件：

- profiler 开关关闭时 task trace 与基线字节一致；
- profiler 开启时 tensor bitwise、KV exact、architecture audit 全部通过；
- 输出每个 worker 的 occupancy、fragmentation、reclaimable bytes 和等待分类。

### Phase 2：只提前回收，仍保持连续分配（3~5 个工作日）

工作：

- 在 `dataflow_plan.py` 生成每个输出块的消费者集合；
- 在 runtime 根据真实读取完成更新 use count；
- 只允许连续区间分配，不启用非连续地址映射；
- 首个目标是 FFN A resident，保留现有 M=64、K=2048、N=512 和 rotating residency。

通过条件：

- 没有 stale read、覆盖未完成数据或错误复用；
- 所有 ACK/fence 检查通过；
- 对比 baseline/selected 给出提前回收字节和端到端 cycles；
- 如果只有空间变化而没有 latency 改善，不能进入下一阶段前宣称有效。

### Phase 3：4 KiB 块分配和连续段合并（5~7 个工作日）

工作：

- 新增 `LTCMBlockManager`；
- 实现 bitmap、块段表、generation 和两级生命周期；
- 先只覆盖 FFN A transient/resident 区；
- 记录段拆分次数和地址转换开销；
- 保留原连续路径作为 disabled control。

通过条件：

- 512-block bitmap 与容量配置一致；
- 每个真实 LTCM 请求仍遵守现有端口、最大请求和 ACK 约束；
- 计算结果逐位一致；
- 非连续分配带来的收益大于映射、拆分和额外调度开销。

### Phase 4：压力感知预取（5~7 个工作日）

工作：

- 新增 `PressureAwarePrefetcher`；
- 加入本地水位和全局 NoC/HBM credit；
- 先测试 lookahead 0/1/2 tile；
- 优先覆盖 FFN 下一 A window 和 Decode 下一权重 tile；
- 不改变当前 Decode K 累加顺序。

通过条件：

- 报告 useful prefetch ratio、pollution ratio、queue wait 和 TU data wait；
- Prefill 和 Decode 分别报告，不用 Prefill 收益掩盖 Decode 回退；
- 预取不能堵塞当前输出写回或关键需求读取。

### Phase 5：Attention 扩展（5~10 个工作日）

工作：

- 将 P 按 row band/tile band 建立块生命周期；
- P 和 scale 使用独立 reader set；
- 保持完整 reader fence；
- PV 只有在真实 P 发布后启动；
- 暂不宣称实现完整 row-wise PV pipeline。

通过条件：

- P/scale 读者集合和回收事件可追踪；
- 真实 ACK、KV exact 和 bitwise 全部通过；
- Attention、Prefill、完整请求分别报告 cycles。

### Phase 6：多核共享和硬件化评估（5~10 个工作日）

工作：

- 将预取 credit 与现有 width-2 weight sharing/cohort 对接；
- 统计 leader read、NoC fanout、follower landing、landing ACK 和 release；
- 根据 profiler 结果决定是否把 bitmap/use count 下沉到硬件；
- 若没有明确的空间或延迟收益，不增加硬件模块。

通过条件：

- 同构建 paired end-to-end 结果优于当前 selected；
- 无额外容量、端口、带宽的隐式使用；
- 完成资源审计和复现脚本；
- 给出是否值得 RTL 化的结论。

## 8. 验收口径

所有候选均必须与同一构建的当前 selected 和 disabled control 配对，报告：

```text
Prefill cycles
Decode TPOT cycles
完整请求 cycles
HBM read/write bytes
LTCM read/write queue wait
NoC/HBM outstanding
TU busy/utilization
useful/wasted prefetch
reclaimable bytes
```

同时满足：

- tensor bitwise 一致；
- KV exact；
- architecture audit PASS；
- 真实 LTCM/DMA/NoC ACK 闭合；
- 保持现有 FP16 舍入边界、K 累加顺序和 owner/fence 规则；
- 新增 profiler 不被当作硬件性能提升；
- 不把局部资源窗口、流量下界或 occupancy 直接称为端到端关键路径证明。

## 9. 明确的第一步

实际实施顺序固定为：

```text
先核对和冻结基线
→ 加 profiler，不改行为
→ 分析 reclaimable bytes 和等待原因
→ FFN A 连续区提前回收
→ 4 KiB 块化和连续段合并
→ 压力感知预取
→ Attention/Decode 扩展
→ 决定是否 RTL 化
```

如果 Phase 1 显示 `reclaimable_bytes` 很小，或者主要等待来自单读端口、TE 编程和任务依赖，就停止块化工作，优先优化供数调度；不能因为论文提出了块管理，就默认当前项目也一定受碎片限制。

## 2026-11-20：前三步的实现边界

新增 `GOLEM_LTCM_PROFILE=shadow`，实现了真实 GM port 全客户端追踪、4 KiB 内的 byte generation、实际 reader request/ACK、resident 未来 reader task 集合和 DMA/source/destination pin 区间。分析工具位于 `scripts/ltcm_profile/shadow.py`，格式和复现方式见该目录 README。

本轮的 shadow 指完整成功执行后的**离线回放统计**。未来 reader 来自描述符和完整物理 trace；还没有在线 reader credit 状态机、动态 block allocator 或真正的 early free。scratch/cache 的地址预留、已有有效数据和动态 resident reservation 分开呈现，不能将 `2 MiB - resident_bytes` 当成真正 free bytes。

实现后的下一道门槛：在同一个 selected S512、同一编译库上证明 profiler off/shadow 的完整 task trace、event trace、cycles、bitwise/KV 验收一致，然后评估 resident 的真实释放延迟。实验文件统一放在 `experiment/ltcm_shadow_20261120/`。只有验证过的 task-fenced 回收窗口才用于设计首版在线策略；物理 ACK 后的 hindsight 窗口仅作为更细粒度实现的潜力上界。

### 三步验收结果（2026-11-20）

前三步的离线 shadow 实现与完整 S512 同库配对均已完成。正式结果见 [`verified/REPORT.md`](../experiment/ltcm_shadow_20261120/verified/REPORT.md)：off/shadow 完整请求均为 6,366,002 cycles，18,108 张量 bitwise、KV exact、architecture PASS，task/event trace 字节一致。9,645,343 条区间通过 16 个 worker 的原生端口计数和 DMA pin 闭合审计。

resident 在所有 reader task 完成之后仍占用的空间×时间约为其总存放面积的 36.923%；单核保守可回收峰值为 128–272 KiB。但 resident pool 各核最少仍保有 256–448 KiB 整块空闲，所以当前证据证明存在释放偏晚，尚不证明容量或碎片是延迟主因。下一阶段的在线回收需要与真实地址复用和依赖调度配套验证，不能把上述百分比当作速度提升。

首次全量追踪发现了冻结 transport DSO 的 weak inline trace 函数覆盖导致漏记；已通过独立 probe 复现并把 binary hook 移至 GM 的实际完成路径。正式报告只使用修复后的重跑数据，旧失败证据另存于实验根目录。

### FIFO 深度与硬件控制元数据扫描（2026-11-21）

在每个 worker 每 cycle 处理 2 条完成通知的前提下，S512 的 FIFO 深度 4、8、16、32、64 Prefill 都是 5,095,396 cycles。S1024 的深度 4、8、16、32、64 分别为 10,142,376、10,192,694、10,137,847、10,137,847、10,137,847 cycles。S1024 的深度 16 是本次 workload 达到深度 64 结果的最小测点。

当前推荐硬件建模参数是每 worker 每 cycle 处理 2 条通知、FIFO 深度 16。这里的深度 16 只代表回收控制元数据的队列容量。它没有占用 GM/LTCM 数据容量，也没有改变 GM 端口。

成本模型按 4 KiB block、每 block 16 B 状态、每条通知 16 B、两个已完成任务暂存描述符、16 B 对齐估算。只管理 640 KiB resident pool 时，depth 16 的每 worker 元数据为 2,848 B，16 workers 合计 45,568 B。若覆盖完整 2 MiB LTCM，计数表加 FIFO 和暂存为每 worker 8,480 B，16 workers 合计 135,680 B。这是控制元数据容量估算，尚未经过 RTL 综合、面积、时序和功耗评估。

证据保存在 [FIFO 深度报告](../experiment/ltcm_credit_depth_20261121/REPORT.md)、[完整结果 CSV](../experiment/ltcm_credit_depth_20261121/summary.csv) 和 [硬件成本模型](../experiment/ltcm_credit_depth_20261121/cost_model.json)。

### 连续地址范围批量回收验证（2026-11-22）

把同一任务的 resident 更新按相邻物理地址合并后，S512 的对象更新从 31,012 条降到 24,591 个范围，S1024 从 132,964 条降到 93,745 个范围。使用现有软件批处理校准表按范围数量计费，Prefill 分别为 7,266,533 和 18,606,442 cycles，仍高于原调度的 5,137,315 和 10,314,683 cycles。

该结果证明了范围合并确实减少了控制记录数量，但当前成本表仍沿用对象批处理的处理成本，范围操作还没有独立的实测实现。因此这轮结果属于范围合并的保守敏感性实验，不能把它当作最终范围更新硬件或优化器的收益。证据位于 `experiment/ltcm_range_reuse_20261122/REPORT.md`。

### 硬件辅助回收时序模型初评（2026-11-22）

为了评估“把回收控制下沉到专用硬件”是否值得进入 RTL 设计，先在 SST 中加入了一个只描述时序的硬件辅助模型。模型沿用现有 resident 地址状态和消费者完成通知，增加每个 worker 的 credit FIFO、每周期最多处理 2 条通知，以及通知服务后的固定冷却延迟。实验固定 FIFO depth=16，扫描服务延迟 1、2、4 cycles。该模型没有增加 LTCM/GM 容量、端口、带宽，也没有把 SFU row/staging 建模成新的 SRAM。

| Prompt | 配置 | Prefill cycles | 相对 control | FIFO 峰值 | 最大 credit 等待 | 因回收等待的任务 |
|---:|---|---:|---:|---:|---:|---:|
| 512 | control | 5,137,315 | — | — | — | — |
| 512 | 硬件辅助，延迟 1/2/4 | 5,095,396 | -0.816% | 3 | 1/2/4 | 0 |
| 1024 | control | 10,314,683 | — | — | — | — |
| 1024 | 硬件辅助，延迟 1/2/4 | 10,137,847 | -1.714% | 16 | 16/32/64 | 0 |

八组运行的 tensor bitwise、KV exact、architecture audit 和地址复用审计全部通过。S512 和 S1024 在延迟 1、2、4 的 Prefill 周期相同，说明当前 workload 的主要收益来自在线提前回收和复用，回收通知的这几个固定延迟没有落到关键依赖路径上。S1024 的 FIFO 在 depth=16 达到峰值，硬件模型没有出现队列溢出；延迟增加只增加通知等待，不改变端到端周期。

本轮可以支持的结论是，增加一个轻量的回收控制器具有可评估的空间收益，且在当前 workload 上对 1~4 cycle 的控制服务延迟不敏感。它还不能证明需要真正的 RTL 控制器，因为当前模型没有面积、功耗、物理 SRAM 宏、寄存器实现和时序收敛数据。下一步应在相同参数下加入更高延迟和队列溢出压力测试，再决定是否为 RTL 设计冻结接口。

实现和结果见 [硬件辅助实验报告](../experiment/ltcm_hw_assist_20261122/REPORT.md)、[结果 CSV](../experiment/ltcm_hw_assist_20261122/summary.csv) 和 [结果 JSON](../experiment/ltcm_hw_assist_20261122/summary.json)。
