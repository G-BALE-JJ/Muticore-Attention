# Prefill 全量 LTCM SRAM 动态管理与 SST 建模方案

**设计审阅稿 · 2026-11-25**。首版即将每个 worker 的整块 **2 MiB LTCM 数据 SRAM** 交给一个硬件管理单元。按 4 KiB 分块，复位时全部 512 个物理块均可分配。激活、权重、累加中间值、融合输出、KV 本地副本和 DMA 暂存共用一张自由位图。一个块只在某个对象的生命周期内归它使用，释放后任何用途都可以申请，地址和容量均不按角色划分。

这里的全局可用覆盖每个 worker 内的全部 LTCM 数据地址。16 个 worker 合计 32 MiB，调度器可结合各核余量选择执行位置，跨核消费按实际 NoC/DMA 路径计时。TE 私有 C SRAM、SFU 内部流水容量另行记账。设计目标是让等待中的计算或融合消费者及时拿到空间，提高有效 SRAM 和 TU 利用率、缩短 Prefill 拖尾，并降低首 token 和完整请求的 cycles。

当前 SST 实现、对照实验和设计余项见 [全量 LTCM 动态管理实现与实验评估](LTCM_DYNAMIC_SRAM_EVALUATION_ZH.md)。

## 决策依据

| 现有证据 | 对设计的约束 |
|---|---|
| S512 原调度，Prefill 第 1,175,327 cycle，旧布局当时允许 worker 0 存放中间输出的 640 KiB 中有 448 KiB 整块空闲，分四段，最长 128 KiB。该历史窗口的外部碎片指标为 71.4% | 一个假设的 192 KiB 请求需要 48 个 4 KiB 块。连续分配无法满足，128 + 64 KiB 两段即可容纳。首先在真实请求到达时记录大小、可用段和失败原因，判断此类机会有多少落在关键路径 |
| 历史 S512 shadow 统计中，全部 reader task 完成后仍保留的 resident 空间约占其驻留 byte-cycles 的 36.923%。各核最少仍有 256–448 KiB 整块空闲 | 同时观察释放滞后、错失的本地生产者→消费者交接、预取能否及时到达。低有效占用可以和带宽或 SFU 瓶颈同时出现 |
| 原调度与已有硬件辅助回收时序原型的历史 Prefill 对照分别为 S512 的 5,137,315 → 5,095,396 cycles 和 S1024 的 10,314,683 → 10,137,847 cycles | 将现有在线回收列为第二基线。新组件要单独承担选址、翻译、争用和重试成本，增量收益从这条基线起算 |

数字来自已有图和实验记录，本稿只核对源码、图表及文献。快照只覆盖旧布局选定的地址。新设计的整核空闲量和碎片率需从全部物理帧重新测量。[S512 空闲段快照](figures/prefill_sram_external_fragmentation_en.svg) · [既有方案与历次验收](LTCM_SMOOTH_MEMORY_MANAGEMENT_PLAN_ZH.md)

## 1. 从固定地址迁移到动态所有权

默认 `final_share_scatter` 在 4 个 manager、16 个 worker 上执行。每核 64 个 TU，共享 GM 为 2 MiB，1R/1W、每方向 256 B/cycle、本地基础服务 2 cycles、本地队列深度 64、单次请求及 DMA burst 上限 4096 B，DMA read 在途上限 16。新增的是控制逻辑和元数据存储。数据端口、TE 私有 C SRAM、SFU row/staging 和 HBM KV 的容量与所有权沿用当前架构。[硬件参数](../experiment/architecture.py) · [真实 SST 拓扑和端口](../experiment/real_config.py)

TE 私有 partial-C SRAM 为 64 KiB，当前真实与接口后端均采用读写各 256 B/cycle。既有全量动态分配报告的实验使用读写各 64 B/cycle。TE 组件已有独占的投影 partial-C 与 Attention 存储模式，后者可承载 QK tile 和 Attention 累加器。当前 Hybrid 的 `ReuseWindowGemm` 跨 K 窗口保存的 C 和送往 SFU 的 score/P 均使用共享 GM。若后续接入私有复用，由 TE 在旧任务排空后移交存储模式，并独立核算容量、读写端口争用和完成时序。[TE 存储接口](../src/sst/elements/golem/tileengine/tileEngine.h) · [当前 C 恢复路径](../src/sst/elements/golem/attention/reuseWindowGemm.h)

**分配契约。** 每核的有效数据偏移为 `[0, 0x200000)`。页框 0 至 511 具有相同资格，最后一个字节也可保存普通数据。客户端只提交长度、对齐、访问方式、生命周期和持久化要求。角色标签仅用于追踪与调度优先级。分配器在全核空闲帧中选址，实际占用由同时存活的对象决定。例如，DMA landing 收到最终 ACK 且数据已消费后，同一物理帧即可交给 SwiGLU 输出。

**全地址可用需要同步改造的访问方**

| 访问方 | 新协议 |
|---|---|
| TE、FFN 和权重共享 | A/B、共享权重、GM 中的 FP32 carry 和输出都使用带代号的对象句柄。四个 B 槽等流水深度限制继续约束并发数，槽位只存本次 grant 返回的引用。跨任务复用 A 时保留该对象的 reader 和 pin |
| SFU 和 Attention | scratch、score、P、scale、KV 本地副本均按实际大小申请。将 SFU 的低地址 scratch 和 KV 槽号换算改为对象内偏移。用显式 valid 位表示可选对象，确保物理页 0 可正常读写。KV 副本在对应 HBM commit 后发布 |
| DMA 与网络 | 传输描述符持有本次源、目的句柄和范围，landing/extraction 使用动态帧。完成标志、序号和槽选择移至 DMA 控制寄存器，通过带时序的状态读取或完成应答访问。同步修改尾部标志读写和扣除末尾 64 B 的边界检查，将新增寄存器及其访问计入硬件成本 |
| planner 与 driver | 输出逻辑视图、生产者、消费者和合法回退路径，运行时按 grant 派发。所有数据客户端，包括重试、原位访问和回退路径，都须持有有效映射。使用 HBM 路径所需的本地暂存也走同一申请接口 |

地址常量及尾部状态的改造可从下列入口追踪。[Hybrid driver](../src/sst/elements/golem/hybrid/hybridRuntime.cc) · [SFU scratch](../src/sst/elements/golem/sfu/sfu.cc) · [DMA landing](../src/sst/elements/golem/hybrid/networkMemory.h) · [GM 完成标志](../src/sst/elements/golem/globalmemory/globalmemory.cc) · [GEMM 本地范围检查](../src/sst/elements/golem/attention/reuseWindowGemm.h)

当前 Python planner 已按 DAG 计算 reader、预选同核输出、分配连续区间。可选 `GOLEM_LTCM_ONLINE_REUSE` 路径读取预先生成的位置和前代关系，在 driver 中处理完成 credit。物理选址仍发生在构图阶段。替换时保留 RAW/WAW、worker/lane、cohort 和 KV 语义依赖，将“共用旧固定地址”产生的顺序边换成真实分配 grant。旧镜像可在固定布局基线下按原 ABI 读取。全量模式由同一输入生成带版本的对象旁表，驱动只接受逻辑引用并校验表长与版本。旁表从所有合法候选生成，包含旧 planner 因找不到连续空间而略过的输出。[规划与镜像](../experiment/dataflow_plan.py) · [当前 driver](../src/sst/elements/golem/hybrid/hybridRuntime.cc) · [驻留张量的视图语义](../src/sst/elements/golem/hybrid/residentTensor.h)

## 2. SST 子组件与硬件数据通路

拟注册 `golem.LTCMManager` 为 SST ELI SubComponent，在 `hybrid.Driver` 新增按 worker 编号的 `ltcm_manager` slot。单核控制器完成映射、准入、记账和仲裁。现有 `ltcm` slot 仍承载真实 GM、DMA 和 Merlin 接口。共同父组件可通过返回 accepted/busy 的有界 API 搬运描述符，控制应答按模拟周期送达。跨 worker 消息通过现有网络计时。接口后端用于功能比对，正式结果取 real backend。[LTCM 子组件](../src/sst/elements/golem/ltcm/ltcm.h) · [独立构建注册入口](../experiment/elements.cpp) · [构建清单](../experiment/build.py)

```mermaid
flowchart LR
    DAG["任务 DAG / reader 范围"] -->|Reserve / Close| MMU["每 worker 的 LTCMManager"]
    MMU -->|grant / busy / HBM| RUN["worker 调度与融合"]
    RUN --> ENG["TE / SFU / DMA"]
    ENG -->|handle、偏移、长度| MMU
    MMU --> MAP["段翻译、pin、拆分"]
    MAP --> GM["2 MiB GM · 1R/1W"]
    GM -->|完成 ACK| MMU
    GM <--> NET["Merlin / Ramulator2"]
```

### 映射和有界实现

- **逻辑命名。** 按 producer、output、worker 和请求代号命名对象。运行中以本地 handle 和 generation 引用。保留原 view 的 shape、stride、元素宽度和逻辑 HBM 地址。先把合法 view 映到 packed 对象中的逻辑字节偏移，再按页号查物理段。跨 worker 不能解引用另一核的 handle。
- **段表。** 首版每页 4 KiB，位图覆盖每核全部 512 帧。每个活动 handle 最多 8 段，每段保存逻辑首页、物理首页、页数。扫描位图时合并相邻空页。分配器首遍找单段，次遍优先取最长可用段，平局取低地址。可边扫描边保留最长的 8 个候选段。初始按每 cycle 处理一个游程计费，记录跨字拼接和候选寄存器更新。逻辑页角度顺序填入段表，物理页无需相邻。首版整页单一所有者，小输出按实际字节数报告向上取整损失。
- **翻译和拆分。** 段缓存按 handle、代号和逻辑范围命中。返回 worker GM base 加物理偏移，跨非连续段必须重新翻译。请求在有效字节末尾、GM 请求上限和 HBM 物理页映射边界拆分。读结果按逻辑偏移拼接，父请求等所有子 ACK 才完成。相邻物理段可少查表，端口逐笔收费。异步 SFU 的 `localScoreAddr`、`localPackedPAddr` 和 TE 的 base+offset 都需要在实际访问点接入。要求连续访问的客户端通过同一接口申请连续段，并持有 grant 至访问结束。分配失败时记录约束并走已有回退路径。[真实 gather/scatter 与 DMA 分页](../src/sst/elements/golem/hybrid/networkMemory.h) · [SFU 本地读写](../src/sst/elements/golem/sfu/sfu.cc)
- **分配提交。** 将同一生产任务的必需输出、不可重建输入及最少排空资源作一次准入。先试算，成功后逐项写表，最后才发布 grant。同核分配串行提交，回收与写表仲裁。无需搬移活页。空间不足、段数超限、handle 表满分别返回原因。若对象可回写，在生产前选好 HBM 路径，producer 写 ACK 后全体 readers 才能从 HBM 读取。已有唯一副本的脏对象只在真实回写 ACK 后切换位置。强制本地对象的最小工作集在构图时检查，超过容量时改用已有完整 tile 分解或既有 HBM 算子路径。
- **控制成本。** 下表为第一版的可扫参数，所有端口均在 SST 内仲裁。即使 C++ 可立即算出答案，也要按访问过的字、扫描出的游程和表项推进时钟。空闲控制器可以按事件唤醒。

| 结构 | 初始配置（每 worker） | 周期模型或成本 |
|---|---|---|
| 自由位图 / 帧状态 | 512 bit 位图，512 × 16 B，含归属、代号、状态、pin 和 reader 计数 | 每 cycle 扫一个 64-bit 字，游程选择、跨字拼接及冲突重试另计。状态表 1R/1W，同帧更新串行 |
| 活动对象 / 段表 | 64 × 32 B 目录，64 × 8 × 4 B | 每 cycle 检查一个段，命中缓存暂设 1 cycle。miss 加入实际查表队列。目录与段表各 1R/1W，grant 按实际写入帧数计费 |
| 段缓存、控制队列 | 4 × 16 B 缓存，16 × 16 B 完成 FIFO，8 × 32 B 命令 FIFO | 回收前端每 cycle 最多取 2 条通知，展开页范围后受状态表端口限制。完成队列满时由上游持有通知，禁止丢弃 |
| 事务暂存 | 分配 1 个、范围更新 2 个、分片请求描述符暂定 16 个 | 暂存只保留索引、计数及小型候选段列表。父请求限制在已有消费端缓冲能承载的长度，数据重排占用原读写目的缓冲或分片顺序发射 |

上表已定宽阵列合计 **12,928 B/worker**（64 + 8192 + 2048 + 2048 + 64 + 256 + 256），16 核为 206,848 B。另列事务暂存、仲裁和比较器、credit 线路、reader 描述流缓冲的位数及访问频率后才能评估总成本。控制元数据阵列和 DMA 状态寄存器独立于数据 SRAM，单列容量、面积和访问时序。各正式对照组均提供完整的 2 MiB 物理数据容量。历史 8,480 B 估算仅含另一版回收模型。RTL 决策依据为峰值吞吐、综合面积、目标时钟和访问能耗，本稿数值为架构假设。

控制器按 1 GHz 工作。每个时钟边沿先接收上一周期应答，再按队列额度仲裁本周期可用表端口，状态修改在周期末提交，下一周期可见。回收与需求访问共享状态端口，以轮转保证两类在持续争用时都能前进，预取只拿剩余额度。队列化的 ACK 有独立于新分配入口的接收额度。发射子请求前预留返回项，无法保留返回项就反压发射。这样即使新分配全部暂停，旧事务也能完成释放。

### 请求协议与释放条件

| 事件 | 发起 → 接收 | 状态和可见性 |
|---|---|---|
| Reserve / Grant | 调度器 ↔ 管理器 | 记录长度、所需权限、reader 范围及持久化需求。分配后为 RESERVED，grant 只允许指定 producer 填充 |
| Fill / Publish | producer 或 DMA → 管理器 | FILLING 时跟踪覆盖范围，首版以完整对象写 ACK 发布 READY。分带融合为每条带独立命名，尾页只发布有效字节 |
| Acquire / AccessDone | TE、SFU、DMA ↔ 管理器 | 将 admission 与 pin 登记作为一次操作，含已接纳但尚在 GM 队列中的请求。对 DMA 源/目的从提交保护到最终 callback，对远端读取保护至使用源内容的最终确认 |
| CloseRange | reader → 管理器 | 每个计划 reader 对指定页范围最多关闭一次，只有该 reader 已承诺不再发起新访问后才可关闭。首版取 task 完成，后续用 TE 最后一次有确认的 operand capture、SFU 行带读完等可验证事件提前关闭 |
| Retire / Free | 管理器内部 | 全部逻辑 reader 关闭、生产写入完成、所有读写及 DMA pin 归零、持久化义务完成，才进入 RETIRING。先使旧翻译失效，再将页写回自由位图。最后一页释放后才归还 handle |

reader 由带版本的 DAG 旁表随生产或消费描述符流入，描述符读取、传输和展开按条目收费，片上只保存活动计数和有界完成游标。每条 credit 带任务、输出槽、generation、范围和序号。硬件以每个来源有序握手及活动事务槽去重，部分消费后停在该范围的游标。全量 reader 集可以在离线审计器保存。范围信息缺失、别名未证实或计数位宽不足的对象使用保守整对象 fence 或在分配前回退。在首笔写入前按页登记所有计划 reader，允许请求的字节范围必须包含于已发布区域。跨两页的 reader 分别登记。部分回收时段表保留原逻辑页号，旧映射由帧状态阻断。段缓存命中也检查帧归属及状态，回收中的页拒绝新读。generation 回绕前排空相关事务并失效缓存。迟到、重复或失败 ACK 必须按原事务核销，失败写入使整次发布失效，等待在途数据落定后重试或终止该任务。

**并发示例。** 一个 score 条带被 TE 和 SFU 各读一次，TE 先完成，SFU 的请求已接纳但还在等待 GM 读端口。此时即使收到了 TE 的 CloseRange，也必须保留该页。SFU 的读 ACK 和 CloseRange 均到齐后才可给下一代对象使用。P 和 scale 即便由同一个 softmax 产生，也各有 reader 计数。跨任务编号顺序不能替代这两个条件。[并发 Attention 依赖回归](../experiment/tests/test_attention_concurrent.py)

## 3. 空间怎样转换为 Prefill 收益

### 前端与内存管理器共享当前和下一阶段的执行信息

前端指 Python planner 和运行时的 Hybrid manager。前者在宿主机生成 DAG，后者是 `hybrid.Driver` 内的 C++ 控制运行时，跟踪任务就绪和完成并通过模拟 NoC 派发任务。启用 RISC-V guest 时，guest 提交请求后仍由该运行时派发内部任务。 `golem.LTCMManager` 则是每个 worker 的硬件时序子组件，维护块位图、段表、翻译队列和回收状态。[Hybrid driver](../src/sst/elements/golem/hybrid/hybridRuntime.cc) · [LTCMManager](../src/sst/elements/golem/ltcm/ltcmManager.h)

planner 将已有 DAG 中的算子描述扩展为融合组和条带描述。每组记录逻辑对象大小、生产者、reader 的字节范围、执行位置、可预取的 HBM 来源、回退路径以及消费者最低工作区。描述符可随任务传输，片上仅缓存当前组和一个直接后继组的有界窗口。阶段指可重叠执行的一组 tile，例如 Gate/Up、SwiGLU 和 Down 的相邻条带。Prefill 和 Decode 的切换继续采用现有 token、KV 提交和排空边界。

| 信息来源 | 运行时行动 |
|---|---|
| manager 发出当前组和直接后继组的版本化描述，附各任务已满足的依赖和拥有该组的 worker | LTCMManager 按当前空闲页、句柄和工作区需求返回 grant、可重试原因或回退条件。候选作废时关闭尚未发射的预取并收回暂留。已发传输等 ACK 后排空 |
| 当前组的生产者获得输出 grant，前端已确定消费者的最低工作集 | 一次事务评估当前融合所需的输出、消费者的排空额度与当前在途 DMA。优先保留会减少关键路径 HBM 往返的对象。进展额度按已接纳事务计算，覆盖剩余资源的计数，所有物理帧仍可用于任一对象 |
| TE/SFU 消费者关闭某个字节范围，GM/DMA 返回访问 ACK | 前端推进依赖，内存控制器在该范围无逻辑 reader 且无物理 pin 后归还帧。未来组需要同一对象时保持相应 reader 计数。运行时改派或取消必须先走版本切换及排空协议 |
| 下一组等待的权重或已提交 KV 有合法 HBM backing，manager 给出预计需求周期 | 依据实测近期传输时间、可用页和 DMA/NoC 压力选择预取。只有对应条带已发布才推进本地依赖。若需求先到，合并并提级既有传输 |

申请失败时，区分目录余量、物理页余量、段数和队列反压。当可验证的消费者已接纳且接近释放时，用有界重试保住融合组。没有可见释放机会或等待会阻断组进展时，在生产前确定 HBM 回退，并把决定反馈给下一组。S1024 的第一组带宽固定对照单独启用这个窗口，仅改变 Gate/Up → SwiGLU 的前置准入。随后加入范围释放与限量预取，每次用相同任务图对比新增的本地交接、HBM 读写、TTFT 和 TU 等待。记录预取/回退按组的原因，以及下一阶段候选在首次需求前的剩余 cycles。

S1024 的 Gate/Up 配对准入和有界重试已做同库对照，结果见 [Gate/Up → SwiGLU 动态 LTCM 准入对照](LTCM_FFN_FRONTEND_EVALUATION_ZH.md)。

### 以融合边为单位保留数据

对象目录、逐任务准入和调度时间线、跨 KV tile 输出的参数扫描见 [LTCM 准入时间线实验](LTCM_ADMISSION_TIMELINE_EVALUATION_ZH.md)。

当前 LTCM 性能对照使用纯 Prefill（`--decode 0`），以首 token 完成、Prefill TU 利用率和 HBM 流量为主要边界。期末 LTCM 排空周期单列。[纯 Prefill 对照](LTCM_PREFILL_ONLY_EVALUATION_ZH.md)

#### 当前改版 · 按消费链准入

RMSNorm 整组和 Attention 交接策略已完成六组纯 Prefill 对照。实现使用动态试算承诺，并让同组 Q/K/V 顺序复用已取得的实际工作区。实测结果及边界见 [按消费链准入的同构建实验](LTCM_PREFILL_ONLY_EVALUATION_ZH.md#按消费链准入的同构建实验)。

将固定的 24 / 16 项目录余量及 160 / 16 页余量替换为**可选对象的实际需求 + 能让已接纳工作继续推进的资源**。页和目录项从每个 worker 的全量 LTCM 统一分配，控制器按真实工作区描述符和 DMA 状态计算是否可接纳。引入消费组的整组决定。同一组如果只驻留一半会触发串行的本地与 HBM 混合读，就先判断整组能否驻留。S1024 已观测到每核第二层 RMSNorm 恰好只驻留一半，Q、K、V 共重复读取 6 MiB 且 A 装载时间上升。只偏向 Attention `.out` 的对照又增加了 score 和 PV 的 HBM 往返。[纯 Prefill 归因](LTCM_PREFILL_ONLY_EVALUATION_ZH.md#s1024-驻留收益与阻塞点)

| 落点 | 提供的数据和动作 |
|---|---|
| `experiment/dataflow_plan.py` | 在现有逻辑对象及 reader 旁表中补充消费组、成员、同核消费者与边界，以及可用的 HBM 回退。RMSNorm 组从实际 Q/K/V 的输入视图反向求覆盖，按 worker 和共同输入行段组合。边界 tile 按实际长度计算，重复 reader 去重 |
| `hybrid/hybridRuntime.cc` | 从同一套实际工作区请求生成 A/B/C、cohort 和 SFU scratch 的长度与段限制。结合 DAG 剩余依赖、队列和句柄标记当前和下一个需要推进的消费者。向控制器提交组申请、必须工作区和已知的排空动作 |
| `golem.LTCMManager` | 每 worker 用同一目录和位图检查已占用、试分配和可推进的最小工作集。唯一的准入提交点同时更新页、目录项、句柄代号和队列。试分配、仲裁和表更新按访问及扫描量计 cycles，失败时释放事务暂存 |
| `hybrid/networkMemory.h` | 将真实 demand、投机预取、在途落地和最终 ACK 分开登记。按当前申请发放 landing。普通需求可用一笔 4 KiB landing 逐段排空，额外并发根据当时能给出的页和目录项发放 |

**最小进展条件。** 选择可以释放对象或推进 DAG 的一项必需工作，按它的实际对象向量确认工作区。已有 grant 的工作区计入当前占用，未取得的部分进入试分配。主通道与 Softmax 能重叠时，若组合工作区不足，继续让已有通道推进并按任务依赖安排另一通道。cohort 需要成员都取得必需 grant 才算可推进，部分成功的申请在提交前撤销。预留一个可反复利用的 DMA demand landing 的逻辑容量。已有落地能独立完成、归还后可发下一段时，可作为这次进展依据。等待消费者才能归还的对象仅在消费者可执行时才可用于此判断。优先处理真实完成、目录回收、必需工作区及 demand DMA，必需请求同级按年龄仲裁。关闭项在真实 free 前计入已占用。

控制器先比较空闲目录项与候选、尚缺工作区、DMA 落地的项数之和，再比较空闲页与三者的页数之和。每个对象独立向上取整到 4 KiB。两个数量检查都通过后，在位图的试算副本上验证候选和必需请求可以同时按段限制放入。只提交候选映射，为推进动作保留逻辑承诺。之后的可选申请和投机预取复用同一检查，必须保住已经承诺的工作区与 DMA 进展机会。在途 DMA 的回收只能计入后续推进步骤，以实际 free 作为下一步发射条件。

Hybrid 在替换推进动作前，先验证前驱链和 cohort 的必需申请能推进，再交控制器验证新版的工作区和 DMA 请求。有限的试算窗口内无法确认时，可选组走 HBM。每个 worker 只记录当前消费组和下一个需要推进的必需工作区，复用对象旁表、ready 计数和现有分配事务暂存。RMSNorm 专项首先验证 Q/K/V 可逐个执行。任一投影拿到实际 grant 后，用 grant 替换对应承诺。上一投影的工作区安全回收后，下一投影从全局 SRAM 申请同等量级的资源。试算按三者中最大的实际工作区验证，阶段切换需要在真实位图上重新核对。

**明确的接纳和拒绝行为。**

1. 接到候选时先检查它的依赖和必要工作区，然后在同一事务内试放完整消费组，并验证工作区与 DMA 的进展条件。返回成功后，给每个成员分配句柄。成员各自的写 ACK 到达后才对 reader 可见，DAG 仍按真实生产进度放行。
2. 本次组申请失败时先区分控制器忙、硬目录满、物理页不足、段数不足和进展条件不满足。分配器忙由 grant/完成事件唤醒。可选组在首块派发前就确定走 HBM，首轮可选驻留的额外等待窗口为 0 cycles。单独记录拒绝原因和被迫走 HBM 的逻辑组。必需工作区排队并由相应 free 和 ACK 唤醒。
3. 若压力来自已有 KV 本地副本，优先取消未发射的预取，可关闭 HBM 已提交、无在途访问且无活动使用者的干净 KV 副本。试算以实际回收后的页和项为准。驻留组发布后一直保留到最后 reader 和物理访问 ACK 完成。用于试算的工作区和 DMA 数量随任务推进重新计算。

**S1024 的具体判定。** 现有第二层每 worker 的 16 块 RMSNorm 输出各 16 KiB，整组需 16 项和 64 页。原轨迹中，每个 worker 首块申请前占 33 项、99 页，且无在途 DMA landing。Q/K/V 的工作区取归档最大者，A 64 页、B 8 页、C 16 页及 cohort 8 页，对应 4 项、96 页。再计可逐段排空的一笔 DMA landing，合计 `33 + 16 + 4 + 1 = 54/64 项` 与 `99 + 64 + 96 + 1 = 260/512 页`。这 16 个快照均满足数量约束，实际试分配还需要检查连续段和控制器时序。这里验证的是组准入的容量条件，性能验收取真实 SST 的消费者等待和 TTFT。[准入轨迹](../experiment/results/ltcm_prefill_only_20261127/s1024-headroom/trace.csv.admission.csv) · [工作区请求生成](../src/sst/elements/golem/hybrid/hybridRuntime.cc) · [DMA 生命周期](../src/sst/elements/golem/hybrid/networkMemory.h)

**Attention 按即将消费的边竞争。** 将 QK score→Softmax、P→PV、PV→当前累加、`.out`→下一 KV tile 放进同一套逻辑。先按下一消费者的其它依赖是否就绪排序，再按可避免的 HBM 往返与重复读取字节排序，最后按等待年龄打破并列。P 和 scale 各自使用真实 reader 和发布 ACK。接纳下一 tile 的 `.out` 前，试算本 tile 当前可推进交接的对象需求。当前 Softmax 或 PV 只差相应的输入且该输入正在生产或就绪时，其交接先获得准入机会。这样可以在发出决定前观察到不同融合边对目录和页的争用。

**实施与验收。** 第一组仅对 RMSNorm→Q/K/V 开启整组准入与所需进展检查，在 S1024 对比同一构建的固定布局和动态 16 项零重试。先用真实 GM/DMA 微测覆盖 64 项临界、空闲页碎片、延迟 ACK、等待中的 cohort、一个 landing 排空跨页任务，以及整组拒绝后 HBM 回退。端到端记录每核 RMSNorm 的本地发布、Q/K/V 的激活 HBM 字节、输入 A 装载中位数、第二层首 QK、TTFT、期末排空、TU 利用率和最慢 worker。以逐位输出、精确 KV、架构审计和最终无未归还句柄为功能验收。以 TTFT 较动态对照下降、A 装载改善作为第一组的性能验收，固定布局 TTFT 10,213,672 cycles 为整套方案的性能基准。第二组启用 Attention 的交接仲裁，逐项记录 score、P/scale、PV、`.out` 的回退和 HBM 往返，带上 S512 复核。所有对照使用 `--decode 0`，并单独记录工作区与 demand DMA 的等待及 LM head 输出写回长尾。

#### 下一轮 · 统一准入与 DMA 进展

已实现统一准入、Attention 与 FFN 消费链，并完成 S512、S1024 的纯 Prefill 对照和单槽 LM head 权重预取实验。S1024 的统一准入还增加了 Down 混合来源读取的同构建对照。[实验结果与复现](LTCM_PREFILL_ONLY_EVALUATION_ZH.md#统一准入消费链与-lm-head-权重预取)

S1024 的 RMSNorm 整组驻留对照记录了 17,049 次任务目录拒绝，其中 17 次的本次申请本身超过实际剩余目录项。叠加 Attention 仲裁的对照记录了 21,502 次任务目录拒绝，其中 12 次超过实际剩余目录项，另有 9,427 次 KV 本地副本申请遇到 24 项余量门槛。这些统计包含重试，已从任务申请轨迹中按当前占用和本次申请项数重算。两种策略还分别记录了 1,471,986 和 1,486,605 个 DMA 目录等待 core-cycles。下一轮统一处理普通输出、KV、副本预取和必需工作区的进展约束。全量 512 页和 64 项按请求动态分配。[整组驻留申请轨迹](../experiment/results/ltcm_consumer_admission_eval_20261127/s1024-projection/trace.csv.admission.csv) · [Attention 仲裁申请轨迹](../experiment/results/ltcm_consumer_admission_eval_20261127/s1024-consumer/trace.csv.admission.csv) · [DMA 等待及实验结果](LTCM_PREFILL_ONLY_EVALUATION_ZH.md#按消费链准入的同构建实验)

**第一步 · 用实际在途需求替换各路径的固定余量。** 在 `HybridRuntime` 沿用 DAG 的 reader、ready 和 cohort，生成当前或下一项可推进必需任务的实际工作区请求。由 `NetworkMemory` 提供队头 demand DMA 的未发片段、已经取得 landing 的在途片段、待归还的对象，以及推测性预取的对应状态。LTCMManager 在统一事务里做如下判断，目录项、页数和段限制需同时满足。

```text
实占资源 + 本次申请 + 尚缺工作区 + 尚缺 demand DMA 落地 ≤ 物理资源
```

工作区已取得 grant 的部分计入实占。本次申请直接兑现的承诺从对应的尚缺资源中扣除。DMA 的进展承诺根据实际可发的 demand 片段和当前发行窗口计算，受现有 16 笔上限约束。已取得 landing 且可以独立完成的传输可作为排空依据，关闭但未归还的页和目录项继续计入实占。即将推进的必需任务可能需要新 DMA、且当前无可完成的传输时，给它一笔 4 KiB 落地的最低进展保证。队头积压时按实际缺口为更多 demand 提供落地容量，避免把一笔最低保证变成长期发行深度。真实 free 与 ACK 唤醒等待请求，必需工作区和 demand DMA 优先参与仲裁，投机预取只用此次可支配的容量。能够完成并释放资源的前驱或 cohort 才能作为进展依据，试算与提交串行生效。[现有准入调用点](../src/sst/elements/golem/hybrid/hybridRuntime.cc#L1088) · [DMA 队列与落地](../src/sst/elements/golem/hybrid/networkMemory.h#L22) · [分配事务](../src/sst/elements/golem/ltcm/ltcmManager.cc#L17)

**第二步 · 把准入决定扩展到完整的近端消费链。** 首先启用 PV 与 `.old` → 当前 `.out` 的组合试算，覆盖原先仅偏向跨 tile `.out` 的竞争。优先满足仅剩这些数据就能启用的消费者，再比较这次驻留可省的写回、回读及阻塞时间。即将使用的 KV 本地副本一起评估，受首次需求期限约束。推测性 KV 预取最后获得空间。然后单独把同一检查应用到 FFN 的 Gate/Up → SwiGLU，保留两路输入的成组决策，并核对 Down 的 A 装载等待。RMSNorm 整组结果用于对照。生产前选定本地或 HBM 路径，真实写 ACK 建立可见性，最后 reader 和在途访问结束后归还。遇到容量压力，优先取消未发射的预取，或关闭有有效 HBM 副本且无 reader、无 pin 的干净 KV。对象的回收发生在实际 free 事件。[当前交接排序](../src/sst/elements/golem/hybrid/hybridRuntime.cc#L966) · [KV 申请与回收](../src/sst/elements/golem/hybrid/hybridRuntime.cc#L1412)

**第三步 · 单独验证工作集是否受流水窗口限制。** S1024 的 32 个 LM head 任务中，31 个任务各计算 `M=1, N=4096, K=2048` 的 GEMV，单条带顺序读取 16 MiB FP16 权重。任一 worker 同时用于权重的工作区只有 4 个 8 KiB 槽，按 K/N tile 滚动复用。算子任务的形状和同一时刻驻留的工作集大小是两个量。S512 的 Attention 仲裁组只有 22 次任务目录拒绝，平均页占用仍为 26.14%，据此单独检查可提前取到、且能覆盖真实等待的下一批权重。先保持 GEMV 描述符和计算 tile 的形状，用全局空闲页试验 0 或 1 个 8 KiB 权重 tile 提前暂存，并将落地 ACK、首次使用与复用槽的时间对齐。随后才比较增加流水深度、融合或调整 tile 粒度的收益。未用、迟到或挤占 demand 的预取按真实周期及字节计费。[GEMV 工作区配置](../src/sst/elements/golem/hybrid/hybridRuntime.cc#L770) · [流式槽位](../src/sst/elements/golem/hybrid/parallelNGemv.h#L119)

**验收顺序。** 先给 profiler 补齐目录硬满、工作区承诺、DMA 承诺、页数、段数和控制器忙的独立原因，并用真实空闲页、潜在可用候选和按时消费的字节对齐统计。对同一构建依次比较 S1024 的 RMSNorm 整组基线、统一准入、统一准入加 Attention 消费链、再加 FFN 消费链。随后在 S512 上确认较轻负载的行为。LM head 预取以选出的同一准入配置另做配对。全部运行使用 `--decode 0`，数值通过逐位输出与 exact KV，检查全部目录与页归还。性能验收要求 S1024 TTFT 低于动态基线，并有关键交接回退或输入等待的改善。同步检查 DMA 队头等待 P95、TU 利用率和 S512 的 TTFT，按配对数据评估负载间的取舍。S1024 的动态 TTFT 基线为 10,501,018 cycles，固定布局为 10,213,672 cycles。页占用和预取命中用于解释变化，验收关注真正减少的搬运和暴露等待。[同构建基线](LTCM_PREFILL_ONLY_EVALUATION_ZH.md#按消费链准入的同构建实验)

#### 既有对照 · 按未占用的 DMA 额度计算目录余量

目录准入同时统计当前占用和预留项。现行 `joint` 对通用可选输出要求申请后还要空出 24 项。DMA landing 在 `NetworkMemory` 每 worker 至多有 16 笔已接纳的传输，每笔在发出前为一个 HBM 页内的 span 取得一个目录项，数据复制完成或写 HBM ACK 后关闭。已经有 landing 的传输占用了目录项，也实现了这部分 DMA 进展空间。S1024 的跨 tile `.out` 目录拒绝样本中，DMA 占用中位数为 16 项，物理页占用中位数只有 116/512。[DMA 分配和完成路径](../src/sst/elements/golem/hybrid/networkMemory.h) · [拒绝时目录快照](LTCM_ADMISSION_TIMELINE_EVALUATION_ZH.md#目录拒绝时的实际占用)

首版仅调整跨 tile `.out` 可选驻留额度。Hybrid 提出工作区与输出申请，LTCMManager 在同一次准入检查中计算当前已占目录数 `used`，并数出处于生命周期内、拥有有效 landing、尚未关闭的 DMA 目录项 `dma_live`。按现有 24 项口径，实验将目录余量拆为 16 项 DMA 窗口与 8 项其他进展余量。两部分都是准入计数，所有对象继续使用每核同一个目录表和 512 页分配位图。

```text
DMA 需补的目录项 = max(0, 16 - dma_live)
可选驻留通过目录检查 = used + 本次目录需求 + DMA 需补的目录项 + 8 <= 64
```

例如，已用 43 项，其中 16 项属于还未关闭的 DMA landing。申请一个 `.out` 时，新检查为 `43 + 1 + 0 + 8 = 52`。同样占用 43 项、DMA 尚未取得任何 landing 时，检查变为 `43 + 1 + 16 + 8 = 68`。页余量与段数仍在同一分配事务中检查。DMA 完成后，已关闭但未回收的项继续计入 `used`。回收到账后，分配器才能把相应页与目录项给新请求。

| 归档运行 | 原跨 tile `.out` 目录拒绝次数 | 用同一快照重算可通过目录和页数门槛 |
|---|---:|---:|
| S512 动态 `joint` | 763 | 763 |
| S1024 动态 `joint` | 4,138 | 3,889 |

重算从 `trace.csv.admission.csv` 读取每次申请所需的目录项和页数，以 `max(0, DMA 项数 − 全部 closing 项数)` 作为未关闭 DMA 项数的保守下界，并保留原页余量。每条按原快照独立计算，计数未涵盖段布局检查和策略改变后的调度反馈。公式中的 8 项是基于现有准入规则拆出的实验初值，进展保证需要按实际任务和回收依赖验证。[S512 归档快照](../experiment/results/ltcm_timeline_20261127/s512-joint/trace.csv.admission.csv) · [S1024 归档快照](../experiment/results/ltcm_timeline_20261127/s1024-joint/trace.csv.admission.csv)

**工作区进展检查。** 现行纯工作区申请要求额外保留 16 项，此门槛下已有占用达到 48 项时，新增工作区至少要等一项回收。S1024 的 `joint` 轨迹重算中，3,889 个原拒绝样本里有 1,427 个在假定接受 `.out` 后达到或超过 48 项。按 S1024 原余量 16 的轨迹重算，1,355 个原拒绝中有 1,252 个可通过新门槛，且这些样本接受后均达到或超过 48 项。两组数据均使用未关闭 DMA 项数的保守下界。这是潜在的工作区门槛冲突，实际工作区等待须从并发任务轨迹测量。首版控制器应先处理就绪的必需工作区申请，可选输出与推测性 KV 预取随后参与仲裁。记录纯工作区按旧门槛拒绝、回收后重新准入及相关消费者等待。若等待集中在已有 DMA 占用导致的余量检查，再单独验证给必需工作区也按尚缺的 DMA 项计数。

**实施及对照。** LTCMManager 在 landing 成功分配和开始关闭时更新 `dma_live`，在同一个准入事务内读取计数。首轮对跨 tile `.out` 启用公式并采用零重试。先在 SST 验证 DMA 多笔同周期完成、consumer 等工作区和跨阶段未排空三种进展情形。正式对照为 S1024 的固定布局、`joint`、16 项零重试和新公式，以及 S512 的固定布局、`joint`、20 项零重试和新公式。S1024 当前最快动态对照为 10,653,907 TTFT cycles、11,814,154 完整请求 cycles。S512 的 20 项对照为 5,201,882 TTFT cycles、6,330,253 完整请求 cycles。记录目录拒绝时的 DMA 在途和已关闭条目、队头等待 landing 的 cycles、必需工作区等待及 PV/score/P/scale 的回退。端到端评估以 TTFT、完整请求 cycles、TU 利用率和逐位/精确 KV 校验为准。[同构建基线](LTCM_ADMISSION_TIMELINE_EVALUATION_ZH.md#端到端扫描结果)

若 DMA 额度调整后，PV、score 或 Softmax 仍频繁让位，第二轮用实际工作区承诺替换 8 项余量。派发前按 worker 记账，已分配工作区通过 `used` 体现，只为尚缺且让当前任务链可以完成的必需申请登记额度。必需申请可以使用其登记额度，推测性 KV 预取和可选输出只使用还可支配的页与目录项。planner 提供下一消费者及其他依赖，Hybrid manager 先服务能推进就绪消费者的融合边。第一次申请失败且 DMA/allocator 的真实回收通知能够带来所缺项时，再单独评估事件驱动的再检查和等待成本。

S512 和 S1024 的真实 SST 配对验证已完成。按 DMA 实际占用计算余量显著减少跨 tile `.out` 回退。S1024 的 score/PV 回退增加，S512 的 Decode logits 窗口拉长。两个形状的完整请求均慢于对应最快动态零重试对照。[实验结果](LTCM_DMA_CREDIT_EVALUATION_ZH.md)

优先在同核 Gate/Up → SwiGLU 做增量实验。默认调度已经实现部分分块驻留。planner 为每条可融合边给出所需输入、输出、下一消费者和可回退的 HBM 位置。生产前成组申请两路输入交接所需空间及输出进展额度。生产者写 ACK 后，消费者用同一个 handle 读数据，记录新增本地交接字节、实际少掉的 HBM 写/读和最晚消费者的启动时间。若任一路只能落 HBM，允许混合输入并按实际传输计费。

第二组覆盖 Attention 的跨 KV tile 输出状态与 QK → Softmax → PV 交接。在线 softmax 的行状态、KV tile 顺序、因果 mask、跨 lane 的完整 reader 集合参与正确性验收。对 SwiGLU → Down 的分段消费另立实验，保持每个输出的 K 累加顺序和 FP32 carry，计入 carry drain/restore、A 重载和跨核传输。[FFN 与 Attention 当前策略](../experiment/architecture.py) · [历史流水实验](../README.md)

#### 既有对照 · Attention 驻留优先级

用 S1024 的 `fixed` 和 `joint` 同库对照筛选候选。将 `residency.bin` 的逻辑输出、`ltcm_objects.bin` 的真实 reader 列表、`manifest.json` 的张量范围和 `resident_observed.bin` 的写 ACK 发布逐一匹配。仅计固定组实际本地发布、动态组回退 HBM 的完整 Attention 输出。等待时间取动态组生产者的 manager 完成至首个消费者提交，使用 `trace.csv` 的 cycle 字段。[S1024 原始运行目录](../experiment/results/ltcm_frontend_20261125)

| 候选交接 | 回退对象数 | 对应 HBM 写入 B | 第 1 / 2 层消费者提交间隔中位数（cycles） |
|---|---:|---:|---:|
| 在线输出 `.out` → 同一个 query 的下一 KV tile 的 `.old` | 4,138 | 33,898,496 | 3,554 / 4,066 |
| QK score → Softmax | 1,508 | 24,707,072 | 无回退 / 607 |
| Softmax P → PV | 1,470 | 12,042,240 | 89 / 92 |
| Softmax scale → 旧输出缩放 | 1,470 | 12,042,240 | 1,559 / 1,560 |

跨 tile 的 `.out` 和 score 合计对应 58,605,568 B，占 Attention 核心新增 HBM 写入的 61.3%。在已有 `joint` 轨迹上，将两类候选从生产者提交到末个 reader 的 manager 完成做区间叠加，计入原本已驻留和已回退的候选。单核每层的峰值为跨 tile `.out` 2 个目录项 / 4 页，score 2 项 / 8 页，两类合计 4 项 / 12 页。该估算使用旧的调度时间，省略提交前分配和完成后的逐页回收，也未计同时争用的其他用途。这些数字用于选择合适的实验粒度。

1. **首先验证跨 tile `.out`。** 从 DAG 的真实读者识别同核、同一 query、下一 KV tile 的缩放操作。拟在申请时将这类对象的目录余量从通用的 24 项降到 FFN 已使用的 16 项，页余量取现行值。准入失败并且分配器已有正在安全回收的对象时，测试最长 64 cycles 的重试。重试期间使用现有就绪队列继续排空其他可运行任务。超时按现行生产前 HBM 回退路径处理。已发布对象等完整 reader 关闭和真实访问 ACK 后释放。所有物理页由全局分配器按当时的空闲状态选择。
2. **单独验证 score，再组合两类交接。** 仅在有同核 Softmax reader 的 score 上测试同一套候选门槛。记录下一消费者未满足的依赖、从发布到首读的间隔和回收前的占用时间。组合版本按消费者的依赖进度与等待年龄仲裁，保留已接纳任务排空所需的页和目录余量。
3. **让 P 与 scale 分别做驻留决策。** P 经常较早被 PV 消费。全组无法准入时优先尝试 P，对 scale 独立判定驻留或 HBM 回退。两者各自以写入 ACK 建立可见性，消费者按各自 reader 集合关闭。条带释放另做消融。S256 的全局 worker 提前关闭虽然减少回退，TTFT 却多用 82,820 cycles，Attention 专项释放也应通过端到端对照。[S256 释放消融](LTCM_DYNAMIC_SRAM_EVALUATION_ZH.md#s256-策略消融)

固定布局、动态 `joint`、`.out` 放宽余量及有界重试已完成同构建对照。记录了任务和目录拒绝时间线、HBM 回读、TTFT 和 Prefill TU 利用率。新的按消费链准入以本节上方的实施与验收顺序为准。[历史目录余量与重试组](LTCM_ADMISSION_TIMELINE_EVALUATION_ZH.md) · [纯 Prefill 对照](LTCM_PREFILL_ONLY_EVALUATION_ZH.md)

### 预取按消费者期限准入

1. 硬件只接收有明确 reader 的下一个就绪前沿候选。优先尝试 FFN 权重的下一 tile，其次是已提交的本地 KV 副本。按对象、代号及字节范围合并重复请求。与现有 KV prefetch、B staging 和 width-2 权重共享共用唯一在途记录。
2. 以当前 cycle 加上剩余依赖的估计服务周期预测首次需求，用近期同类 DMA 提交至本地写 ACK 的观测估算到达周期。二者之差给出余量。能及时到达者按最近期限选择。已出现真实 demand 的请求立即提级，共享已有 DMA，不发第二次。提前太多的候选延期。离线未来 trace 只用于核对估计误差。
3. 按已接纳事务计算仍需的输出与排空字节，据此限制新预取。额度随事务完成归零，只约束准入数量，grant 从当时全核空闲帧中选址。预取初值为每核最多 1 个 4 KiB 在途块、lookahead 1 tile，试验 0/1/2。空间准入要求“扣除本次申请后仍能容纳已接纳任务的排空工作集”。GM 队列初始以 3/4 满停止、1/2 满恢复。DMA/NoC 拒收同样暂停。首版使用本核可见的 ACK、队列和重试。多核版本由 manager 轮转发放少量预取 credit，按控制消息延迟更新，成本单独消融。
4. 空间压力出现时，先取消未发射的预取，再淘汰有有效 HBM backing 且无 reader/pin 的干净副本。已发 DMA 的取消只撤销未来消费，目的页保留到最终 ACK。demand 晋升与取消对同一代串行。为回收通知、在途 ACK 和完成排空预留服务机会。阻塞的新申请只持有等待条目。经历有限次重试仍不能准入的可选驻留回退 HBM，淘汰后确有需求则记录重取。

### 多核负载均衡

第一步固定 worker 归属，只允许 manager 从本核已满足数据依赖的前沿里选择“输入可用、输出有 grant”的任务。优先解除最长等待消费者，时间相同用原任务顺序，等待年龄防饥饿。cohort 的试探附带事务号，暂留页计入已分配容量。任一成员拒收即撤销整组暂留，按年龄排队重试，全部应答后才提交，避免某个 worker 拿着输入等待伙伴持有的输出页。

第二步允许 planner 为独立的 N stripe、Norm/RoPE 工作给出少数合法 worker。manager 只在生产者派发前选择归属，以预计完成周期排序，即资源最早空闲时间加真实搬运、排队和算子服务估计。worker 通过有限频率的状态消息通告可承接页数和队首等待，过期信息只能触发试探，最终以本地 grant 为准。生产者及同核融合消费者一同绑定，绑定后更新 ready 队列、reader 路由和 cohort。已发布对象固定在原核。候选需要跨核输入时计入实际 DMA/NoC 及 HBM backing 成本。带状态的 Attention head、带 FP32 carry 的 K 链首版固定亲和性。在相同的全量分配策略下分别跑固定归属和可选归属，比较各层拖尾 worker、其等待原因和全请求终点。[现有映射与向量分派](../experiment/scheduling.py) · [cohort 通信及槽位](../src/sst/elements/golem/hybrid/weightShare.h)

SMOOTH §V-A–C 的参照点是块分配、位图、连续区间翻译缓存、buffer 的 end 信号和空闲带宽预加载。本方案为多核 Prefill 增加三项机制，以有真实 ACK 的多 reader 融合边确定何时能释放物理页，以消费者需要输入的期限决定优先为哪个对象分配，以跨核亲和性和实际传输代价决定这次驻留能否缩短最慢 worker 的路径。通过下面的逐项对照检验各自贡献。论文中的移动端模型和收益不充当本项目的性能基线。[Kim 等，SMOOTH，ISCA 2026，§V、Fig. 12](https://doi.org/10.1109/ISCA66397.2026.00057)

## 4. Profiler 的迭代与指标口径

已有 `events` 模式的 memory CSV、GM/DMA `ltcm_blocks.bin`、shadow byte generations、reader task fence 和原生 TU compute interval 可以继续使用。旧 CSV 的 `free_bytes` 是 2 MiB 减 resident tensor bytes，`reclaimable_bytes` 在旧接口中为 0。新增 schema 单独版本化。当前 shadow 审计覆盖 real、非 banked 的 1R/1W 端口，banked 或 token-only DMA 等路径须补齐 beat/pin 计数才能纳入相同口径。[现有 profiler 与字段定义](../scripts/ltcm_profile/README.md) · [请求和 TU 统计](../experiment/metrics.py)

| 迭代 | 采集点与指标 | 回答的问题 |
|---|---|---|
| P0 旧布局基线 | 在 producer-ready 时记录候选长度、旧地址规则给出的接受/拒绝原因、实际等待和 HBM 路径。保留旧口径标签，范围外的空闲量记为未知。全地址 shadow 重放单列为离线上界 | 选出真实发生过回写或等待的融合边。同一对象的重试合并计数 |
| P1 全量分配与实时利用率 | 从位图和对象表采集 Reserve、Grant、Publish、Free 及物理访问完成。每个状态变化点满足 **空闲帧 + 已认领帧 = 512**。以 2 MiB/worker 为分母，分别积分已认领页、为正在执行的工作服务的字节、已发布且仍有消费者的字节。单列提前预留但未写入、最后安全释放点之后仍占用的空间，以及按时、迟到和未被消费的预取 | 释放是否让后继更早取得空间，预取是否及时填入释放出的空间？同时看 demand 等待和峰值目录占用。以时间加权汇总所有核，16 核容量分母为 32 MiB。每个物理范围只计一次，pin 为已认领帧上的属性 |
| P1 碎片与控制成本 | 内部碎片取已分配页字节减有效申请长度。对部分页回收按仍保有页的有效长度计算。对每次请求，在整核位图记录总空闲 F、最长连续段 L 和向上取整后的需求 Q。分别统计 F < Q 的容量不足、L < Q ≤ F 时的多段成功/失败，以及段表或硬件队列耗尽。外部碎片取 1 − L/F，F=0 标记“无空闲”单列。记录各连续长度直方图、分配等待 P50/P95/max、查表命中/扫描周期、段数溢出、队列满、拆分次数、同页 pin 冲突 | 多段映射可以在 1 − L/F 仍然高时成功。实际判据为碎片所致回退/阻塞是否下降，节省的搬运能否覆盖控制开销 |
| P2 回收与预取 | 以 stable object/range ID 串起最后 reader 关闭、最后物理 ACK、安全可回收、实际 free、下一次复用。记录需求出现、prefetch 发射、落地 ACK、首次消费、取消和重取。按唯一有效字节将已发预取分为按时消费、迟到消费、终止前未消费，另列请求结束仍在途 | 回收滞后 = free − safe，余量 = demand − publish。仅在 operand 为最后未满足条件时，记暴露等待。预取准确率 = 消费过的预取字节 / 已完成预取字节，覆盖率 = 预取满足的唯一需求字节 / 可预取需求字节 |
| P3 融合与均衡 | 按层、算子边和 worker 记录候选交接字节、实际本地交接、经 HBM 的中间张量读写和 NoC 字节。记录 worker ready→grant→launch→reader finish、每核 compute busy、等待区间并集、每层 max/mean 忙时与最后完成相对中位核的拖尾 cycles | 哪条融合边缩短了消费者等待？最慢 worker 是否改变？只在同一层、同一组活跃 worker 比较拖尾，同时给全 16 核分布和无任务核数 |
| P3 请求结果 | TTFT 取 request_begin 至首 token 的 HBM 写 ACK 及 manager 完成，完整请求取 request_begin 至 request_end，包含 Decode 和最终 drain。TU 利用率 = 各 TU 真实计算忙 cycles 之和 / (阶段 cycles × workers × 64)，并列空间启动掩码与活跃峰值 | 能否用同一运行闭合 Prefill + Decode + drain？实际忙周期分子和分母各变化多少？|

拟新增按事件变化记录的版本化 trace 和默认常开的轻量累计器。关联键包括 request、phase、layer、worker、task、对象/代号、页范围、parent/subrequest ID、client、reason 与原始 tick。事件转换沿用 1 GHz、1000 SST ticks/cycle，端口区间保留亚周期精度。占用取相邻事件之间的面积，窗口首尾补齐。未观察到释放的对象标为截尾。按 worker 输出面积、计数、分位数和逐对象失败明细，另输出每层最晚完成任务的依赖链。多个阻塞原因可并存，关键链按最后解除的依赖计一次并标出并列原因。调度/资源区间重叠部分只取并集。全核等待累加用 core-cycles，不能直接折算成 TTFT。

详细 trace 开/关须对同一策略给出相同的任务/完成轨迹、周期和逐位结果。每个数据子请求与真实 GM 计数闭合，DMA landing/extraction 与 pin 闭合，所有 grant 与 retire 或显式保留的跨阶段对象闭合。以物理页和代号重放，逐字节验证初始化、归属、到达顺序及读出的版本。原有 `resident_observed.bin` 只供独立结果核对。

### 实时利用率与驻留基线

以下数值用已完成的纯 Prefill 实验重算。百分比以 16 个 worker 的 32 MiB 总容量和请求时长为分母，含末尾排空。已认领页和输出所占物理页来自分配器的 byte-cycles 计数。发布后驻留下界来自已有任务时间线，从生产者 worker 完成算到最后读者关闭。生产者实际写 ACK 可能更早，因此精确测量仍需要记录发布时刻和最后物理 ACK。

| 档位与策略 | 已认领页 | 输出所占物理页 | 发布后驻留下界 | TTFT cycles |
|---|---:|---:|---:|---:|
| S512 全图驻留 | 26.18% | 5.31% | 3.14% | 5,179,119 |
| S1024 全图驻留 | 50.47% | 31.50% | 29.50% | 9,959,757 |
| S1024 启动时预留 34 条输入链 | 77.52% | 60.45% | 30.76% | 10,012,841 |

S1024 启动预留让已认领页增加 27.05 个百分点，发布后驻留下界只增加 1.26 个百分点。受保护的生产者写回少 8.33 MiB，全图 HBM 写入仍增加 47.15 MiB。这组结果用来检验按消费窗口取得和释放空间的收益。[全图基线](../experiment/results/ltcm_prefill_pipeline_20261127/summary.json) · [同构建预留对照](../experiment/results/ltcm_required_residency_20261127/summary.json) · [时间线统计](../scripts/ltcm_profile/timeline.py)

完整输入的消费窗口联合准入已完成 S512 和 S1024 对照。S1024 的 34 个候选中有 2 个获准，S512 当前映射没有符合完整同核单读者条件的输入链。后续以全图驻留为动态基线，先验证各算子共用的 DMA 落地、回收和内存准入机制。[消费窗口实验](LTCM_PREFILL_ONLY_EVALUATION_ZH.md#prefill-消费窗口联合准入)

### 全图交接的消费者工作区保护

Planner 记录跨核数据的生产者和各 worker 的读者。Prefill Driver 在准入时依据这些依赖和当前任务进度计算工作区需求，LTCMPageManager 按实时页、连续段和目录项判断能否同时容纳新副本与后续需求。试验把可能跨越双端 FFN 接力窗口的副本留在 HBM，并在 Attention 的通用副本申请中预检近邻同核状态。FFN 接力和 Attention 内部状态各自在实际申请时取得句柄。

S512 的 FFN 片上接力从 0 组回到 12 组，原全图交接的 TTFT 从 5,157,363 降至 5,056,692 cycles，接力对照为 4,956,236 cycles。S1024 的目录拒绝减少，TTFT 相对原全图交接增加 17,643 cycles。原全图策略的 S1024 RoPE Q 副本占用约 1.52 亿目录项周期，其中 93.1% 在首个读者派发前。后续全图实验优先验证按消费者进度决定跨核副本落地的时机。[完整对照与限制](../experiment/results/ltcm_prefill_commitments_20261128/REPORT_ZH.md)

### 全图副本按消费者进度落地

近端且准入通过的输出沿用片上直传。远期输出先写 HBM，Prefill Driver 在目的 worker 存在至多一项未完成依赖的读者时尝试低优先级 DMA 落地。消费者可在副本发布前读 HBM。落地经过实际写 ACK，完整读者集合结束后释放。

试验在 S512 把 TTFT 从 5,056,692 降至 4,919,309 cycles，在 S1024 从 10,001,622 增至 10,051,807 cycles。S1024 的 RoPE Q 单副本平均目录生命周期缩短，但准入更多副本，名义占用总量几乎相同。下一轮按预计需求时间和复用收益共同约束准入，优先校准 DMA 与读者的时间差。[试验报告](../experiment/results/ltcm_prefill_delayed_20261129/REPORT_ZH.md)

### DMA 落地页复用与统一准入的原计划

当前 DMA 每发出一个页内片段，就从 LTCM 申请一项对象目录和相应物理页。数据搬运结束后关闭句柄，由分配器归还该页。全图驻留对照中，S512 和 S1024 分别累计约 437 万和 566 万个因分配器忙而无法发出 DMA 的 worker-cycles。这个统计包含需求和预取，也包含不同 worker 同时等待的周期。S1024 的 172 次工作区硬目录拒绝涉及 60 个任务，拒绝当时均有 16 个 DMA 目录项。将原快照的 DMA 目录占用从 16 项按 8 项重算，这 172 次都能通过目录数量检查。这项估算衡量目录压力，实际收益还取决于页何时可复用或归还，以及首 token 的依赖时序。[基线统计](../experiment/results/ltcm_consumer_windows_20261128/summary.json) · [S1024 准入轨迹](../experiment/results/ltcm_consumer_windows_20261128/s1024-control/trace.csv.admission.csv) · [现有 DMA 路径](../src/sst/elements/golem/hybrid/networkMemory.h)

1. **先验证 DMA 落地页复用。** 从每个 worker 的统一页池按需逐页申请，首轮每页使用一个目录项，并独立维护在途状态和传输代号。读方向等本地抽取 ACK，写方向等 HBM 写 ACK。该页的物理访问结束后，可立即交给下一笔 DMA。有排队的必需工作区需要空间，或当前没有后继搬运时，该页可单独归还统一池。保持 2 MiB、64 个目录项、现有读写端口和最多 16 笔在途 DMA。统计复用了多少页、减少了多少分配扫描，以及落地页空闲时占用了多少 byte-cycles。后续目录压缩方案须支持各物理页独立解绑和回收。
2. **再验证统一的回收和准入顺序。** 按最后读者和最后物理 ACK 确定安全释放点，以页或目录项的实际释放事件唤醒等待者。对必需工作区和 demand DMA 采用有界公平仲裁，可选驻留与预取使用余量。先测 DMA 复用单独的收益，再加入这套仲裁，检查粒度、目录和实际可用页限制。当前物理回收按每 worker 每 cycle 一页建模，首轮在现有回收带宽下测量释放滞后、再次分配和下游就绪周期。
3. **全图验收。** 先用现有 SST 微测覆盖目录满、跨页片段、延迟 ACK、槽位复用和完全排空，再用同一构建批跑 S512 与 S1024 的纯 Prefill。比较分配器忙导致的 DMA 等待、最后安全释放到再次复用的周期、有效驻留 byte-cycles、按时预取字节、HBM 读写和 TTFT。报告等待对首 token 的实际影响，逐位核对张量与 KV，并审计全部页及目录归还。复用程序和 oracle，最多两组并发，保留轻量统计与必要的诊断轨迹。

### TU 的 B 操作数双缓冲试验

现有 GEMM 在 LTCM 预取 B。对启用两波 scatter 的任务，TU 侧向整组阵列广播 B。状态机等上一块的两波 MAC 完成后，才对各 TU 的唯一 B 存储写入下一块。A scatter 等 B 写入确认后发出。独立 SST 试验在每个 TU 给 B 增加一套存储，让下一块 B 在上一块 MAC 期间装入另一套存储。A 仍用单套存储，每波等自身上一块 MAC 完成且新 B 写入确认后，才覆盖 A 并启动。K 累加顺序由原状态机维持。 [关键路径实测](../experiment/results/prefill_latency_sram_20261129/REPORT_ZH.md) · [现有 GEMM 状态机](../src/sst/elements/golem/attention/reuseWindowGemm.h#L427)

这项试验用于度量 TU 装填重叠的潜在收益，采用隔离构建。配对运行 S512 和 S1024 纯 Prefill，同一构建用开关选择一套或两套 B 存储，固定任务图、数值、TU 数、命令端口及带宽、LTCM 2 MiB、NoC 和 HBM 配置。记录 B 装填与 MAC 重叠周期、关键路径供数等待、TU 忙占比、TTFT、LTCM 占用及 HBM 流量。分别核对张量逐位一致、KV 精确和架构审计。模型假设两套 B 存储可并行读写，物理面积、能耗和时钟需另行评估。此项保留为诊断性试验，正式架构采用现有单 bank。

同库隔离回放将 S512 的 TTFT 从 4,874,212 降至 4,737,631 cycles（2.80%），S1024 从 10,095,597 降至 10,065,332 cycles（0.30%）。B 广播耗时相同，部分时间与旧 MAC 重叠。S1024 仍暴露较多 B 到达前的等待。两种长度均通过张量逐位一致、KV 精确和架构审计。 [试验报告](../experiment/results/tu_b_pingpong_20261129/REPORT_ZH.md)

## 5. 全量分配的实施顺序与验收

| 阶段 | 主要落点 | 阶段交付与进入下一阶段的条件 |
|---|---|---|
| 0 · 基线与访问审计 | `dataflow_plan.py`、`scripts/ltcm_profile`、driver、GM/TE/SFU | 复现原固定布局及已有 credit 回收。列出所有直接生成 GM 地址的调用点、末尾 DMA 标志访问和对地址 0 的隐式判断，为每个调用点确定句柄或控制寄存器接口。冻结同库基线 |
| 1 · 全地址分配器 | `ltcm/` 管理器/API、`hybridRuntime.cc`、`elements.cpp`、`build.py` 和两种 SST 配置 | 组件复位后 512 帧全部空闲。从第一页申请到最后一页，写读首尾字节，再用不同对象类型重用同一帧。覆盖空间耗尽、段表满、部分申请撤销和代号切换，记录 grant 的周期 |
| 2 · 全客户端接入 | `ResidentTensor`、`NetworkMemory`、cohort、TE/SFU 操作数、GM 控制寄存器 | 接通全部第 1 节访问方，按端口日志逐笔核对有效 grant 和 pin。首个动态端到端版本同时启用全 2 MiB 与全部客户端。用 DMA 完成通知与最后一页数据写读并发的用例检查尾页完整性，验证访问页 0、跨段读写以及 Prefill→Decode 排空 |
| 3 · 前端协同与融合释放 | planner、FFN/Attention 描述符、cohort、prefill 调度 | 先在 S1024 启用当前和下一融合组的描述与联合准入。依次比较默认准入、有界重试、task fence 与 CloseRange。覆盖乱序、重复通知和未完 DMA。按融合边验证数据直接交接、回写变化与读出版本。保留完整 K 顺序、FP16 舍入点、exact KV 与 token 边界 |
| 4 · 下一阶段预取与调度 | 本地准入、manager 的就绪队列及 credit，扩展 P2/P3 | 使用下一组的真实依赖进度决定预取。独立比较下一阶段窗口、预取、范围释放和 worker 选择。造成 demand 延迟的预取按任务列出。高水位、单核慢 ACK、所有核争同一 HBM 节点及 FIFO 饱和时仍可排空 |
| 5 · 硬件取舍 | 扩展 `audit_architecture.py`、`metrics.py` 和实验报告 | 以 2 MiB/worker 固定数据容量发布性能对照，单列新增控制硬件的成本，给出控制 RAM 位数、端口/周期、峰值和实际表项数。只有性能与硬件成本都可接受，才冻结接口进入 RTL |

**实验矩阵。** 先以 S17/小模型验证非整 tile 边界，以 tiny trace 强制“总量足、最长段不足”，再以标准 H2048/L2、16 workers 做同库纯 Prefill（`--decode 0`）。按消费链准入首轮用 S1024，Attention 组合用 S1024 与 S512，完整覆盖再补 S256。使用同一请求入口、oracle 与后端配置。纯内存策略保持相同任务图和算术。改变融合/派发的数据流实验保留逻辑输入、输出和数值契约，并记录 DAG/调度差异。全部组采用相同物理数据容量。动态对照均覆盖全地址。首对反映整套改造的净效应，后续配对逐项隔离机制，记录所有形状的回退。

| 实验对照 | 隔离的变量 |
|---|---|
| 旧固定布局（默认及已有 online credit）各自对比全地址动态分配 + task fence | 采用同库、相同物理容量、映射和算术。报告消除固定地址限制与新增控制开销共同作用后的净结果 |
| 全地址连续选址 → 全地址至多 8 段，使用相同 task fence | 比较由多段映射救回的请求、附加查表 cycles、HBM 回退与 TU 等待 |
| 相同全地址多段映射下 task fence → 范围关闭 | 按物理页记录释放提前量、下一次实际分配和受益消费者。逐页验证关闭后无旧代访问 |
| 全地址策略上单独启用融合、预取、worker 选择，再比较组合 | 统计消除的 HBM 回写、及时/浪费预取、按核拖尾、TU busy cycles、TTFT 与完整请求 cycles。新增预取和旧预取合并请求 |
| 最后扫描页大小 1/2/4/8 KiB、段数 1/4/8、通知深度 4/16/32、状态端口冲突和查表延迟 | 每次按页数重算索引位宽、元数据容量和扫描周期。8 KiB 页的数据请求仍受现有 4096 B 上限。挑出对 S1024 或小 tensor 内碎片敏感的配置 |

**可复现入口。** 当前固定布局的标准基线可从项目根目录执行下列命令。输出目录须为新目录。标准 CLI 会清理实验环境变量。阶段 0 应为该入口增加显式可选策略/profile 参数并写入 manifest，使不同模式复用同一 `--source`、默认策略和计算/传输库。已有 `--legacy` 接口可用于局部诊断，正式比较需对齐 `final_share_scatter` 的所有策略开关。[标准 runner](../experiment/prefill_optimized.py) · [运行与验收](../experiment/run.py)

```bash
python3 experiment/run.py --prompt 512 --decode 0 --out /tmp/ltcm-review-s512-fixed
```

**全局可用性验收。** 在空载微测中，以一个普通数据对象申请全部 512 帧，确认首尾字节经真实 GM 端口可写可读，释放后再以另一种用途重复申请。完整请求中逐笔验证每个数据访问的帧、代号及字节范围与 grant 一致，每个状态变化点复核 512 帧守恒。角色、算子及 Prefill/Decode 切换只改变当前所有者。

**性能与数值验收。** 第一关要求所有输出张量 bitwise、KV exact、架构审计通过，并且在真实后端排空后，旧 handle、pin、credit、未完写回均可对账。第二关要求报告负载的完整请求 cycles 和 TTFT 均优于同库默认基线，同时相对已有 credit 原型给出净增益。TU 以真实忙周期利用率比较。如果某一形状回退、TU 提升只源于增加冗余工作，或收益依赖理想零成本翻译，保留为实验候选并指出具体瓶颈。建议跨三种标准长度均无端到端回退后再提议更改统一默认策略。

**本轮审阅重点。** 核对消费组全量接纳、必需工作区和 demand DMA 的推进条件，以及最后 reader 与真实 ACK 的回收契约。第一条验证路径为第二层 RMSNorm → Q/K/V，按激活 HBM 字节、输入 A 装载和首 token cycles 验收。

## 纯 Prefill 的按块交接方案（2026-12-02）

保留 S512 已验证的 SwiGLU → Down 启动规则。两侧需要的第一块 A 写入确认，且前置任务已经满足调度条件后，Down 可派发。对应的 B 和 A 装入 TU 后开始乘加。第一组对照使用该路径的 4,759,914 cycles。全图推广版在 S512 有三组片上交接回退到 HBM。在 S1024，它把 32 个 Down 的主要等待从开算前移到了计算中。新版在扩大按块启动覆盖范围前，先保证关键交接的落地额度和持续供数。 [Down 单独实验](../experiment/results/prefill_peer_down_20261201/summary.json) · [上轮全图对照](../experiment/results/prefill_tile_stream_20261201/summary.json)

### 先保住现有片上交接

第一个实验沿用 S512 Down 的 1 MiB 输入布局，只改资源准入。调度器在首批生产任务进入可执行队列时，为近期消费者提出两端的页、目录项和工作区需求。保留计算推进和 demand DMA 需要的额度，远期副本与预取使用余量。把两侧获准作为同一个交接承诺，并在第一笔仅在片上的输出写入之前确定路径。遇到暂时冲突且有独立的已关闭对象或可归还的落地槽在推进时，由归还事件唤醒重新申请。若所等资源只有尚未启动的消费者能释放，走既有回退路径以保证进展。

核对上轮出现的页容量边界。拒绝记录里已占 192 页，Down 的输入与工作区需要 288 页，后续工作区与搬运余量再需要 33 页，总计 513 页。S512 对照分三组。只开已验证的 Down 路径作为性能参照，开启上轮全图按块启动复现回退，再在相同全图开关下加新版准入。观察关键 Down 是否保住片上路径、各自何时完成，以及旁路任务的必需工作区是否还能及时获准。 [页准入记录](../experiment/results/prefill_tile_stream_20261201/s512-tiles/trace.csv.admission.csv#L11924) · [现有联合申请](../src/sst/elements/golem/hybrid/hybridRuntime.cc#L1498)

### 小窗口必须和生产、计算顺序一起改

32 个 K tile 的 A 在标准 Down 上占 256 KiB。沿用当前 K 窗口大小，试验可以在现有 LTCM 内给 A 留两个窗口，一段在算，一段用于接收下一段。每个窗口依次服务该 worker 的全部输出列，再归还空间。为此，C 部分和需要覆盖该 worker 的全部输出列。每个结果保持原有 K 累加次序，仍用已有的 4 字节 C 暂存格式。固定四个 B 暂存槽，leader 计入既有共享槽。

| 每个接收核的工作集估算（S512，含共享 leader） | 当前整份 A | 两个 A 窗口 |
|---|---:|---:|
| A | 1,024 KiB | 512 KiB |
| C | 64 KiB | 256 KiB |
| B 和共享暂存 | 64 KiB | 64 KiB |
| 上述合计 | 1,152 KiB | 832 KiB |

估算少 320 KiB，即 80 页。C 暂存容量增加 192 KiB。每个输出块仍在三个 K 窗口边界保存和恢复 C，因此这次循环重排的 C 读写字节理论值可以持平。若需要在窗口内部暂停并让出 TU，额外保存和恢复单列计量。表里尚未计入其他活跃对象、DMA 工作区和申请碎片。这是工作集估算，实际准入和 TTFT 需要模拟。 [当前工作区](../src/sst/elements/golem/hybrid/hybridRuntime.cc#L1477) · [C 保存和循环顺序](../src/sst/elements/golem/attention/reuseWindowGemm.h#L534)

先验证生产端的推进关系。S512 的 16 组实测轨迹中，首个属于第三或第四窗口的 SwiGLU 生产任务退休，比 Down 现有的外部前置任务全部退休早约 659,417 cycles（中位数）。推算按现有任务安排阻塞这些早期产出，可能改变两边的排队。实现时按当前 K 窗口安排生产，仅对取得目标落地额度的范围启动输出。检查没有额度的生产任务是否会占住当前窗口所需的 SFU 或 TU 路径。若要交还 TU，只在已经保存 C 且确认装入的 A 和 B 不再使用的边界切换。 [任务轨迹](../experiment/results/prefill_peer_down_20261201/s512-stream/trace.csv.tasks.csv) · [输入写入确认](../experiment/results/prefill_peer_down_20261201/s512-stream/trace.csv.ltcm.csv.peer_tiles.csv)

### 持续供数和全图验收

消费者按原 K 顺序声明下一段需求。搬运端用已有队列和 DMA 额度并行准备后续块，当前需求优先，距离更远的块仅使用剩余落地空间和传输额度。对 S1024 的普通 Down 路径，优先度量一块 A 的碎片读取到写入确认，以及下一块能否在这段时间进入搬运。由真实写入 ACK 发布 A，由最后一次读取 ACK 和在途访问状态决定何时复用空间。模板适用于符合依赖条件的 Wo 和投影 GEMM，由 planner 标出各自的生产者、必要工作区和读者范围。

同构建对照依次验证准入和窗口供给两项变化。纯 Prefill S512、S1024 都报告首 token、关键任务完成时间、首轮后等待 A 或 B 的 cycles、HBM 流量、实际复用的页数、有效驻留占用和 TU 忙占比。对照使用同一程序与 oracle，核对逐位结果、KV、现有带宽与架构审计。保留轻量统计和关键诊断轨迹。Wo 在上述共用规则的关键路径效果得到验证后接入。

### 搬运缓冲的硬件约束

数据等待搬运的位置必须对应具体的硬件存储或有限队列。模型计入该资源的容量、读写端口、传输额度和仲裁。空间或额度不足时，向上游施加背压。模拟器容器只承载这些已建模的资源，或者保存与时序无关的功能校验数据。

本核发起的 HBM DMA 读，从提交网络发送到 LTCM 写入确认，占用同一个 DMA 额度。真实后端每核配置 16 个额度，每个回包最大 4 KiB，因此该路径的待落地载荷预算上限是 64 KiB。写口忙时，回包继续占用额度。额度耗尽后暂停新读，写入确认释放额度后继续。回包落地仍走 LTCM 既有写队列和端口仲裁。

拥塞微测给 DMA 两个额度，提交三个读分块，并用一笔写请求先占满 LTCM 写队列。通过 `LTCM_TEST_DMA_LANDING=1` 启用微测，使用 `GOLEM_CRITICAL_PATH_TRACE=1 GOLEM_RESOURCE_TRACE_DOMAINS=gm` 输出事件。将日志传给校验脚本，检查第三次发读的时刻至少等于第一次落地确认。 [微测配置](../experiment/tests/ltcm_fragmentation.py) · [时序校验脚本](../experiment/tests/check_dma_landing_trace.py)

验证 A 块提前搬运时，先给下一块分配 LTCM 目标范围，再通过 HBM DMA 按目标地址搬运。所需片段写入确认后，消费者才可读取对应块。涉及同核驻留或混合来源时，按片段核对硬件搬运路径和落地位置。

共用投影 GEMM 把合格的 FP16 HBM 片段直接写到已分配的 A 工作区。片段在 4 KiB 的 HBM 映射页内合并。当前块完成写确认后可交给 TU，下一块也能用余量先发出一个片段。两块共享原 DMA 和 LTCM 写口。若整个输入块已按所需布局在本核 LTCM 驻留，消费者可直接使用其地址。混合来源、需要重排的驻留布局和需填零的尾块沿用既有搬运。共用 GEMM 仅在独占 A 工作区完成最后一次 TU 使用后提前释放该分配。

### 纯 Prefill 固定实验配置

标准入口 `experiment/run.py --decode 0` 采用动态 LTCM。任务图按实际地址、布局和读写依赖规划 A 块。Q、K、V、Wo、Gate 和 Up 走共用的投影 GEMM 供数路径。能直接使用已有 LTCM 地址时走本地读，合格的 HBM 片段可落到已分配的 A 页，其他布局沿用现有的片段搬运。GEMM 开始计算一轮前，所需 A 和 B 都须就绪。

完整覆盖输入、满足硬件布局且消费者关系吻合的同核 SFU → GEMM 交接使用分窗复用。S1024 的同核 SwiGLU → Down 把每核 1 MiB 的 A 划为四个 256 KiB 窗口，每窗含 32 个沿 K 维连续的 tile。窗口可在最后一个输出列完成该窗读取后复用。C 部分和工作区在消费者可以调度时申请。S512 的跨核 SwiGLU → Down 走已有的 NoC 交接，写入确认逐块发布，接收核保留整份 A 的落地空间。

Attention QK、PV 与 Softmax 使用各自的 score、P 和 KV 交接，远端 KV 副本在最后一个读者结束后归还。LM Head 使用 GEMV 工作区。所有路径使用每核 2 MiB LTCM、既有读写端口及 DMA 额度。S512 和 S1024 的固定地址对照随验收结果归档。 [全图验收](../experiment/results/prefill_default_20261204/REPORT_ZH.md)

### 全图流水的下一轮诊断

- **RMSNorm → Q/K/V、Gate/Up。** RMSNorm 的生产任务按 token 行分组，每组输出完整的 hidden 维。GEMM 的第一个 A tile 取各行的前 64 列，因此仍要求这些行组全到齐。两种长度各有 96 个 Q/K/V GEMM 符合这一现象，Gate/Up 分别有 512 和 1,024 个。候选方案先在原行内完成 RMS 归约，保持 FP16 运算顺序，再将各行的前 64 列优先写入现有 LTCM A 工作区并在写确认后发布。验证这一顺序能否在既有 SFU 行上下文、staging 和 LTCM 预算内持续供数。Q/K/V 或 Gate/Up 需共用 A，按最后一次读取归还。沿用当前 GEMM 的权重调度可避免按行拆任务造成重复读 B。 [向量任务的生产粒度](../experiment/program.py#L160) · [GEMM 的逐块依赖](../experiment/dataflow_plan.py#L483)
- **Attention → Wo。** 两种长度的 Wo 均已有提前调度的任务。记录每个 head 输出发布、目的核写确认、Wo 首次 MAC 三个时刻。片上转发优先服务 Wo 下一块实际需要的 head，按现有 NoC、LTCM 写口和 DMA 额度施加背压。Attention 内部继续按 QK、Softmax 和 PV 的实际依赖推进，用同样的时间戳找下一块 KV 是否迟到。 [运行时覆盖](../experiment/results/prefill_default_20261204/REPORT_ZH.md)
- **SwiGLU → Down。** 首块 A 写确认到 Down 首次 MAC 的间隔中位数，S512 为 639,876 cycles，S1024 为 1,327,129 cycles。两者都需要继续区分首块就绪后的前置依赖、TU 占用和 B 到齐等待。S1024 还要测后续窗口的 A 等待及原页复用，B 预取使用现有权重槽的空闲额度。 [S512 交接轨迹](../experiment/results/prefill_default_20261204/s512/default/trace.csv.ltcm.csv.peer_tiles.csv) · [S1024 交接轨迹](../experiment/results/prefill_default_20261204/s1024/default/trace.csv.ltcm.csv.peer_tiles.csv)
- **Final RMSNorm → LM Head。** GEMV 已能按 N tile 连续计算。先记录 final RMSNorm 输出发布与首块权重到齐的时刻，确认瓶颈在 B 时，再在输入行就绪前尝试填入已有权重槽。 [GEMV 流水](../src/sst/elements/golem/hybrid/parallelNGemv.h#L143)

用同一次 S512 和 S1024 全图回放对齐 A/B 写确认、TU 首次 MAC 和后续空转，按真实关键链归因。候选实验优先改 RMSNorm 的交付粒度，并同时覆盖 Q/K/V 与 Gate/Up，其他路径的等待计数一起采集。验收比较首 token cycles、TU 空转、HBM 字节、LTCM 占用和逐位结果。首 token 的比较能检验等待有没有从算子入口挪到后续 tile 之间。
