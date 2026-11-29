# 单节点 Worker 内部规格摘要

版本日期：2026-11-13。范围：当前 Hybrid 仿真架构中的一个 worker 执行节点；manager、NoC、HBM 仅作为外部接口说明。本文总结现有实现，不作为新增 RTL 或硬件综合结果。

## 1. 定位与边界

Worker 是同时支持 Prefill 与 Decode 的本地执行节点，由 Tile Engine（TE）、64 个 Tile Unit（TU）、共享 FP16 ALU、SFU 和本地存储／DMA 接口组成。Prefill 与 Decode 复用同一组硬件资源，通过软件映射和任务模式切换改变执行方式。

每个 manager 管理 4 个 worker，worker 的 manager 编号为 `worker_id / 4`。Manager 负责依赖调度、任务派发、完成接收和模式切换；worker 执行已派发任务并返回完成。当前这些控制状态由 `hybrid.Driver` 仿真实现，不应将其直接理解为已经定义完整 ISA 的硬件处理器。

当前入口为 `experiment/run.py`，资源合同为 `experiment/architecture.py`，真实网络后端装配为 `experiment/real_config.py`。控制和执行采用 `TileEngineAPI / TileEngineLocal`。

## 2. 单 Worker 固定资源

| 模块 | 当前规格 | 说明 |
|---|---|---|
| 执行时钟 | 1 GHz | 所有新增加速器时延以 cycle 报告 |
| TU 阵列 | 64 TU，64 CU/TU | `tuKCapacity=64`，广播最大 fanout=64 |
| TU 计算配置 | `modeledComputeCycles=64` | 是模型参数，不能等同于整项 GEMM 的完成时间 |
| 共享 ALU | 32 路 FP16 | worker 持有，SFU 绑定并共享使用 |
| 特殊函数资源 | 4 个 special bank | EXP、SiLU、SQRT、RCP 使用 PWL ROM；RSQRT 为 FP16 SQRT 后接 FP16 RCP |
| ROM | 22,528 B/bank；90,112 B/worker | 单端口 packed ROM，受真实吞吐和仲裁约束 |
| 输入格式转换器 | TE 独占 1 个 | FP32→FP16；32 lanes，latency=2 cycles，II=1 cycle，最多 2 个在途 beat |
| 共享 LTCM SRAM | 2 MiB | DMA staging 与共享本地张量 |
| TE partial-C SRAM | 64 KiB | 私有存储，读／写各 256 B/cycle |
| SFU row SRAM | 64 KiB | 私有行缓冲 |
| SFU staging SRAM | 256 KiB | descriptor 输入、输出、系数 staging |

LTCM 是现有本地存储层级的统称。2 MiB GM 区、TE 私有区和 SFU 私有区保留各自的地址空间、端口、所有权与生命周期，不能将容量相加后当作统一可分配 SRAM。

## 3. 模块职责

### 3.1 TE 与 TU

TE 接收本地执行请求，向 TU 提交操作数、启动计算、处理完成回调，并管理 partial-C 及输出路径。Prefill GEMM 主要走 `ReuseWindowGemm`，Decode 并行 GEMV 走 `ParallelNGemv`，实际计算复用原生 TU。

Decode 的 N 方向输出 tile 先映射到固定 worker，再映射到至多 64 个 TU。每个输出的 K 累加顺序必须保持，不能通过隐式 split-K 改变数值语义。已有 Decode streaming 使用 4 个既有 8 KiB 权重 staging slot，每个 TU 保留单一 operand context，就绪 TU 可以先启动。

### 3.2 共享 ALU 与 SFU

ALU 支持 Add、Sub、Mul、Fma、Compare、Max、Min、Neg、Abs。Hybrid 显式设置 32 lanes、128 operands/cycle 读取预算、128 results/cycle 写回预算、64 elements/cycle issue 预算；实际吞吐仍受 32 lanes、操作延迟、II 和队列容量约束。预算值不能直接当作有效计算吞吐。

SFU 组织 RMSNorm、Softmax、SiLU 及向量更新，调用共享 ALU 和特殊函数 bank。默认内部计算、归约及 online Softmax 状态均使用 FP16；FP32 仅作为显式比较模式。SFU 不持有额外格式转换器，需要转换时通过非拥有接口请求 TE。

当前配置包含 64 个 row context、4 个 vector row context、4 个活跃 norm row、64-element vector FIFO，以及最多 8 个 vector memory request。这些上下文和队列用于限制在途状态，不代表复制了对应数量的计算单元。

### 3.3 LTCM 与 DMA

真实后端由 `golem.LTCM` 复用原 GM DMA/NoC 实现。当前共享 SRAM 服务配置如下：

| 参数 | 当前配置 |
|---|---|
| 容量 | 2 MiB/worker |
| 本地端口 | 1 read + 1 write |
| 每端口速率 | 256 B/cycle |
| 请求基础服务延迟 | 2 cycles |
| 本地请求队列深度 | 64 |
| 单个本地请求上限 | 4,096 B |
| DMA burst | 4,096 B |
| DMA read 最大在途数 | 16 |
| GM NoC endpoint 链路默认值 | 256 GB/s |

当前 Hybrid 的共享 LTCM 与 TE 私有 partial-C SRAM 各自采用 256 B/cycle 的读写速率。共享 LTCM 的 256 GB/s 网口是单独建模的 NoC 链路。

## 4. 内部连接关系

```mermaid
flowchart TB
    M[外部 Manager] <-->|派发 / 完成 / 模式消息| L[LTCM 与 DMA / NoC endpoint]
    H[外部 NoC / HBM] <-->|数据 DMA| L
    R[Worker 执行状态与任务上下文] --> T[Tile Engine]
    R --> S[SFU 调度与行上下文]
    T <--> U[64 TU]
    T <--> C[TE 私有 partial-C SRAM]
    T <--> L
    S <--> L
    S <--> V[SFU 私有 row / staging SRAM]
    S --> A[共享 32 路 FP16 ALU]
    S --> B[4 个特殊函数 bank]
    S -->|转换请求| T
```

图中执行状态属于当前运行时建模；箭头表达调用或数据依赖，不表示新增物理端口。

## 5. 任务接口与生命周期

当前任务镜像为 `40 × uint64_t`，即 320 B 的内部软件 ABI，包含 worker、模式、任务类型、地址、shape、stride 和调度标记等字段。该镜像不是已冻结的硬件指令集。控制消息包含 worker 标识和 generation，用于检查派发／完成所属执行代际。

任务执行可以归纳为以下逻辑阶段；这是实现摘要，并非新增枚举状态机：

1. **接收与准入**：验证 worker、模式、generation、任务镜像；优化模式下还需满足 DAG 依赖及执行 lane 可用条件。
2. **操作数准备**：读取已提交的 resident 输入，或通过真实 DMA 加载 HBM 数据。以实际读／写 ACK 建立可用性。
3. **资源发射**：TE 驱动 TU，SFU 请求共享 ALU／特殊函数资源；资源不足时遵循有界队列和背压。
4. **结果排空**：保存 partial-C，或将最终结果写入本地 resident 区／HBM；写回 ACK 决定发布时机。
5. **完成通知**：任务相关输出完成、执行器退出活动状态后发送 `HybridComplete`；manager 收到后退休任务并解锁后继。

计算结束、输出可见、worker 发出完成、manager 收到完成是不同时间点。启用任务级完成时不必等待与本任务无关的所有后台流量，但必须满足本任务自身的数据完成条件。全局模式切换仍要求完整排空。

## 6. 数据驻留与一致性

ResidentTensor 保存地址、shape、stride、元素宽度、生产者和生命周期等元数据；真实 tensor payload 只存在于计时的 LTCM 存储中。观测文件及主机侧验证副本不能作为执行输入。

- **生产者发布**：必须等待真实本地写 ACK。
- **消费者访问**：通过实际本地读／端口服务获取数据，不能以验证副本替代。
- **回收与复用**：必须覆盖所有消费者的完成依赖。跨 lane 情况下，任务编号最大的 reader 不自动构成完成 fence。
- **分离生命周期**：Attention 的 P 与 scale 分别维护 reader 集合；不能共用不完整的退出条件。
- **输入缓存**：复用需验证地址、M/K、stride 等 key；逻辑写入使相交范围 generation 失效。
- **KV 所有权**：HBM 仍是 KV 持久所有者，只预取已提交 KV，切换阶段必须保持既有前缀精确。

## 7. Prefill、Decode 与并发

Prefill 使用 tile GEMM、tile-64 online Attention 和 SFU 向量处理。Decode 在相同 TU 上使用 N 并行 GEMV 及权重预取。切换流程为：排空 compute/SFU/DMA（含写 ACK）→ 更新模式与 generation → 广播 `HybridMode` → 等待全部 `HybridModeAck` → 放行 Decode。

TE 与 SFU 可以在依赖允许时执行不同任务，共享端口和计算资源仍需仲裁。当前已选数据流包含：

| 路径 | 已选行为 | 边界 |
|---|---|---|
| Attention | 非阻塞 KV 预取、真实 resident packed-P、SFU 输入／计算／输出 band 重叠 | 最新选用 16-row output band；PV 仍等待完整 P 任务发布 |
| FFN | Gate/Up N=512 切片、同 worker SwiGLU、旋转 resident 分配、跨任务 A 复用 | 保持 M=64/full K 及原 FP16 边界 |
| GEMM 输出 | 允许输出与下一 tile 计算重叠 | 仍采用单输出在途调度，所有输出 ACK 后才能完成任务 |
| Decode | `parallel_n_prefetch` + `gemv_pipeline` | coalesce 与 Prefill single-row-N 在已选配置中关闭 |

这些是当前已选软件策略，不改变固定硬件资源。跨 worker 权重共享默认关闭；SwiGLU→Down K-stream 原型虽通过功能校验，但性能回退，未被选用。不能将其描述为已接受的完整细粒度 FFN 流水。

## 8. 数值与验收要求

数值转换采用 RNE，保留 gradual underflow；必须保持各路径原有的 FP16 舍入边界、K 累加顺序和 partial-C 语义。不能笼统假设所有 TU 路径都使用同一种累加精度，也不能把主机容器类型当作硬件精度。

验收应检查 tensor bitwise、KV exact、资源审计、真实端口／DMA ACK 和任务依赖。性能对比必须使用同构建配对端到端数据；TU 分配数量、实际计算 busy-cycle 占用率及端到端延迟分别报告。

SST 时间基准为 1 ps，worker 时钟为 1 GHz，即 1 worker cycle = 1,000 ticks。加速器延迟统一使用 cycles；主机运行耗时单独记录。当前时序参数为架构假设，不代表综合后时序。

最新参考配置的 5,889,203-cycle Prefill 与 8,226,623-cycle 完整请求结果来自 **16-worker、S512/H2048/L2、Prefill+2Decode**，不能当作单 worker 延迟。

## 9. 代码与证据索引

- [硬件资源合同](../experiment/architecture.py)：TE、SFU、LTCM 容量与资源配置。
- [真实后端装配](../experiment/real_config.py)：TU 参数、本地存储端口、DMA 和外部链路。
- [Worker 运行时](../src/sst/elements/golem/hybrid/hybridRuntime.cc)：Worker 状态、任务镜像、派发、结果发布和完成处理。
- [Manager 控制与 KV 布局](../src/sst/elements/golem/hybrid/control.h)：模式、generation、准入和全局排空约束。
- [TE API 与实现](../src/sst/elements/golem/tileengine/tileEngine.h)、[TU 实现](../src/sst/elements/golem/tileunit/tileUnit.h)。
- [共享 ALU](../src/sst/elements/golem/alu/workerAlu.h)、[SFU](../src/sst/elements/golem/sfu/sfu.cc)、[resident 元数据](../src/sst/elements/golem/hybrid/residentTensor.h)。
- [最新已选配置](../experiment/network_reference512_20261113/selected_config.json)、[对应报告](../experiment/network_reference512_20261113/REPORT.md)：固定资源、软件选项、网络假设、冻结库与验收范围。

本文为代码与既有验收材料的静态归纳，未重新执行仿真。若用于 RTL 接口冻结，仍需另行定义硬件寄存器／指令编码、逐端口信号、复位、异常和逐周期握手规格。
