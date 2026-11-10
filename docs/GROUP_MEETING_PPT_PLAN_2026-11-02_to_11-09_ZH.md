# 11/2–11/9 组会 PPT 制作计划

文档日期：2026-11-09（Asia/Shanghai）。

范围：本地 Prefill 实验项目 `Muticore-Attention-all-gemm` 与 `prefill-decode-hybrid` 的报告、当前代码及验收文件。已按 11/9 晚间最新正式验收更新：优化版 S1024/H2048 完整 Prefill–Decode 已 PASS；当前适配范围已完成验证，主项目专用 FFN、跨 worker PV→Wo 等流水仍待迁移。

## 1. 汇报定位与总主线

建议标题：**固定资源下的 LLM 推理数据流优化：从 Prefill 到 Decode**。

副标题：11/2–11/9 工作进展。

建议做 **4 页内容页，不单独做封面**，讲述约 7–9 分钟。每页依次回答：

1. 这一周搭建和明确了什么？
2. 哪些优化已经有配对测量支持？
3. 为什么一些流水和并行实验没有加速？
4. 今晚完成了哪些重构，完整规模验收结果是什么，下一步优化什么？

贯穿全场的主线：

> 本周完善了 Prefill–Decode 执行平台和硬件资源模型，通过工作映射与片上驻留获得特定配置下的收益；流水实验进一步表明，局部重叠必须与数据复用、任务依赖和共享资源调度共同设计，并已完成 Decode/Hybrid 依赖调度与驻留适配版本的完整规模验收，后续继续迁移专用流水并补齐同构建性能对照。

汇报成果分三种口径：

| 类型 | 本周代表工作 | 页面表达 |
|---|---|---|
| 平台与模型建设 | Prefill–Decode 闭环、原位 KV、TE/SFU v5、显式转换时序 | 已实现、已验收，注明适用规模 |
| 性能实验 | 短序列映射、片上驻留、大 N GEMV | 给出特定配置的配对结果 |
| 完整规模重构验收 | 依赖 DAG、Attention 重排、LTCM 驻留、Add→Norm 融合与预取 | 展示已验收机制、绝对延迟、利用率与剩余范围 |

## 2. 工作回顾与取舍

下面用于准备讲稿，PPT 不必完整展示。

| 日期/阶段 | 主要工作 | 汇报价值 |
|---|---|---|
| 周初至 11/3，现有报告主要形成于 11/3 | 完整 Prefill→Decode 链路、真实 NoC/HBM、KV 原位追加、TU 利用率诊断、短序列映射 | 说明平台闭环和映射问题 |
| 11/3 | GM 带宽对照、Norm 行/beat 调度、Norm→QKV 分块实验 | 说明供数和依赖问题；带宽实验属于硬件参数变化 |
| 11/4 | 固定 64 TU / 4 special banks / 32 FP16 ALU；WO/Attention/Norm 调度、GM/LTCM 驻留 | 固定资源的软件优化与正向结果 |
| 11/5 | FFN/LM/边界预取四步流水；Score/P 共用既有 LTCM lease | 流水收益有限；存储模型更明确 |
| 11/7 | SFU 单端口 PWL ROM；Softmax 重叠、提前 P 传输；FFN ACK 驱动数据流 | 更具体的资源约束与生产消费设计 |
| 11/8 | FFN TU 边界调度、消除新增 C park/暂存 | 消除局部开销后仍存在端到端回退 |
| 11/9 | TE 转换器归属、Hybrid 新架构迁移、Decode 64 TU 映射与完整图对照 | 统一架构与建立 Decode 证据 |
| 11/9 晚间完成正式验收 | Attention 作业打包、任务 DAG、同 worker LTCM 驻留、Add→Norm 融合、既有投影预取 | S1024/H2048、2 层、Prefill＋2 步 Decode，66,783/66,783 张量逐位通过 |

四页篇幅下，工作区清理、测试数量明细、所有参数扫描不占正文；需要时口头补充。历史工作区在 11/3 被总结/清理，不把其 10 月实现重新表述为本周新增成果。

## 3. 第 1 页：平台与架构——完整 Prefill–Decode 执行闭环

### 3.1 页面目标

让听众明确：研究对象是什么、已支持什么、固定的资源预算是什么。

建议标题：**打通 Prefill–Decode 闭环，明确计算与存储资源边界**。

顶部结论：

> 从单独 Prefill 扩展到实际 token 驱动的连续 Decode，并接入统一 TE/SFU 架构。

### 3.2 可直接放进 PPT 的文案

- 完整生成路径：Embedding → Decoder → LM Head → Greedy Token → 下一步 Decode。
- Prefill 和 Decode 共用 KV 基址，原位 append；真实 NoC/HBM 同时承载数据与控制消息。
- 每 worker：64 TU、4 SFU special banks、32 FP16 ALU；TE 持有唯一的 FP32→FP16 转换器。
- 当前为单请求、Prefill 排空后切换 Decode；多请求混合并发尚未实现。

资源图可附两个小标注：SFU v5 单端口 ROM 共 88 KiB/worker；转换器 32 lanes、latency=2 cycles、II=1 cycle、最多 2 beats 在途。2 cycles 是架构建模假设。

### 3.3 版式与图示

页面约 60% 放主图，右侧约 40% 放资源卡片与验收标签。

主图：

```mermaid
flowchart LR
    P[Prompt token IDs] --> F[Prefill / 首 token]
    F --> S[排空并切换模式]
    S --> D[Decode / 下一 token]
    D --> T[Greedy token]
    T --> D
    F --> K[同一 KV cache 基址]
    K --> D
```

资源卡片：

```text
Worker
  LTCM：已有 GM 与私有 SRAM 区域的命名总称
  TE：TU 编程、启动/完成、FP32→FP16 转换
  TU：64 个计算单元阵列
  SFU：4 special banks + 32-lane FP16 ALU
```

LTCM 卡片不要画成所有容量可任意互借的统一大 SRAM：GM、TE partial-C 和 SFU SRAM 保持各自所有者与端口。

### 3.4 讲稿，约 90 秒

“这一周先完善了端到端平台。现在 Prefill 产生实际 token，下一步 Decode 用这个 token 读取 embedding，并在原 KV 地址上追加数据。运行经过真实 NoC 和 HBM 模型。与此同时，固定每 worker 的 TU、ALU 和特殊函数资源，并将命令处理模块明确为 TE，由 TE 管理唯一的输入格式转换器。这里的资源预算用于后续调度比较；转换器本身属于模型补全，不能把它当成纯软件加速。当前先研究单请求顺序执行，Prefill/Decode 混合并发还不属于已完成范围。”

### 3.5 证据

- [Hybrid 执行说明](../prefill-decode-hybrid/experiment/README.md)
- [Hybrid TE/SFU v5 迁移验收](../prefill-decode-hybrid/experiment/architecture_20261109/REPORT.md)
- [上游 TE 转换器迁移验收](../Muticore-Attention-all-gemm/baseline/attention_cluster_8qk_8pv/experiments/20261109_te_conversion/REPORT.md)

## 4. 第 2 页：正向结果——工作映射与片上驻留

### 4.1 页面目标

通过三个独立对照，回答“哪些方向已经证明有效”。

建议标题：**有效收益来自工作映射与数据复用**。

顶部结论：

> 固定各自对照的硬件资源，改善任务分配与中间数据驻留；收益取决于矩阵形状。

### 4.2 主表与图表数据

| 独立实验 | 对照 cycles | 候选 cycles | 延迟降低 | 配置与边界 |
|---|---:|---:|---:|---|
| 短序列 Prefill：row_m → adaptive_2d | 4,206,720 | 1,256,229 | 约 70.1% | prompt=17，hidden/FFN/vocab=2048，1 层，4 workers；TTFT/Prefill |
| Prefill：片上驻留组合 | 7,954,167.75 | 7,692,431.75 | 3.291% | S1024/H2048/FFN8192/L2/V128256，16 workers；token-ID DMA 至最终 logits ACK |
| Decode GEMV：软件 TU 预算 1 → 64 | 120,456 | 76,618 | 36.39% | M=1/K128/N16384，4 workers，物理每 worker 始终 64 TU；首 GEMV 派发至最终 manager completion |

三个实验分别来自不同配置/版本，各组内部比较有效。百分比不能累加，也不能连成“同一模型逐步加速”的折线。

推荐制作三个小型前后柱状图，每组独立标出实际 cycles 与降低百分比。若统一采用归一化展示，对照均设为 100%，候选约为 29.86%、96.71%、63.61%，纵轴明确标注“各实验相对其自身对照”。

### 4.3 短序列机制配图

本页左下角放小图，或点击时展开。正文用名称：**短序列按输出通道划分**，括号标注代码名 `adaptive_2d`。

矩阵定义：`C[M,N] = A[M,K] × W[K,N]`。

- 当前单请求 Prefill，完整投影 M=S；切块后局部 M 为该任务的 token 行数。
- M≤64：每个 worker 计算全部 M 行，各自负责不重叠的 N 列区间，N 按 64 列 tile 划分。
- M>64：按最多 64 行切 M，轮转分配 worker，每块处理完整 N。
- worker 内继续使用 ReuseWindowGemm；本次变化发生在 worker 间的任务映射。

示例 M=17/N=2048、4 workers：

| worker | 旧：M-only | 新：按 N 切分 |
|---|---|---|
| 0 | 5 行 × 2048 列 | 17 行 × 列 0–511 |
| 1 | 5 行 × 2048 列 | 17 行 × 列 512–1023 |
| 2 | 5 行 × 2048 列 | 17 行 × 列 1024–1535 |
| 3 | 2 行 × 2048 列 | 17 行 × 列 1536–2047 |

旧方案各 worker 需要读取完整输出范围的权重，新方案只读取负责的权重列；A 输入会被多个 worker 读取。该实验投影 group 从最多 5 TU 提高到 17 TU，整阶段 TU 时间利用率从 0.5815% 提高到 1.9474%。不能据此称 TU 已饱和。

ReuseWindow 讲解备用：每 worker 最多 4 个 N tile 共享已有 GM 中的 A 窗口；K window 默认最多 32 个 64 元素 tile；保留权重预取及跨 K chunk 部分和管理。N 分工改变每个 worker 拥有的 tile 数，不删除窗口机制。

### 4.4 讲稿，约 2 分钟

“这页是三组独立实验。短序列原来按 token 分给 worker，每个 worker 只有少数行，却需要全部权重。改为每个 worker 处理所有 token 的一部分输出通道，保留原有 reuse-window，减少跨 worker 的重复权重读取。在当时 17-token 配置下，TTFT 降低约七成。第二组在完整 Prefill 中启用已有片上空间的驻留组合，减少中间数据往返，端到端降低 3.29%。第三组针对大 N 的 Decode GEMV，把软件分配从一个 TU 扩展到最多 64 TU，降低 36.39%。三组形状和版本不同，我分别展示，不将它们解释成同一模型上的累计收益。”

### 4.5 证据

- [短序列映射报告](../prefill-decode-hybrid/experiment/hybrid_utilization_root_cause_2026-11-03.md)
- [当前映射实现](../prefill-decode-hybrid/experiment/program.py)
- [ReuseWindow 实现](../prefill-decode-hybrid/src/sst/elements/golem/attention/reuseWindowGemm.h)
- [驻留组合报告](../Muticore-Attention-all-gemm/baseline/attention_cluster_8qk_8pv/experiments/20261104_math_pipeline_residency/REPORT.md)
- [Decode GEMV 验收](../prefill-decode-hybrid/experiment/decode_20261109/README.md)

## 5. 第 3 页：研究发现——局部流水为何没有转化为端到端收益

### 5.1 页面目标

将回退实验转化为具体认识，并自然引出今晚的重构。

建议标题：**局部重叠增加，端到端仍受任务边界与共享资源约束**。

顶部结论：

> 提前生产或减少一次暂存，并不足以保证消费者更早完成。

### 5.2 主文案与数据

| 实验 | 同构建对照 → 候选 cycles | 结果 | 机制认识 |
|---|---|---|---|
| Softmax 重叠与提前 P 传输 | 7,935,248.75 → 7,959,663.75 | 增加 0.3077% | P 可以提前发送，但下游接续和共享资源时序仍需优化 |
| FFN ACK 驱动数据流 | 7,959,663.75 → 8,296,331.75 | 增加 4.23% | 早入场伴随 TU 交接、部分和暂存与等待 |
| FFN 非抢占 C-tile 调度 | 7,959,663.75 → 8,311,855.75 | 增加 4.42% | 新增 input-wait park 与 C scratch 流量归零，仍未形成端到端收益 |

以上是各次独立配对实验；不把后两项的候选差值当成严格同构建三步消融。

底部放一个 Decode 反例框：

> 小 N 完整模型：parallel_n_prefetch 的 Decode 为 74,661 cycles，对照为 67,639 cycles，增加 10.38%。N=128/256 只有 2/4 个输出 tile，64 TU 预算不会创造更多有效任务。

### 5.3 图示建议

画三个水平时间条：

1. Producer：读取 → 计算 → 输出 ACK。
2. Consumer：等待依赖/资源 → 获得 TU → 计算。
3. 共享资源：权重编程、GM 服务、TU owner。

用箭头表达“生产完成更早”不自动等价于“消费结束更早”。图必须注明“机制示意，非按比例 trace”，避免被理解为已经完成排他关键路径归因。

页面底部归纳：**同时看数据量、依赖就绪、共享资源与最终完成时间。**

### 5.4 讲稿，约 2 分钟

“本周也验证了几条没有带来收益的流水设计。Softmax 可以提前输出 P，FFN 可以按 ACK 发布数据，但完整周期并没有下降。FFN 后续又消除了新增的 C 暂存，仍然回退，说明部分开销转成了等待，消费者是否能获得 TU、是否有连续输入同样重要。Decode 也存在形状约束：小 N 只有很少的输出任务，即使允许分配 64 TU，也不会真的使用全部 TU。因此下一步需要把工作从局部提前发射，推进到任务依赖、存储生命周期和资源调度的协同设计。”

Softmax stream 是用户选择保留的未来设计基线，讲稿中表述为“保留设计继续研究”，不称为已证明的加速策略。FFN 候选仍为可切换路径。

### 5.5 证据

- [Softmax 重叠与早 P 传输](../Muticore-Attention-all-gemm/baseline/attention_cluster_8qk_8pv/experiments/20261107_softmax_overlap/REPORT.md)
- [FFN ACK 数据流](../Muticore-Attention-all-gemm/baseline/attention_cluster_8qk_8pv/experiments/20261107_ffn_dataflow/REPORT.md)
- [FFN TU 调度](../Muticore-Attention-all-gemm/baseline/attention_cluster_8qk_8pv/experiments/20261108_ffn_tu_schedule/REPORT.md)
- [小模型完整 Prefill–Decode 对照](../prefill-decode-hybrid/experiment/prefill_decode_20261109/REPORT.md)

## 6. 第 4 页：今晚完成——Decode/Hybrid 重构与完整规模验收

### 6.1 页面目标

展示已经验收的重构机制、完整规模绝对延迟和剩余优化空间。

建议标题：**依赖调度与片上驻留适配完成，完整 Prefill–Decode 验收通过**。

顶部结论：

> S1024/H2048、2 层、Prefill＋2 步 Decode：66,783/66,783 张量逐位通过，端到端 55,665,169 cycles。

“工作模式重构”指任务调度与数据驻留。当前仍是单请求，Prefill 排空后切换 Decode；未实现多请求混合并发。

### 6.2 已实现的机制与范围

| 方向 | 已验收的适配 |
|---|---|
| 任务调度 | producer/consumer DAG 替代逐 wave 全局排空；保留每 worker 单活动任务、worker 内顺序和阶段切换排空 |
| Attention 分配 | 独立 head/query-band 作业按负载分配；保持每个 online softmax 状态的 KV tile 顺序 |
| LTCM 驻留 | 仅在所有未来消费者均位于同 worker、容量和生命周期可证明时准入；重复读取走定时 LTCM 端口 |
| 融合与提前推进 | 相邻同 worker/同形状 Add→Norm 直接交接，保留 Add 舍入及 residual 输出；final norm 随依赖就绪推进 |
| 投影与 Decode | 开启既有 A prefetch、early A、B window bridge；Decode 使用 parallel_n_prefetch，每 worker 至多 64 TU |

主图仍聚焦前三项，融合和预取写在旁边两个短标签中，避免页面过密。

本次正式 DAG 为 **454,905 条依赖**，准入 **46,312 个驻留 producer 输出**。使用现有 GM 内两段区域，共 786,432 B/worker（768 KiB），无新增容量/端口。实际驻留读取 1,176,651,264 B、写入 422,184,448 B；这些是片上访问量，不能直接称为净 HBM 节省量。KV 和跨 worker 消费保留必要 HBM/NoC 传输。

尚未完整迁移的范围：主项目专用 FFN producer/down 分组流水、跨 worker PV→Wo 直接 GM handoff、全部层输出/残差驻留。Hybrid 仍保留 tile64 online Attention 数值契约，没有替换成上游 8+8 PV-window 图。

### 6.3 页面布局与主图

左侧约 50% 放执行方式图，右侧约 50% 放三张指标卡与小型阶段表。底部放“专用流水迁移＋同构建对照”下一步。

```text
旧：wave A 全部完成 ─→ wave B 全部完成 ─→ wave C

新：producer 写入 ACK ─→ 依赖满足 ─→ consumer 执行
             └─ 同 worker 中间结果驻留 LTCM ─┘
             └─ 跨 worker / KV 等保留必要传输

Prefill → Decode：仍保留排空与模式切换边界
```

指标卡：**66,783/66,783 PASS**、**TTFT 44,550,922 cycles**、**平均 TPOT 5,557,123.5 cycles/token**。

这页不画新旧延迟加速柱状图：旧大尺寸运行未通过数值验收，不是有效性能基线。

### 6.4 正式验收数据

配置：单 request，S=1024、Hidden=2048、HQ32/HKV8、head_dim=64、FFN=8192、2 层、Vocabulary=128256；4 manager、16 workers、共 1024 TU；4 个 HBM 节点，每节点 2 GiB。使用确定性合成权重，不能解释为预训练模型质量或真实服务延迟。

| 阶段 | 延迟 cycles | 平均 TU 计算利用率 | 峰值同时计算 TU / 1024 |
|---|---:|---:|---:|
| Prefill / 首 token | 44,550,922 | 4.431298% | 416 / 1024 |
| 两步 Decode，含切换 | 11,114,247 | 0.107970% | 128 / 1024 |
| 端到端 | 55,665,169 | 3.568091% | 416 / 1024 |

两步 Decode 分别为 5,555,623 / 5,558,624 cycles，平均 TPOT 为 5,557,123.5 cycles/token；首步包含 56 cycles 模式切换。Prefill 产生首 token，随后两步 Decode，总共生成 3 个 token：[5124, 24428, 60750]。

验收结论：

- **66,783/66,783 张量逐位一致**，检查 968,281,347 个值；KV 有效区、旧前缀和未用区域一致。
- TE 转换器归属、SFU ROM、真实控制消息、HBM 事务及 32 个 Ramulator 通道审计通过，阶段统计闭合。
- 实际驻留 producer 观察记录用于验证片上检查点，不灌回模拟器输入，也不冒充物理 HBM 输出。
- 16 项 Python 测试、FP16 边界、400 组全 CU 随机 SIMD 对照及两层小规模 527 张量检查通过。宿主 SIMD 开关小规模配对均为 294,960 cycles，输出相同；宿主加速不作为加速器性能收益。

计时边界：HBM 中 prompt 被准入，到最后 token 的 manager completion；包含访存、计算、依赖等待、写回 ACK 和模式切换。排除初始化、tokenizer、CPU 指令模拟及宿主耗时；1000 ticks/cycle。

利用率按真实 TU start/done 区间乘 group 的 TU 数，除以完整阶段 cycles×1024。它是模型 TU 计算占用，不是 worker busy、CU 有效 MAC 或芯片能效。当前 Decode 平均计算占用仍低，说明仍有优化空间；这项统计本身不能定位唯一瓶颈。

### 6.5 结果边界与下一步

旧未优化大尺寸运行记录了 122,885,456 cycles，但没有通过数值/KV 校验。其最早差异已定位为 FP32→FP16 exponent=-25 的渐进下溢舍入边界错误，正式验收前已修复。旧运行仅作历史诊断，不能用来计算此次严格加速比；也不与主项目历史约 608 万 cycles 混作同契约对照。

下一步：

1. 在修复后的相同构建下重跑有效正式基线，比较完整 TTFT、逐步 TPOT、HBM 流量与 TU 利用率。
2. 迁移并分别验收专用 FFN producer/down 流水、跨 worker PV→Wo handoff 和更完整的驻留覆盖。
3. 对任务等待、权重编程和访存开展分项诊断，再用消融测量判断低利用率来源。
4. 扩展短/长 prompt、大/小 N 配置，确定策略的适用形状。

### 6.6 讲稿，约 2 分钟

“今晚这部分已完成当前适配版本的完整验收。执行从逐 wave 全系统同步改为 producer/consumer 依赖推进，独立 Attention 作业按负载分配，并将满足单 worker 消费和容量约束的中间结果留在已有 LTCM 中，同时加入 Add→Norm 交接和既有投影预取。S1024、Hidden2048、两层、两步 Decode 的 66,783 个张量全部逐位通过，KV 和真实传输审计也通过。TTFT 为 44,550,922 cycles，平均 TPOT 为 5,557,123.5 cycles/token，端到端为 55,665,169 cycles。这证明当前适配已在完整规模跑通；旧未优化运行存在数值错误，所以我暂不报告相对它的严格加速比。Decode 的平均 TU 计算占用仍约 0.108%，下一步补齐有效基线和专用流水迁移，并进一步分析等待来源。”

### 6.7 证据

- [最新正式验收报告](../prefill-decode-hybrid/experiment/optimized_dataflow_20261109/REPORT.md)
- [正式验收汇总](../prefill-decode-hybrid/experiment/optimized_dataflow_20261109/acceptance.json)
- [完整规模逐位验证](../prefill-decode-hybrid/experiment/optimized_dataflow_20261109/formal/validation.json)
- [分阶段性能](../prefill-decode-hybrid/experiment/optimized_dataflow_20261109/formal/performance.json)
- [TU 利用率](../prefill-decode-hybrid/experiment/optimized_dataflow_20261109/formal/tu_utilization.json)
- [源码与构建来源](../prefill-decode-hybrid/experiment/optimized_dataflow_20261109/formal/provenance.json)
- [依赖与驻留规划](../prefill-decode-hybrid/experiment/dataflow_plan.py)
- [任务生成与 Attention 打包](../prefill-decode-hybrid/experiment/program.py)
- [Hybrid Runtime](../prefill-decode-hybrid/src/sst/elements/golem/hybrid/hybridRuntime.cc)

## 7. 统一视觉规范

- 画幅 16:9，浅色背景；标题 28–32 pt，正文 20–24 pt，图中标签尽量不小于 16 pt。
- 深蓝表示既有执行/对照，绿色表示已验证收益，橙色表示进行中/回退；灰色用于必要说明。
- 每页一个结论句、一个主图或主表、最多 3–4 条主要信息。
- 第 2 页只画独立配对柱状图；第 3 页采用结果表与依赖示意；第 4 页展示执行方式变化与正式验收指标。
- 页脚标注模型形状、worker 数、测量边界和报告位置，详细哈希留在证据中。
- 所有加速器延迟统一用 cycles。原始日志 tick 按 1000 ticks/cycle 换算；宿主准备、仿真 wall time 和参考验证时间不混入延迟图。

## 8. 制作顺序与验收

| 步骤 | 制作内容 | 预计人工时间 | 产物 |
|---|---|---|---|
| 1 | 核对正式 PASS 文件，锁定用于汇报的数据快照 | 10–15 分钟 | 确认四页结论与进度标签 |
| 2 | 完成第 2 页三个配对图及配置脚注 | 20–30 分钟 | 核心正向证据页 |
| 3 | 完成第 1 页闭环与资源框图 | 15–20 分钟 | 平台与架构页 |
| 4 | 完成第 3 页实验结果及机制示意 | 15–20 分钟 | 研究发现页 |
| 5 | 完成第 4 页 DAG/驻留图与正式验收指标 | 20–25 分钟 | 重构验收与下一步页 |
| 6 | 按讲稿演练并压缩术语 | 10–15 分钟 | 7–9 分钟汇报 |

提交前检查：

- 页 2 的 70.1%、3.291%、36.39% 分别属于三组实验，没有跨版本串成累计曲线。
- 历史片上驻留配对收益与当前 Hybrid 正式 PASS 分开标注；后者已有绝对延迟，但尚无有效同构建正式基线支持严格加速比。
- GM 带宽扩大、SFU ROM 数值契约变化、显式转换器建模均不混入“同硬件纯软件加速”。
- 当前仅有单请求顺序 Prefill→Decode，不画成多请求混合调度平台。
- 用“TU 分配上限”“峰值同时活跃 TU”“阶段计算利用率”各自准确的名称，不把预算 64 写成 100% 利用率。
- 第 4 页采用 optimized_dataflow_20261109/formal 的正式 PASS；旧 full 和 resident_smoke 失败记录仅作历史诊断，不进入收益图。

## 9. 预备问答

**Q：M 是否就是序列长度 S？**

当前单请求 Prefill 的完整投影中 M=S；worker 执行分块后，局部 M 是该任务的 token 行数。Decode 的投影 M=1，但 Attention 访问的 KV 上下文长度持续增长。

**Q：adaptive_2d 还使用 reuse-window 吗？**

使用。前者决定 worker 间切 M 还是切 N；后者管理 worker 内的输入复用窗口、权重预取和部分和。短 M 时切 N，不会删除 ReuseWindowGemm。

**Q：短 Prefill 为什么能降低约 70%？能推广到 S1024 吗？**

当时短序列按 M 分工使每个 worker 只有少数行，却重复读取完整权重；切 N 修正了这个低效分配。S1024 当前走 64 行 M tile，不能套用短序列的百分比。

**Q：GEMV 降低 36.39%，完整 Decode 也有同样收益吗？**

尚不能这样推断。该结果来自 K128/N16384 的大 N GEMV。小 N 完整模型反而回退，说明映射收益依赖形状和整链路开销。

**Q：驻留是不是把所有中间结果都留在片上？**

没有。受现有容量、消费者位置与生命周期约束；今晚规划只接受未来消费者全部在同一 worker 的部分结果，KV 和必要跨 worker 数据保留原有传输路径。

**Q：本周最重要的认识是什么？**

提高空间并行度或增加局部流水并不自动降低端到端时间；可验证的收益需要同时处理工作映射、数据复用、依赖和共享资源约束。

**Q：今晚重构做完了吗？**

当前适配版本已完成正式验收：S1024/H2048、两层、两步 Decode 的 66,783/66,783 张量逐位一致，KV 与架构/传输审计通过。主项目专用 FFN producer/down 分组流水、跨 worker PV→Wo 直接片上交接和完整层输出/残差驻留仍未完整迁入，因此不表述为全部上游优化迁移完成。


**Q：最新端到端 55,665,169 cycles，能和旧 122,885,456 cycles 算加速比吗？**

不能作为严格结论。旧运行未通过数值/KV 校验，且正式验收前修复了 FP16 下溢舍入。需要在当前相同构建、数值契约下重跑通过验收的对照，再报告加速比。
