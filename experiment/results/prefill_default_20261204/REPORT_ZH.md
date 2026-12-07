# 纯 Prefill 的全图 LTCM 调度

标准纯 Prefill 入口启用动态 LTCM、按块交接、合格的 HBM 片段直接落地、跨核副本按需填充和 KV 副本按最后读者回收。任务图按布局和读写依赖识别 SFU 到 GEMM 的直写交接。固定分配对照与当时的运行脚本随本页归档。当前标准入口的纯 Prefill 配置已固化。 [默认配置](../../prefill_optimized.py#L24) · [交接识别](../../dataflow_plan.py#L300)

## 执行机制

Q、K、V、Wo、Gate 和 Up 共用 GEMM 的 A 块就绪规则。必要的前置任务完成后，GEMM 可以调度，再逐块等待 A 和对应的 B。独占的 A 工作区在最后一次 TU 使用结束后回收。已有的同核 A 复用和 Attention 的 score、P、KV 生命周期继续由各自的读者跟踪。LM Head 走向量乘矩阵路径。

S1024 同核 SwiGLU → Down 的 A 为 64 × 8192 FP16，合计 1 MiB。一个窗口是一段连续的 32 个 K tile，共 256 KiB。SwiGLU 按消费者布局直接写入 LTCM。每块写入确认后发布，Down 在对应 A、B 齐备后发起计算。C 是 GEMM 的部分和工作区，在 Down 可调度时申请。所有相关输出列读完当前窗后，原页可归还或直接供后续窗口复用。S512 的跨核映射使用 NoC 传输和逐块写入确认，各接收核仍为整份 A 落地。 [运行时](../../../src/sst/elements/golem/hybrid/hybridRuntime.cc#L1565)

两组对照均使用每核 2 MiB 的 LTCM、256 bytes/cycle 的既有本地接口以及原读写端口和 DMA 额度。对照复用相同的程序、oracle、网络配置和动态库。固定地址版的调度图含防止静态地址提前重用的依赖边，动态版由分配器和实际访问完成确认管理这部分生命周期。因此端到端差异衡量整套默认调度策略。首 token 延迟从请求启动计到首 token 写入与回报完成。

## 同构建端到端结果

| 输入 | 固定分配首 token（cycles） | 新默认首 token（cycles） | 延迟降幅 | HBM 读变化 | HBM 写变化 | 新默认 LTCM 分配峰值 |
|---|---:|---:|---:|---:|---:|---:|
| S512 | 5,142,418 | 4,725,871 | 8.10% | −84.42 MiB | +7.56 MiB | 88.66% |
| S1024 | 10,213,672 | 9,373,617 | 8.22% | −149.93 MiB | +43.05 MiB | 87.74% |

两种长度分别验证 14,489 和 53,401 个张量，固定分配和新默认均全部逐位一致，KV 精确校验和架构审计也全部通过。LTCM 峰值为每 4,096 cycles 采样一次的物理页分配占用。全图推广后的元数据与模拟输入逐字节一致，40 个单元测试通过。 [S512 汇总](s512/summary.json) · [S1024 汇总](s1024/summary.json)

## 运行时覆盖

| 路径 | S512 | S1024 |
|---|---|---|
| Q、K、V | 96 个 GEMM 生成 A 块依赖 | 96 个 GEMM 生成 A 块依赖 |
| Wo | 32 个生成 A 块依赖，13 个在全部依赖完成前调度 | 32 个生成 A 块依赖，14 个在全部依赖完成前调度 |
| Gate、Up | 512 个 GEMM 生成 A 块依赖 | 1,024 个 GEMM 生成 A 块依赖 |
| SwiGLU → Down | 16 组跨核、32 个消费者按块确认并提前调度 | 32 组同核交接分窗复用，32 个消费者提前调度并延后申请 C |
| QK、PV、Softmax、LM Head | Attention 自身的片上交接或 GEMV 路径 | Attention 自身的片上交接或 GEMV 路径 |

两个长度的 Q、K、V、Gate 和 Up 在本轮均于完整依赖满足之后调度。每个长度核对了 4,096 个 Down A tile，写入确认均早于或等于读取确认。S1024 的 C 工作区有 32 次成功准入，遇到页不足的任务从第一次拒绝到分配可见最多等了 161 cycles。 [S512 写入与读取确认](s512/default/trace.csv.ltcm.csv.peer_tiles.csv) · [S1024 C 准入记录](s1024/default/c_admissions.csv)

S512 与 S1024 的按时间采样数据随结果保留。临时 HBM 镜像已经删除，oracle 以硬链接复用，实际输出和驻留采样用逐字节复验的压缩差分保留。 [S512 LTCM 占用](s512/default/ltcm_occupancy.csv) · [S1024 LTCM 占用](s1024/default/ltcm_occupancy.csv)
