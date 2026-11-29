# S512 纯 Prefill 的 SwiGLU 激活跨核交接

S512、H2048、两层、16 workers，使用真实 Merlin/Ramulator2。对照是全图驻留、混合读取及 DMA 落地页逐页复用。候选通过 `--ltcm-peer-activations` 启用，沿用相同任务镜像、DAG、权重映射、模拟器库及硬件配置。TTFT 从请求开始计到首 token 完成。HBM 字节按 Prefill 的逻辑传输计数统计。[复算脚本](compare.py) · [最终配对数据](reuse-budget/summary.json)

Planner 从现有任务识别出 16 组双核 Down。首个 SwiGLU 生产任务发射前为两端申请完整的 1 MiB 激活、B 权重槽和 FP32 部分和工作区，并检查 Gate/Up 的推进空间。两端均获准后，SwiGLU 按 K tile 写本核 LTCM，源端通过本地读取、NoC 消息和接收端本地写完成转发。每条消息 2 KiB，每个生产任务最多 4 片在途。接收端写 ACK 到达源端后完成生产任务。Down 直接使用已有的本地 A 地址入口读 tile，省掉另外一份 A scratch。两个 Down reader 分别关掉本端句柄。申请失败时整组使用原 HBM 路径，已获准的一侧回滚。[任务规划](../../../experiment/dataflow_plan.py) · [运行时](../../../src/sst/elements/golem/hybrid/hybridRuntime.cc)

首次试验中，下一批 Gate/Up 的推进预算再次申请了已经在本核使用的 256 KiB A 窗口，16 组全部因页数回退，TTFT 为 5,125,287 cycles。复测按现有 A 输入复用条件扣除同一输入的重复预算。剩下三组各需 513 页，其中 192 页已经占用，256 页留给新激活，32 页留给 Down 工作区，32 页留给继续推进的 Gate/Up，1 页留给 DMA，超过每核 512 页。关闭选项的两轮对照均复现历史对照的逐条任务轨迹。[第一次数据](summary.json) · [最终准入记录](reuse-budget/s512-peer/trace.csv.admission.csv)

| 指标 | 同构建对照 | 跨核转发 |
|---|---:|---:|
| TTFT cycles | 5,109,650 | 4,956,236 |
| Prefill HBM 读取 MiB | 1,636.23 | 1,574.17 |
| Prefill HBM 写入 MiB | 59.23 | 68.67 |
| SwiGLU HBM 写入 MiB | 16 | 3 |
| 平均 LTCM 占用 | 26.25% | 38.60% |
| 单 worker 峰值页数 | 343 | 496 |
| 单 worker 峰值目录项 | 53 | 53 |
| TU 忙占比 | 19.04% | 19.63% |

TTFT 减少 153,414 cycles（3.00%）。13 组准入并各转发 1 MiB，共 13 MiB NoC 有效载荷。对应 26 个 Down 的 HBM 读取合计从 244.5 降到 160 MiB，A 装载阶段合计从 6,439,074 降到 442 worker-cycles，Down 继续从 LTCM 读实际操作数。Gate/Up 两项 HBM 读取各自保持一致。因为新的驻留工作集与 Gate/Up 输出争用 LTCM，Gate/Up 多写约 21.69 MiB 到 HBM，SwiGLU 增加相同的 HBM 读回量，全图 HBM 写入净增 9.44 MiB。原生 TU 计算忙周期一致。[逐组转发记录](reuse-budget/s512-peer/trace.csv.ltcm.csv.peer.csv) · [算子分项](reuse-budget/summary.json)

两轮四组均通过 14,489 个张量的逐位验证、精确 KV 校验和架构审计，页与目录项全部归还。另有十项任务映射和数据流规划回归通过。复用了已有程序和 oracle，逐字节相同的实测产物共用，清理逐节点 HBM 临时镜像后新增留存约 2.0 GiB。结果保留为显式实验选项。
