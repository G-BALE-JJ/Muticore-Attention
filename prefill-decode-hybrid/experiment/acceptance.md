# 第一版验收（2026-11-03）

已完成独立实验目录的单 request Prefill → Decode 仿真。
计算调用复制源码中的 TU/TE、ReuseWindowGemm、FP16 v4 SFU；权重为确定性合成小模型。
机器可读结果见 [acceptance.json](acceptance.json)，原始数据在 `results/<case>/`。

| manager / worker | Prompt tokens | Decode 步数 | 层数 | 张量逐位一致 | 结果 |
|---|---:|---:|---:|---:|---|
| 1 / 4 | 17 | 2 | 1 | 172 / 172 | PASS |
| 2 / 8 | 65 | 2 | 1 | 272 / 272 | PASS |
| 3 / 12 | 17 | 2 | 1 | 172 / 172 | PASS |
| 4 / 16 | 9 | 3 | 2 | 425 / 425 | PASS |

以上四例使用 head_dim=64、4 Q heads / 2 KV heads、hidden=256、intermediate=256、vocab=128。
12-head 补充用例使用 12 workers、head_dim=16、3 KV heads、17-token Prefill + 3-step Decode，
KV capacity 恰好为 20。482 / 482 张量逐位一致；Prefill 和 Decode 的 Attention 都实际覆盖 worker 0..11。
这些测试不代表真实权重模型的推理质量验收。

验证项：

1. 模式准入与 drain：禁止 busy worker 重复派发、错误 Mode、旧 generation / 重复完成；
   在途 compute/SFU/DMA 未完成时禁止切换。每个 manager 恰有 4 个 worker。
2. Prefill 确实调用 reuse-window，四例记录到 37、81、72、143 个窗口。
   Decode 所有 GEMM 任务的 M=1，对应 68、84、68、198 项 GEMV。
3. 65-token 跨 64-key tile 边界；多层、多步自回归；下一步 embedding 使用实际 greedy token。
4. 每次 KV commit 检查基址不变、追加位置、有效长度和旧前缀摘要；最终整区 K/V 与参考一致，
   未使用 capacity 的哨兵未变化。补充用例覆盖恰好写满末槽。
5. 同样输入在 4 / 12 workers 下的全部 172 个张量逐位一致。worker 数改变了总资源，
   此项只检查正确性，不是同资源性能比较。
6. 原有 reuse-window 的 K 累加、尾块、异步重试、延迟 ACK、阵列 C 所有权回归测试通过。

所有张量按存储 FP16 / FP32 的原始位比较，未放宽阈值。密集投影为原 FP16 MAC，
Attention QK/PV 保持原 FP32 MAC；Attention 的 SFU 与 O 缩放/相加使用 FP16。
新的 64-key online tile 调度有明确独立参考，不声称与原 8+8 多 tile PV-window 的 O 舍入逐位等价。

`trace.csv` 使用 cycles。报告中的 total_cycles = last_ack_cycle - first_launch_cycle；
模式切换后才开始 Decode，当前四例总计为 218268、472973、350108、746021 cycles。
时间戳按 1GHz / 1ps timebase，即 1000 ticks/cycle。

**测量限制：**内存为四通道、有限队列/带宽的 HBM 接口模型，控制下发也未经过真实 NoC。
这些 cycles 用于重现实验，不代表主工程 Ramulator/NoC 的端到端性能。
下一阶段应接入真实内存与控制网络，固定资源后进行成对测试；多 request 尚未实现。
