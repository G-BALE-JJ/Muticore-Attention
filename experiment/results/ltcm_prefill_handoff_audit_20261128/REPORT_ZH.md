# 全图 Prefill 片上交接适配审计

扫描 S512 与 S1024 的真实基线任务，分别为 16,849 和 53,969 个任务。按生产和消费的张量字节范围找出数据边，再核对两端 worker、已观测的本地输出发布，以及首 token 最晚前驱链。相同生产片被同一个目的核多次读取时，表内按有效字节去重。各行独立统计，跨连续中转边的字节可重复出现。数字表示现有映射下每条边所需的逻辑搬运量，实际 NoC 字节、准入率和 TTFT 需要运行验证。[复算脚本](scan.py) · [精确字节和边数](edge_audit.json)

| 数据交接 | S512 跨核 MiB | S1024 跨核 MiB | 适配方式 |
|---|---:|---:|---|
| Embedding → RMSNorm 和残差 | 2.8125 | 3.75 | 按已产生的行交付。原始行可能有早期归一化和晚期残差读者，需分别管理生命周期。Embedding 当前需要接入驻留生产接口 |
| RMSNorm 1 → Q/K/V | 4 | 0 | 同一个目的核的 Q/K/V 共用一份。S1024 可沿用同核驻留 |
| Q → RoPE Q、K → RoPE K | 2 / 0.5 | 0 / 0 | 传读者实际使用的 head/行范围。S1024 两条边使用同核驻留 |
| RoPE Q → QK | 3.75 | 7.5 | 向负责 query band 的 Attention worker 交付，只读片保持到该 band 的最后一个 QK 读者用完 |
| QK score、Softmax P/scale、PV 与在线累加状态 | 0 | 0 | 现有 head/query band 同核映射。score、P 和 scale 维持各自的读者及写 ACK；原地覆盖需满足单读者条件 |
| Attention 最后状态 → head 输出 → Attention 汇合 → Wo | 3.75 / 3.5 / 7.5 | 7.5 / 7.5 / 7.5 | 复用跨核接收与多源拼装。可先在现有汇合边接入，之后评估将只做布局搬运的中间 copy 交给对端落地 |
| Wo → 残差加法 | 2 | 0 | 在读者侧落地所需输出条带，与另一条残差输入分别确认 |
| RMSNorm 2 → Gate/Up | 4 | 0 | 单份接收副本供两条投影，保留现有权重复用 |
| Gate/Up → SwiGLU | 0 | 0 | 同核双输入交接，在 Gate 和 Up 对应片都可见后执行 SwiGLU |
| SwiGLU → Down | 16 | 0 | S512 复用已试验的双核交换，S1024 统一使用本地准入与读取 |
| Down → 残差加法 | 2 | 0 | 直接交付列条带。S1024 有 8 MiB 同核逻辑数据，基线这批 Down 输出均未观测到驻留发布，同核仍需解决输出准入 |
| 残差输出 → 后续归一化和残差读者 | 4 | 0 | 追踪每个目的核和本地的全部读者。将早期读者结束与跨 Attention/FFN 的残差读者结束分开计 |
| FinalNorm → LM head | 60 KiB | 60 KiB | 最后一行 4 KiB 被 16 个 worker 读取，15 个远端目的核。每核一份，由本核的 logits 分块共用 |
| Logits → Argmax | 234.5 KiB | 234.5 KiB | 维持当前 Argmax 的依赖和顺序，向消费者落地所需片段。对分布式 Argmax 单独验证数值语义 |

单位为 MiB，表内显式标 KiB 的两行除外。Attention 汇合到 Wo 在两个长度的最晚前驱链上都出现两次。中间状态全部同核的结论只覆盖查询带内的 score、P/scale、PV 和在线累加；跨查询带的 Q 交接及最终汇合另计。[任务链和读取范围](edge_audit.json)

K/V 有两种用途。K/V 生产到本次 Attention 读者可以建立片上可读副本，持久 KV 仍按当前契约写入 HBM 并完成提交。该路径要保持缓存版本、提交顺序和 KV 精确校验。固定权重、词嵌入表和输入 prompt 来自独立 backing，并可使用既有预取和权重共享。最终 token 沿请求输出接口发布。[KV 提交](../../../src/sst/elements/golem/hybrid/hybridRuntime.cc#L2232)

## 可共享的机制

Planner 为一个生产输出的字节范围登记生产者、每个目的 worker、该核读者及布局。运行时用现有页分配器检查产出空间、目的端落地和后续工作区。生产写 ACK 发布本地版本，必要时由 NoC 分片发送，接收写 ACK 发布该核副本。每核最后一个读者完成且访问排空后释放。可选驻留的回退在生产前决定。GEMM、SFU 和最终汇合分别声明可消费的布局，通用读取路径处理余下的拼接。当前原型将这些职责写在固定形状的 SwiGLU → Down 路径中，抽取通用接口时要保留现有权重共享和算术顺序。[现有跨核原型](../../../src/sst/elements/golem/hybrid/hybridRuntime.cc#L1197) · [当前同核查询路径](../../../src/sst/elements/golem/hybrid/hybridRuntime.cc#L642)

全图准入还需处理重用和竞争。同一目的核只落地一份供多个读者复用。长寿命残差和大 fan-out 副本的预算按实际读者关闭时间计算。S512 跨核原型曾把峰值推到 496/512 页，并伴随 Gate/Up 回写增长。候选按消费者就绪、各核页和目录余量及最小工作区选择路径。对端到端行为，以 S512、S1024 纯 Prefill 把共用机制一次接入 Attention 汇合、RMSNorm fan-out、残差、FFN 和 FinalNorm 交接，再对照 TTFT、HBM 读写、按时可读字节、页归还和实际 NoC 负载。当前报告提供任务图证据，跨边联合调度还需全图实验验证。[跨核实验及占页代价](../ltcm_peer_activations_20261128/REPORT_ZH.md)
