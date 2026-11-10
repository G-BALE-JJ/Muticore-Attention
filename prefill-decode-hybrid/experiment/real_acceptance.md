# 真实 NoC / HBM 端到端验收

使用独立实验区源码及同一批动态库。所有延迟单位为 **cycle**；worker/manager/GM 为 1 GHz，1000 SST ticks/cycle。

| Manager / Worker | Prompt | 层数 | Decode 步数 | Prefill / TTFT | Decode 合计 | TPOT（均值） | 总延迟 |
|---|---|---|---|---|---|---|---|
| 1 / 4 | 17 | 1 | 2 | 83452 | 65677 | 32838.5 | 149129 |
| 2 / 8 | 65 | 1 | 2 | 113898 | 71542 | 35771 | 185440 |
| 3 / 12 | 17 | 1 | 2 | 82367 | 65684 | 32842 | 148051 |
| 4 / 16 | 9 | 2 | 3 | 154786 | 183440 | 61146.7 | 338226 |
| 3 / 12 | 17 | 1 | 3 | 61299 | 91389 | 30463 | 152688 |

第五行为 12 Q heads / 3 KV heads / head_dim=16 的动态 Attention 验收，其余为 4 / 2 / 64。
所有中间张量、输出 token 与同址 KV Cache 对独立参考逐位一致；四个 HBM stack 均有真实 Ramulator2 读写命令。
4 与 12 worker 的相同输入逐位一致；真实内存与接口模型逐位一致，未据此比较性能。

## 统计边界

- 起点：HBM 中的 prompt token ID 被请求接纳；计入实际 embedding 读取和全部 manager→worker 网络下发。
- TTFT：起点到首个 greedy token 的 HBM 写 ACK 且 manager 收到完成消息。
- Decode：首 token 到最后 token；含一次全 worker 模式切换与 ACK，每步单独记录。
- N 个 Decode 步产生 N 个后续 token，加上 Prefill 产生的第一个，共 N+1 个；TPOT = Decode 合计 / N。
- 总延迟 = TTFT + Decode 合计 + 最终排空；不累加并行 worker 的任务耗时。
- `phases.csv` / `performance.json` 单独记录两阶段及各 Decode 步的延迟、HBM 有效负载字节、任务数和 reuse-window；`stats.csv` 为全程组件计数。

## 同构建网络敏感性检查

仅将 NoC 链路/交叉开关带宽从 100GB/s 调整为 25GB/s，首项用例总延迟从 149129 增至 316142 cycle，输出逐位一致。其余硬件及数值规则相同。

## 范围

这是小规模合成模型的架构仿真验收，未运行预训练 LLM 权重。保留实际 TU/TE/FP16 SFU、有限 GM、Merlin、目录控制器和 Ramulator2；CPU 指令、tokenizer、初始权重载入，以及运行时 gather/swizzle 和 greedy 比较指令本身尚无独立执行延迟模型。
初始化在计时前完成，计时包含运行中全部权重读取。未声称真实大模型服务延迟或吞吐已验收。
详细每步数据、链路计数、数值检查及动态库 SHA256 见 `real_acceptance.json`；各用例原始证据在 `experiment/results/`。
