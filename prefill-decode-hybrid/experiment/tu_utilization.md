# TU 利用率与矩阵维度

由真实 TU compute 区间统计；同构建重跑全部五例，输出逐位验收通过，阶段延迟与原验收一致。
每 worker 64 TU，每 TU 64 CU；一个 CU 在当前配置下每 cycle 处理一个 K 元素的 MAC。
TU 时间利用率 = Σ(参与 TU 数 × MAC 区间周期) / (worker 数 × 64 × 阶段周期)。
包含整个阶段的 HBM/NoC、SFU、装载、排空及空闲时间；不把整个 GEMM 任务时长当作 MAC 时长。
任务 MAC / 峰值 = Σ(M×N×K) / (worker 数 × 64 × 64 × 阶段周期)。
此 MAC 数去掉 N/K 补零，但包含实际计算后被 causal mask 屏蔽的 score，不等于仅因果下三角的必要操作数。

| Worker | Prompt / Decode / 层数 | Prefill TU 时间利用率 | Decode TU 时间利用率 | Prefill 任务 MAC/峰值 | Decode 任务 MAC/峰值 |
|---|---|---|---|---|---|
| 4 | 17 / 2 / 1 | 0.5320% | 0.0853% | 0.5021% | 0.0809% |
| 8 | 65 / 2 / 1 | 0.7436% | 0.0419% | 0.7428% | 0.0392% |
| 12 | 17 / 2 / 1 | 0.1797% | 0.0284% | 0.1696% | 0.0270% |
| 16 | 9 / 3 / 2 | 0.0759% | 0.0221% | 0.0709% | 0.0207% |
| 12 | 17 / 3 / 1 | 0.1949% | 0.0246% | 0.1397% | 0.0181% |

前四例 hidden=256、4 Q heads、2 KV heads、head_dim=64、FFN=256、vocab=128；
第五例 hidden=192、12 Q heads、3 KV heads、head_dim=16、FFN=256、vocab=128。
这些是合成小模型的功能/时序验收形状，当前结果不能代表大矩阵利用率。

以 S 表示本阶段输入 token 数，L 表示有效 KV 长度，主用例各矩阵形状：

| 算子 | A | B | 输出 |
|---|---|---|---|
| Q / Wo / Gate / Up / Down | S×256 | 256×256 | S×256 |
| K / V | S×256 | 256×128 | S×128 |
| 单 head QK | S×64 | 64×L | S×L |
| 单 head PV | S×L | L×64 | S×64 |
| LM head，Prefill 仅最后一行 | 1×256 | 256×128 | 1×128 |

Prefill 的 S 为 prompt 长度；Decode 每步 S=1，L=prompt+step，step 从 1 开始。
Attention 按最多 64 query × 64 key 分块，完全被 causal mask 遮蔽的块不提交。
矩阵维度为逻辑形状，生产路径的物理权重按转置布局保存。

当前一个 token 行使用一个 TU，输出 N 的一块使用该 TU 的 64 CU，K 按 64 分块。
因此 Decode 的 M=1 并不意味着 TU 内只有一个 CU 工作，但每个任务只启动 1/64 的 TU。
当前 Decode 拆 N tile 到不同 worker，尚未将独立 N tile 分派给同一 worker 内更多 TU。
