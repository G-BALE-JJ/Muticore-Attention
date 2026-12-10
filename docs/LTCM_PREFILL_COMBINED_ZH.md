# Prefill 的 C 保护、权重 DMA 与 Attention 预取联合实验

> **权重直达性能结果已撤回。** 当前实现经 LTCM 管理器翻译后调用 `dma_read_from_host_to_globalmem` 写入 B 槽，没有经过 `localWriteAsync`，因此未建模或验证该 DMA 写入与本地 SRAM 写端口的仲裁和带宽竞争。下文中所有启用权重直达的配置，包括组合配置，其延迟、等待和驻留测量均只作为原始诊断记录，不作为硬件性能结论或优化验收依据。功能正确性检查仍可作为该模拟路径的验证记录。此开关保持非默认，恢复性能结论前需先验证可实现的硬件通路并补齐端口模型，再运行整图实验。

在同一 SST 构建中对 S512 和 S1024 各运行五组。标准调度组启用残差目录合并。其余四组均启用现有的消费者准入与拆分 C 保护，分别运行原供数策略、权重直达、Attention 预取和两项组合。每核保有 2 MiB LTCM、4 KiB 页、64 个目录项、每项最多 8 段和原有 DMA 额度。C 保护与回收沿用已验证的 LTCM RTL 事务及 SST 校准时序。

## 两项供数改动

- `--direct-packed-weights` 让完全按目标布局打包的 64×64 FP16 权重 DMA 到已获批的 B 槽或 cohort 槽，因此数据仍驻留在 LTCM，可由后续 GEMM 从该槽读取。条带按 HBM 页切分，经 LTCM 管理器固定并翻译目标页，所有 DMA ACK 到达后才交给 GEMM 消费。尾块与需要重排的权重使用原路径。实现调用 `dma_read_from_host_to_globalmem`，没有经过 `localWriteAsync`，所以当前模型尚未证明该写入与本地 SRAM 写端口仲裁及带宽竞争一致。以下性能数据是当前 SST 路径的测量，完成端口模型核对前不作为硬件端口时序已验证的结论。
- `--attention-tile-lookahead` 在既有时序预取窗口中，按下一 Attention 消费者的前几个 B tile 考虑预取，优先满足仍有多个读者的 K/V。只在已有 KV 槽空闲时提交，并保持一个推测填充在途，保留原有页、目录、DMA 余量检查。实验任务图的 QK/PV 均为单个 B tile，所以候选范围实际由下一任务的单 tile 构成。

## 整图结果

| 配置 | S512 首 token（cycles） | S1024 首 token（cycles） |
| --- | ---: | ---: |
| 标准调度 | 4,689,167 | 9,086,017 |
| C 保护 | 4,514,295 | 9,137,555 |
| C 保护 + 权重直达（已撤回，仅原始记录） | 4,427,772（−5.57%） | 8,887,078（−2.19%） |
| C 保护 + Attention 预取 | 4,514,295 | 9,168,619 |
| C 保护 + 两项供数改动（含已撤回权重直达，仅原始记录） | 4,427,772 | 8,939,044 |

百分比相对标准调度，首 token 从请求开始计至写回确认。权重直达组相对 C 保护组的首 token 分别提前 86,523 和 250,477 cycles。直达的权重分别为 973,078,528 B 和 1,946,157,056 B。S1024 的 Down 在 B 本地路径上的累计等待由 1,848,684 降至 518,190 worker·cycles，B 获取等待由 1,756,353 降至 1,185,901 worker·cycles。各核等待可重叠。

| 原始诊断记录，权重直达相对标准调度，已撤回 | S512 | S1024 |
| --- | ---: | ---: |
| 调度器页拒绝 | 603 → 30 | 840 → 816 |
| 调度器目录拒绝 | 23 → 12 | 382 → 101 |
| HBM 逻辑读写合计（MiB） | 1,601.17 → 1,554.81 | 2,619.63 → 2,607.63 |
| LTCM 平均已分配占比 | 38.62% → 37.84% | 44.34% → 44.04% |
| LTCM 平均已发布驻留占比 | 5.58% → 6.83% | 22.49% → 22.65% |

S512 权重直达组的普通 DMA 页落地等待从 C 保护组的 7,639 降至 0 worker·cycles。S1024 从 5,148,395 降至 4,986,024 worker·cycles，普通 DMA 的页竞争仍然存在。页拒绝按调度器申请计数，DMA 等待单独计数。

S512 的 Attention 预取候选与对应的保护组任务时间线逐字节一致。S1024 的组合组包含已撤回的权重直达路径，其时间线和指标只保留为原始诊断记录，不用于判断 Attention 预取的整图性能影响。

按 KV commit 末任务到 Attention 末任务采样的权重直达及组合组驻留值属于已撤回配置的原始记录，不用于支持性能或利用率结论。Attention 预取仍为实验选项，权重直达开关保持关闭。

10 组整图的张量逐位、KV 精确、架构和页归还审计均通过，42 项 Python 回归通过。四个 S1024 C 保护组各有 32 笔 112 页认领，均在对应消费者派发前完成，认领路径无页、目录或段拒绝。 [S512 数据](../experiment/results/ltcm_prefill_combined_20261210/s512-summary.json) · [S1024 数据](../experiment/results/ltcm_prefill_combined_20261210/s1024-summary.json)

## 复算

在 LLM 仓库根目录运行。每个长度按顺序传入标准调度、C 保护、仅 DMA、仅 Attention、组合五个目录。

```bash
archive=experiment/results/ltcm_prefill_combined_20261210
bash "$archive/replay.sh" experiment/results/ltcm_prefill_combined_replay
for n in 512 1024; do
    python3 "$archive/analyze.py" "$archive"/s"$n"-{standard,protected,dma,attention,combined}
done
```
