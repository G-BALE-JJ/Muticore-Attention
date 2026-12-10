# Down C 跨 SRAM 保护

`--consumer-admission --split-c-protection` 先用现有 TE 私有 C 接口尝试独占 64 KiB，再以同一 LTCM 事务接纳 A 窗和保护剩余的 FP32 部分和。对于 S1024 的 32 个 C tile，前 4 个由 TE 私有区保证，后 28 个由 LTCM 的 112 页和 1 个目录项保证。申请仍保留 DMA 余量。私有 SRAM 不可用时按原有 128 页保证 C。LTCM 事务失败时撤销私有区占用，生产者再按原回退路径写出。

Down 认领 LTCM 保护页后启动。前 4 个 tile 继续使用 TE 的现有端口和读写时序，后 28 个紧凑存入 LTCM。启动后保留既有的 K 窗顺序、FP32 部分和与 FP16 输出边界。TE 私有区在 GEMM 完成时释放。两块 SRAM 均使用系统现有容量和端口。

Verilator 用 112 页保护测试竞争的输出申请及 DMA 落地和 ACK 回收，覆盖有在途借用时拒绝认领及回收后认领。4 段和 8 段分别与 SST 重放对齐 5,262 和 5,273 个事件，核对了 4,443 和 4,451 次物理页归还。42 项 Python 回归通过。

## 同构建整图结果

| S1024 指标 | 标准调度对照 | 128 页保护 | 112 页 + 私有 SRAM 保护 |
| --- | ---: | ---: | ---: |
| 首 token（cycles） | 9,086,017 | 9,169,395 | 9,137,555 |
| LTCM 平均已分配占比 | 44.34% | 44.52% | 44.55% |
| LTCM 已发布驻留占比 | 22.49% | 22.36% | 22.89% |
| 调度器页拒绝 | 840 | 864 | 816 |
| 调度器目录拒绝 | 382 | 100 | 114 |
| DMA 页落地等待（worker·cycles） | 0 | 5,452,546 | 5,148,395 |
| HBM 逻辑读写合计（MiB） | 2,619.63 | 2,612.77 | 2,607.86 |
| 输出回退到 HBM | 945 | 669 | 651 |

拆分保护组的 32 笔 C 承诺全部匹配 112 页认领，认领先于对应 Down 派发且全部退休。认领路径没有页、目录或段拒绝。两层共 96 笔下一 A 窗均获批。相对 128 页保护组，首 token 提前 31,840 cycles（0.35%），未借出的保护页占用从 6.47% 降至 5.55%，DMA 页落地等待减少约 5.58%。相对标准调度对照，首 token 仍延后 51,538 cycles（0.57%）。DMA 页落地等待为各核累计计数，可能重叠。 [S1024 汇总](../experiment/results/ltcm_split_c_protection_20261210/s1024-summary.json)

前驱输出会使用释放出的容量。典型情况下，128 页保护组已分配 368 页，112 页组已分配 384 页，两组都只余 16 个普通页。下一块 16 页输出仍会因必要的单页 DMA 余量被推迟或回退。只压缩 16 页保护额度无法消除这类竞争。

按 KV commit 末任务至 Attention 末任务采样，S1024 拆分保护组两层 LTCM 平均已分配占比为 11.40% 和 24.16%，已发布驻留占比为 5.13% 和 18.57%。标准调度对照分别为 11.38%、24.22% 和 5.14%、18.60%。拆分保护的新增有效驻留集中在 FFN，Attention 基本持平。该开关作为实验候选。

S512 未触发窗口 C 拆分。原工作区准入收益复现，页拒绝 603 → 30，目录拒绝 23 → 15，首 token 4,689,167 → 4,514,295 cycles（−3.73%），已发布驻留 5.58% → 6.80%。两层 Attention 分配占比仍为 9.17% 和 12.56%。五组使用相同构建，各长度任务图相同，逐位验证分别覆盖 14,489 和 53,401 个张量，KV 精确，架构审计和 LTCM 归还检查通过。 [S512 汇总](../experiment/results/ltcm_split_c_protection_20261210/s512-summary.json)

## 复算

从仓库根目录运行。省略 `--split-c-protection` 得到同构建的完整 LTCM 保护组，继续省略 `--consumer-admission` 得到标准调度对照组。每组使用独立输出目录。S512 将长度和两处输入路径改为 512。

```bash
export LD_LIBRARY_PATH="/local/packages/dramsim3${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
HYBRID_REPLAY_IMAGE=experiment/results/ltcm_exchange_window_20261129/s1024-reused/program.bin \
GOLEM_LTCM_SAMPLE_OCCUPANCY=1 python3 experiment/ltcm_geometry.py \
    --prompt 1024 --source experiment/results/ltcm_prefill_only_20261127/s1024-source \
    --compact-artifacts --rtl-timing --share-residual-entries --consumer-admission --split-c-protection \
    --out experiment/results/ltcm_split_c_protection_replay/s1024-split
archive=experiment/results/ltcm_split_c_protection_20261210
python3 "$archive/analyze.py" "$archive"/s1024-{control,protected,split}
```
