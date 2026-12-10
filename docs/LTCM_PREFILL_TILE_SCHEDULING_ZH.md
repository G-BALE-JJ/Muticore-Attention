# 以 tile 就绪驱动的 Prefill 调度

## 联合策略

在标准纯 Prefill 的 S512 和 S1024 上，以首 token 延迟为目标。候选由 `--prefill-tile-scheduling` 启用。现有 K/V 预取、延迟跨核副本和同核 Down 的下一窗申请共用每 worker 的调度轮次。调度读取真实 tile 就绪、消费者预计用数时间、可用 DMA 额度和下一任务工作区。优先比较预计用数时间与填充时长的差值。每轮每 worker 最多授予一种候选。

- 延迟跨核副本仍以源发布后的真实数据为依据。允许第一个输入 tile 已确认、可启动的 GEMM 进入副本调度。
- 当首个当前窗 tile 已被完整写入且下一窗有可运行的生产者时，下一窗可以参与同一次仲裁。申请时检查后续 GEMM 工作区，已有必要时也为 Down 的 C 部分和保留空间。等待同一生产者期间，仅在累计回收达到一窗页数后重试，或转到另一已就绪的生产者。
- 生产者按真实写 ACK 发布 tile。Down 的启动和运算顺序使用现有 DAG。当前窗在最后一次实际读 ACK 后归还，下一窗仍可复用既有槽。

实验采用标准配置的 LTCM 硬件资源、页和目录限制、DMA 额度和计算端口。首批权重预取使用标准配置，依据上一轮成对试验的端到端结果采用默认关闭。 [上一轮预取仲裁对照](LTCM_PREFILL_COORDINATED_LOOKAHEAD_ZH.md:15)

## 整图结果

| 指标 | S512 标准 | S512 候选 | S1024 标准 | S1024 候选 |
| --- | ---: | ---: | ---: | ---: |
| 首 token（cycles） | 4,669,325 | 4,664,348 | 9,118,270 | 9,208,758 |
| 首 token 变化（cycles） | — | −4,977（−0.11%） | — | +90,488（+0.99%） |
| HBM 逻辑读取（B） | 1,616,282,624 | 1,617,020,928 | 2,703,649,280 | 2,703,936,000 |
| HBM 逻辑写入（B） | 69,888,516 | 70,363,652 | 132,672,004 | 133,892,612 |
| LTCM 已分配占比 | 38.84% | 38.90% | 43.93% | 43.91% |
| LTCM 已发布驻留占比 | 5.61% | 5.64% | 22.30% | 22.30% |
| 首个读者派发前已发布的延迟副本 | 489 | 525 | 325 | 302 |

S512 的第二层 PV、Wo、Gate、Up、Down 和最终 RMSNorm 的末任务分别推迟 3,432、5,890、5,422、7,101、5,570 和 6,217 cycles。LM Head 最晚完成提前 4,963 cycles，首 token 提前 4,977 cycles。S1024 的第二层 PV 和 Wo 分别提前 140 和 2,539 cycles，Gate、Up 和 Down 分别推迟 33,183、31,229 和 31,931 cycles，最终 RMSNorm 推迟 12,181 cycles，LM Head 最晚完成推迟 90,490 cycles。任务完成时间用于定位到哪个阶段出现变化。

S1024 的下一窗提前申请共 3,473 次，3,472 次因页不足被拒绝，一次因段限制被拒绝。页不足的事务中，已占页数加上此次 256 KiB 窗口、工作区保护及 DMA 余量，超出每 worker 512 页的范围为 37 至 128 页，中位数为 115 页。按 worker 和生产任务分组，32 组中每组的缺口都随重试时刻变化。worker 14 的任务 26016 申请同一个 64 页窗口时，已占页数曾从 324 变为 407 页，对应缺口从 37 变为 119 页。首版允许按周期或每次回收后重试，S1024 产生了 133,559 次失败的申请。改成由回收量和生产者变化触发后，申请次数减少约 97.4%，提前获批仍为零。 [申请记录](../experiment/results/ltcm_prefill_tile_scheduling_20261209/s1024-reclaim-trigger/trace.csv.admission.csv)

后续分析按 worker 重建占用变化，记录实际分配、最后读 ACK、物理页归还和消费者开始用数的时刻。对每批候选数据，先量出在消费者用数前可实际回收的页数，再评估可提交的批量、目录项与段数。整图对照按一个运行时准入规则覆盖 S512 和 S1024。

最终四组使用相同 SST 构建、对应形状相同任务图和独立参考输出。张量逐位验证、KV 精确校验、架构审计和 LTCM 分配关闭检查均通过。逐个验证了每个 Down 输入 tile 的写 ACK、最后读 ACK 和关闭区间。两组标准运行与上一轮标准的任务轨迹、性能数据和输出映像逐字节一致。保留现有标准配置，候选通过实验选项运行。 [S512 汇总](../experiment/results/ltcm_prefill_tile_scheduling_20261209/s512.json) · [S1024 汇总](../experiment/results/ltcm_prefill_tile_scheduling_20261209/s1024.json)

## 复现

在仓库根目录运行。S512 对应将两个路径和 prompt 中的 1024 改为 512。标准组使用同一个命令，省略 `--prefill-tile-scheduling`，指定独立输出目录。

```bash
LD_LIBRARY_PATH="/local/packages/dramsim3${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
HYBRID_REPLAY_IMAGE=experiment/results/ltcm_exchange_window_20261129/s1024-reused/program.bin \
GOLEM_LTCM_SAMPLE_OCCUPANCY=1 python3 experiment/ltcm_geometry.py \
  --prompt 1024 --source experiment/results/ltcm_prefill_only_20261127/s1024-source \
  --compact-artifacts --prefill-tile-scheduling \
  --out experiment/results/ltcm_prefill_tile_scheduling_replay/s1024-scheduled
```
