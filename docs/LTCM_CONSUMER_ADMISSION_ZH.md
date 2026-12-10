# Prefill 消费者工作区准入

本文记录 `--consumer-admission` 第一版的结果。第一版使用每核 512 个 4 KiB 页、64 个目录项和每项最多 8 段。对照也开启残差目录合并，采用相同的模型参数、任务图和 RTL 校准时序。整图比较两种容量约束下的拒绝、实际驻留、HBM 流量和首 token 延迟。

## 第一版规则

- 准入器对照后续 GEMM 与当前 GEMM 的 A 复用关系。满足图上的交接条件时，只预算一份 A。
- 每个 worker 最多保护一笔延后分配的 C 工作区。A 输入窗口和相关工作区通过 `Protect` 在同一事务获批，C 使用试算出的物理页集合和一个目录项额度。C 消费者实际启动时用 `Claim` 创建可用句柄。保护无法建立时，生产者可在写入前选择既有 HBM 路径。
- 页和目录项分别统计可分配量。关闭对象经过访问确认后逐页回收，最后一页归还时该目录项才可用。等待工作区的申请在对应资源数量增加后重试。
- 常规输出先使用独立目录项。已有兼容组且合并一项就能满足当前目录预算时，若页预算也满足，尝试扩展已有项。组最多 4 块，沿用静态候选的布局及读者检查和管理器的段数限制。

第一版对待启动的 C 使用明确的物理页保护。已经归还的页才进入可分配量，保护集合保留到消费者认领，期间的申请从余下的页里分配。该实现用于测量固定保护的容量代价，尚未给保护集合加入短期借用。

## 校验

RTL 用 `available_pages` 和 `available_entries` 分别返回可分配量，`progress_pending` 标识已提交的消费者保护。Verilator 的定向测试覆盖 A 与 C 的一次性准入、受保护页上的竞争拒绝、DMA 余量、C 认领与逐页归还。4 段和 8 段配置分别与 SST 匹配 4,202 和 4,213 个事件，以及 3,417 和 3,425 次物理页归还的页号与周期。

## 同构建整图结果

| 指标 | S512 对照 | S512 候选 | S1024 对照 | S1024 候选 |
| --- | ---: | ---: | ---: | ---: |
| 首 token（cycles） | 4,689,167 | 4,875,962（+3.98%） | 9,086,017 | 9,290,785（+2.25%） |
| SRAM 平均已分配占比 | 38.62% | 36.29% | 44.34% | 41.79% |
| SRAM 平均已分配或保护占比 | 38.62% | 36.29% | 44.34% | 49.10% |
| SRAM 平均已发布驻留占比 | 5.58% | 6.49% | 22.49% | 19.87% |
| 调度器页拒绝 | 603 | 202 | 840 | 1,123 |
| 调度器目录拒绝 | 23 | 28 | 382 | 5,269 |
| 输出回退到 HBM | 402 | 121 | 945 | 3,845 |
| HBM 逻辑读写合计（MiB） | 1,601.17 | 1,573.30 | 2,619.63 | 2,696.81 |

分配与保护以每核物理页和周期为权重。发布占比使用采样的已发布驻留字节，表示对消费者可见的驻留数据。拒绝按调度器事件计数，包含重试。直达 DMA 落地另计，S1024 的目录落地等待由 18,869 增至 777,405 worker·cycles。

按 KV commit 末任务到 Attention 末任务的区间，候选 S512 两层的已分配占比为 9.20% 和 12.62%，已发布驻留占比为 4.67% 和 8.21%。候选 S1024 对应为 11.42% 和 23.84%，已发布驻留占比为 5.14% 和 18.24%。按 Attention 后残差到 FFN 后残差的区间，候选 S512 两层的已分配占比为 53.17% 和 63.90%，S1024 为 59.39% 和 62.94%。这些区间指标使用周期采样。

四组在相同 SST 构建下完成。S512 的 14,489 项及 S1024 的 53,401 项张量逐位匹配，KV 精确、架构审计通过，所有已分配 LTCM 对象均关闭且页均清空。42 项 Python 回归通过。候选保留在实验开关下。 [S512 汇总](../experiment/results/ltcm_consumer_admission_20261210/s512-summary.json) · [S1024 汇总](../experiment/results/ltcm_consumer_admission_20261210/s1024-summary.json)

## S512 整图归因

启用 A 交接抵扣后，271 笔采用较小工作区预算的获批事务在下一笔同核 GEMM 观察到 A 复用命中。整图页拒绝从 603 次降至 202 次，HBM 逻辑读写合计减少 27.87 MiB。首 token 由 4,689,167 延至 4,875,962 cycles（+3.98%）。

第一层 Attention 的尾任务保持在 604,722 cycles，Gate 和 Up 的尾任务分别提前 45,332 和 48,220 cycles。worker 4 的片上交接申请有 320 页可用，本次需要 288 页，后续工作区试算需要 32 页，另需 1 页 DMA 余量。拒绝使该交接组的两笔 Down 都回退到 HBM。任务 8464 的取数阶段由 42,733 增至 334,321 cycles，第一层 Down 的尾任务推迟 244,297 cycles，第二层 Attention 的尾任务推迟 235,806 cycles。S512 没有触发延后 C 页保护。

## S1024 容量与目录压力

每笔被保护的 C 需要 128 页，占该核 SRAM 的 25%。32 笔保护全部由对应消费者认领。以批准到认领的周期计，单笔锁页持续约 133 万至 139 万 cycles，贡献了整图 7.31 个百分点的容量占用。这段时间内，其他申请只能使用余下的页，消费者在认领后才取得 C 句柄。

跨层残差在每个 worker 上有 16 个块。按即时目录压力合并时，形成这些块的时刻目录项充足，16 块取得 16 项。对照将它们放入 4 项。到下一层产生临时对象时，候选出现 1,546 次物理目录满拒绝，拒绝处未分配页的中位数是 359 页。第二层 Attention 尾任务推迟 169,746 cycles，整图 HBM 逻辑读写增加 77.18 MiB。合并时机需要结合对象的剩余生命周期和预期同时存活的描述符数量。

## 复算

在仓库根目录运行。对照组省略 `--consumer-admission`，输出到独立目录。S512 更换长度和输入路径。

```bash
export LD_LIBRARY_PATH="/local/packages/dramsim3${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
HYBRID_REPLAY_IMAGE=experiment/results/ltcm_exchange_window_20261129/s1024-reused/program.bin \
GOLEM_LTCM_SAMPLE_OCCUPANCY=1 python3 experiment/ltcm_geometry.py \
    --prompt 1024 --source experiment/results/ltcm_prefill_only_20261127/s1024-source \
    --compact-artifacts --rtl-timing --share-residual-entries --consumer-admission \
    --out experiment/results/ltcm_consumer_admission_replay/s1024-consumer
archive=experiment/results/ltcm_consumer_admission_20261210
python3 "$archive/analyze.py" "$archive/s1024-control" "$archive/s1024-consumer"
```
