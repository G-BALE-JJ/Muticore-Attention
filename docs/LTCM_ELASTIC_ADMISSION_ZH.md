# Prefill 工作区按生命周期复用

`--consumer-admission` 使用每核 2 MiB SRAM、512 个 4 KiB 页、64 个目录项和每项最多 8 段。整图对照也启用兼容残差合并，采用相同程序、任务依赖和 RTL 校准时序。

## 规则

- **前后任务的预算按生命周期计算。** 同核两笔主 GEMM 有已验证的 A 交接时，A 只计一份。随当前事务分配且在主任务退休时关闭的 B、C 和 cohort 工作区，可抵扣后继同用途、同等或更小的试算请求。已分配的后续工作区也计入已有承诺。后继仍在实际释放后正常申请。
- **同一消费者的双缓冲按实际重叠计算。** Down 已启动后，下一 A 窗按可用页、目录项和在排队的 DMA 需求试算。该窗口在当前 Down 结束前关闭，因此省去下一笔主 GEMM 的工作区试算。双缓冲凑不齐时，等待当前窗的最后一次读确认，再复用其存储。记录有过容量延期的窗口数。
- **短期工作区可以使用已保护的物理页。** 分配器支持在同一事务内申请普通页和受保护页。运行时仅对同核、确认必在 C 消费者前退休的主 GEMM 开放借用，且借用对象只能是 B、C 或 cohort 临时工作区。借用消耗正常目录项。借出期间持续保留消费者的目录额度。借用对象在最后一次访问确认后逐页归还，C 在全部归还后认领原先保护的页。
- **兼容对象分配时合并。** 组内块的相邻布局和读者兼容条件由现有任务图验证，每组最多 4 块。分配时合并可减小长寿命残差跨层驻留时的目录需求。组内数据分别发布，最后一块结束使用后归还共享目录项。

借用沿用原有试算位图和分配事务，RTL 增加一个借用标志、已借出页计数及事务中的试算计数。借用中的页保留真实映射。DMA 和其他普通分配继续只从普通可用页选取。扩展请求和试算描述符沿用原有路径。

## 逐拍验证

Verilator 覆盖混合普通与借用描述符、事务失败回滚、借用页真实地址翻译、关闭后还有在途访问时拒绝 C 认领、最后一次确认后逐页归还及原页认领。4 段与 8 段分别重放 4,732 和 4,743 个事件，核对 3,930 和 3,938 次物理页归还的页号与周期。42 项 Python 回归通过。

## 页拒绝的区别

S512 新策略的 30 次调度器页拒绝中，27 次是 FFN 的整组申请在扣除已分配页后确实放不下，另外 3 次只差 DMA 余量。整个 Prefill 的片上驻留读取从 132.32 MiB 增至 156.08 MiB，已分配占比略降。这些指标分别反映了消费者实际读取与物理占用。

中间版本已支持前驱借用 C 页和提前合并目录，但仍为同一 Down 的下一 A 窗保留后续 GEMM 工作区。S1024 报出 15,321 次下一 A 窗页拒绝。样例中 142 页未分配，下一窗只需 64 页，但下一 GEMM 的试算再加 96 页，使请求被拦下。归还不同的 DMA 落地页也会触发同一窗口再次申请。最终版从窗口发起条件和工作区生命周期同时处理这两项。 [中间版本整图数据](../experiment/results/ltcm_elastic_admission_20261210/s1024-summary.json)

## 同构建整图验收

| 指标 | S512 对照 | S512 候选 | S1024 对照 | S1024 候选 |
| --- | ---: | ---: | ---: | ---: |
| 首 token（cycles） | 4,689,167 | 4,514,295（−3.73%） | 9,086,017 | 9,169,395（+0.92%） |
| 平均已分配 SRAM | 38.62% | 38.52% | 44.34% | 44.52% |
| 平均已发布驻留 SRAM | 5.58% | 6.80% | 22.49% | 22.36% |
| 调度器页拒绝 | 603 | 30 | 840 | 864 |
| 调度器目录拒绝 | 23 | 15 | 382 | 100 |
| 输出回退到 HBM | 402 | 16 | 945 | 669 |
| HBM 逻辑读写合计（MiB） | 1,601.17 | 1,554.42 | 2,619.63 | 2,612.77 |
| DMA 页落地等待（worker·cycles） | 0 | 7,639 | 0 | 5,452,546 |

首 token 从请求开始计至写回确认。已分配按实际物理页计算，已发布驻留是采样的消费者可见数据字节。 DMA 落地等待按各 worker 求和，时间可重叠，独立于调度器拒绝计数。四组张量逐位通过，检查项分别为 14,489 和 53,401。KV 精确，架构审计和分配、关闭、物理页清空检查通过。 [S512 数据](../experiment/results/ltcm_lifetime_admission_20261210/s512-summary.json) · [S1024 数据](../experiment/results/ltcm_lifetime_admission_20261210/s1024-summary.json)

S1024 的 96 次下一 A 窗请求全部获批，容量延期计数为 0。32 笔 C 承诺全部认领。临时工作区借用获批 1,248 个描述符，借用贡献了实际 SRAM 占用的 0.95 个百分点。未借用的 C 保护页仍锁住 6.47 个百分点的 SRAM 容量时间。

S1024 剩余 864 次调度器页拒绝中，有 848 次出现在存在 C 保护的前驱事务，余下 16 次出现在后续工作区试算。典型单核已有 368 页分配，由 C 保护另外保留 128 页，普通空闲只剩 16 页。此时 B、C 和 cohort 临时工作区能借页。一块需要 16 页的输出仍需使用普通页，再加 1 页 DMA 余量便超出。借用规则只允许消费前确定退休的工作区，保留了持续存活的输出和 DMA 对普通页的争用。

首 token 变动沿任务时间线传播。S512 第二层 Down 提前 195,594 cycles，S1024 第一、二层 Down 分别推迟 46,938 和 50,068 cycles。按 KV commit 末任务至 Attention 末任务采样，候选 S512 两层平均占用 9.17% 和 12.56%，S1024 为 11.40% 和 24.22%，与对照接近。候选 FFN 对应区间从 Attention 后残差到 FFN 后残差，平均占用 64.06% 至 67.70%。

S512 的改善覆盖页拒绝、HBM 流量和首 token。S1024 的目录拒绝及 HBM 回退有下降，页拒绝和首 token 仍高于对照，且 DMA 落地出现页等待。候选继续以实验开关发布。达到两种长度的整图目标仍需缩短 C 承诺占用普通分配空间的时间，并让 Attention 可用容量承载真正来得及消费的输入。

## 复算

在 LLM 仓库根目录执行。对照省略 `--consumer-admission`，S512 将长度及两个输入路径的形状改为 512。逐拍回归沿用 LTCM 校准文档中的 Verilator 和 SST 重放命令。 [校准命令](LTCM_RTL_CALIBRATION_ZH.md)

```bash
export LD_LIBRARY_PATH="/local/packages/dramsim3${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
HYBRID_REPLAY_IMAGE=experiment/results/ltcm_exchange_window_20261129/s1024-reused/program.bin \
GOLEM_LTCM_SAMPLE_OCCUPANCY=1 python3 experiment/ltcm_geometry.py \
    --prompt 1024 --source experiment/results/ltcm_prefill_only_20261127/s1024-source \
    --compact-artifacts --rtl-timing --share-residual-entries --consumer-admission \
    --out experiment/results/ltcm_lifetime_admission_replay/s1024-lifetime
archive=experiment/results/ltcm_lifetime_admission_20261210
python3 experiment/results/ltcm_elastic_admission_20261210/analyze.py \
    "$archive/s1024-control" "$archive/s1024-lifetime"
```
