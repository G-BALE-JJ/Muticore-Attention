# Prefill 共用资源的预取仲裁

## 已有工作

标准纯 Prefill 已有按 tile 交接、A 工作区跨算子复用、Gate/Up/SwiGLU 与 Down 的分窗重叠、部分和 C 延后申请、DMA 落地点复用、按消费时机预取 K/V，以及按最后消费确认释放驻留对象。GEMM 内部还有 A/B 的已有槽位流水。它们分别覆盖预取、交接、搬运和回收。

历史上同时启用按消费时机的权重与 K/V 预取时，两种形状分别比只启用 K/V 晚 25,453 和 41,492 cycles，HBM 逻辑读写量完全相同。较早按静态剩余依赖个数触发的首批权重预取还会让数据提前驻留数十万 cycles。 [按消费时机预取实验](../experiment/results/prefill_timed_lookahead_20261204/REPORT_ZH.md) · [按依赖数量预取实验](../experiment/results/prefill_global_lookahead_20261204/REPORT_ZH.md) · [工作集和释放对照](../experiment/results/prefill_memory_policy_20261206/REPORT_ZH.md)

## 本轮候选

每 32 cycles，在同一个 worker 上同时收集三类已具备条件的候选。它们是 Attention K/V、延迟创建的跨核副本、下一 GEMM/GEMV 的首批可预取权重。按“预计消费者还有多少周期需要数据，减去近期实测填充周期”排序，数值小的优先，同分时先试占用字节较少的候选。每个 worker 每轮至多授予一个。调用各路径共用的准入检查，给真实需求留出既有的页、目录项和 DMA 落地额度。依赖、发布、填充与释放仍由实际的任务完成、粒度允许的 tile 确认和 DMA/LTCM ACK 推进。

本轮统一的是上述三类预取的准入决策。GEMM 内已有 A/B 流水、同核 A 窗交接、C 工作区的分配和其他驻留对象的驱逐仍由对应路径管理。首批权重保留当前入口对共享权重、完整 tile 等适用条件。候选运行于 SST Hybrid 调度器，LTCM 管理器 RTL 时序无需重新标定。

## 对照方法

每种形状使用现有标准纯 Prefill 资源和程序，成对比较标准、计时权重与 K/V 独立调度、三类统一仲裁。后两组启用相同的计时权重入口，用于区分新增首批权重预取与改变准入顺序的效果。首 token、HBM 流量、LTCM 已分配和已发布驻留、各类授予数量与关键阶段时间线在同一轮核对。

| 标准布局和时序 | S512 首 token（cycles） | S1024 首 token（cycles） |
| --- | ---: | ---: |
| 标准 | 4,669,325 | 9,118,270 |
| 增加计时权重，独立调度 | 4,669,595（+270） | 9,147,082（+28,812） |
| 三类预取统一仲裁 | 4,669,595（+270） | 9,147,082（+28,812） |

统一仲裁观察到 104 和 5,050 次同一 worker 同一轮有多类候选。两种非标准组的任务退休时间线逐字节相同。S1024 统一仲裁少了 15 次 K/V 预取节流，K/V 按时填充字节和及时发布给首个读者的副本数相同。首批权重有 14 和 15 笔被实际消费，均属 LM Head。S1024 的 15 笔全部及时可用，第二层 Attention、FFN 和最终 RMSNorm 的退休时刻与标准相同，首 token 延迟差出现在 LM Head 尾部。

同形状的三组 HBM 逻辑读写量相同。S512 已分配占用为 38.835% → 38.833%，已发布驻留为 5.610% → 5.610%。S1024 对应为 43.933% → 43.789%、22.296% → 22.226%。六组通过张量逐位验证、KV 精确校验和架构审计，LTCM 分配与释放闭合。两组标准对照与上一轮的性能数据、任务轨迹和输出映像逐字节一致。统一仲裁保留为实验配置。

这次结果将后续设计范围落在调度许可上。现有挑选逻辑只看各路径已经放行的候选。要影响整图供数，应把生产者已写出的激活、能并行运行的消费者、已有工作区和最后一次读取后的归还事件放入同一个决策。用统一的 S512/S1024 整图基线和联合候选验证，在同一批次里记录 Attention、FFN、投影和 LM Head 的等待转移。 [S512 结果](../experiment/results/ltcm_global_lookahead_20261209/s512.json) · [S1024 结果](../experiment/results/ltcm_global_lookahead_20261209/s1024.json)

## 复现

在仓库根目录执行。S512 和 S1024 均使用对应的输入与回放程序，标准组不加预取选项，独立组加入 `--independent-timed-weight`，协调组加入 `--coordinate-prefill-lookahead`。示例使用协调组。

```bash
LD_LIBRARY_PATH="/local/packages/dramsim3${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
HYBRID_REPLAY_IMAGE=experiment/results/ltcm_exchange_window_20261129/s1024-reused/program.bin \
GOLEM_LTCM_SAMPLE_OCCUPANCY=1 python3 experiment/ltcm_geometry.py \
  --prompt 1024 --source experiment/results/ltcm_prefill_only_20261127/s1024-source \
  --compact-artifacts --coordinate-prefill-lookahead \
  --out experiment/results/ltcm_global_lookahead_replay/s1024-coordinated
```
