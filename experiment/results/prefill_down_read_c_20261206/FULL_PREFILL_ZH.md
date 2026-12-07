# 纯 Prefill 全图算子与资源审计

本报告覆盖 H2048、两层、16 workers 的 S512 和 S1024 纯 Prefill。使用已通过逐位张量和 KV 校验的同构建基线及两个 Down 选项联用组。分析读取真实任务 DAG、派发与退休记录、LTCM 交接记录和已有资源采样。首 token 时刻等于 Argmax 最后退休时刻。时间均为加速器 cycles。

## 全图资源分布

表中时间占比按 4,096 cycles 左右的窗口统计。每个窗口由 worker 服务时间累计最大的算子组归类。各资源使用相同窗口，按实际窗口长度加权。SRAM 指已分配的共享 LTCM 物理页。完整数据也保留已发布驻留字节占容量的比例，便于衡量每个算子组占页的用途。各类算子可跨窗口并行。

| 主导算子组 | S512 时间占比 | S512 SRAM / HBM | S1024 时间占比 | S1024 SRAM / HBM |
|---|---:|---:|---:|---:|
| Embedding | 0.4% | 0.2% / 22.0% | 0.3% | 0.2% / 23.0% |
| RMSNorm / Residual | 13.9% | 4.0% / 3.7% | 14.4% | 16.5% / 1.7% |
| Q/K/V 与 Wo | 10.8% | 23.7% / 28.5% | 9.0% | 45.9% / 31.6% |
| RoPE 与 KV | 2.8% | 14.5% / 15.6% | 2.1% | 30.2% / 12.1% |
| QK / Softmax / PV 及更新 | 7.6% | 14.6% / 5.4% | 15.3% | 22.0% / 11.2% |
| Attention 拷贝与合并 | 3.2% | 3.1% / 6.4% | 5.9% | 8.4% / 3.8% |
| FFN | 47.7% | 71.0% / 30.9% | 45.9% | 71.5% / 31.5% |
| LM Head | 13.6% | 3.0% / 64.8% | 7.1% | 3.0% / 63.1% |

Argmax 的退休记录独立保留，时间比观测窗口短，两个实验中均没有以它为主导的窗口。FFN 之外，S512 与 S1024 的平均 SRAM 占页为 9.85% 与 20.74%，两段分别承载整段 61.0% 与 63.4% 的空闲 TU·cycles。空闲统计包含正常运行的 SFU 算子等时段。 [资源曲线](resource_profiles/prefill_resource_profiles.pdf)

## 已定位的依赖与资源冲突

- **Final RMSNorm、LM Head、Argmax。** 两种长度都在 16 个 worker 上各安排两个词表条带。每个 worker 的第二条带都在第一条带退休时才满足最后一项调度依赖。对最终延迟首 token 的条带，共用的 Final RMSNorm 输出分别早于第一条带退休 372,504 和 387,161 cycles。最后一块就绪到派发只花了 23 和 22 cycles，worker 服务时间约为 26 万 cycles。接下来的对照应比较两条带内的权重复用和搬运重叠，检查预读第二条带会怎样影响第一条带的进行中请求。 [每 worker 的调度依赖](../../../experiment/dataflow_plan.py#L570)
- **Attention 计算、在线更新和合并。** 两类窗口合计覆盖 S512 的 503,808 cycles 与 S1024 的 1,937,408 cycles。已有 Attention Add → 下一次 Attention Scale 交接记录中，S512 有 8/1,792 次遭遇目录拒绝，S1024 有 767/7,680 次，页拒绝都是 0。对应消费者从 HBM 读取 65,536 与 6,283,264 bytes。此处诊断应围绕目录项有效生命周期，跟踪 PV 和 Scale/Add 消费完成后的关闭与回收，并保留现有数值顺序和提交边界。
- **Embedding、Norm / Residual 与下游矩阵投影。** Embedding 主导窗口占比小。Norm / Residual 约占 14%，能与投影部分搬运重叠。映射记录中，两种长度各有超过百个 Q、Wo、Gate 或 Down 描述符在完整静态前驱退休之前启动，说明已有 tile 交接。统计首批权重预取时要用实际激活 tile 就绪和权重写确认。历史全图预取对照中，基于剩余依赖数的权重预取在 Q/K/V 与 Wo 均无及时命中，已命中的 LM Head 权重会提前驻留数十万 cycles。 [历史全图预取对照](../prefill_global_lookahead_20261204/REPORT_ZH.md)
- **FFN 与后续层共享资源。** 同构建下，S1024 两个 Down 选项联用后，L1 Down 和 Final RMSNorm 分别晚退休 15,926 与 30,010 cycles，LM Head 最后一项提前 23,710 cycles，首 token 提前 23,736 cycles。S512 的 L1 Down 提前 20,262 cycles，首 token 只提前 6,669 cycles。前后出现的周期差可以追踪到算子退休，收益归因需要随政策对照验证。 [算子退休时间变化](full_prefill_audit.json)

## 全流程实验口径

用固定 TU 硬件、原精度、同构建和同一输入做成对回放。主要观察首 token 延迟。按每个算子记录首任务派发、末任务退休、生产端写确认、关键消费者首次可读与完成、LTCM 页和目录项寿命、HBM/NoC 请求和 TU 实际计算。比较候选时同时查看生产端是否提早、消费者是否受益、同一 worker 和下游算子是否被挤占。预留页和已发布数据分别统计，HBM 带宽和 SRAM 占页用于定位资源冲突。

当前先用现有运行记录完成指标审计。运行 `python3 experiment/results/prefill_down_read_c_20261206/analyze_full_prefill.py` 可重建两种长度的窗口统计、算子退休变化、Attention 交接和 LM Head 前驱记录。 [审计数据](full_prefill_audit.json)
