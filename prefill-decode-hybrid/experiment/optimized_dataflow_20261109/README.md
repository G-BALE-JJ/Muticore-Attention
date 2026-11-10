# 主项目数据流优化的 Hybrid 适配（进行中）

用户要求将主项目既有软件数据流优化纳入完整 S1024/H2048 Prefill–Decode 测试。未优化大尺寸运行保留在 `../llama_s1024_h2048_20261109/full`，该轮完成运行但未通过逐位数值/KV校验，不能作为已验收性能基线。

已定位其最早偏差：`golem_float_to_fp16()` 将 exponent=-25 的全部值提前置零，而大于 2^-25 的值应 RNE 到最小 subnormal。已修复并以正负、中点两侧、随机 CU SIMD/原实现对照测试验证。必须重跑基线才能做严格性能比较。

当前 `--optimized-dataflow` 路径包含：

- 按独立 head/query-band job 负载排布 Attention，保持每个 online softmax job 的 KV tile 顺序。
- 用 producer/consumer 依赖 DAG 替代逐 wave 的全局排空，保留每 worker 单活动任务及模式切换全局排空。
- 稳定 64-row ownership，使 Norm、投影、残差在同一 worker 上可交接。
- 原有 LTCM 中两段空闲区域 `[0xb0000,0x110000)`、`[0x120000,0x180000)`，总计 786432 bytes/worker，静态分配驻留输出；不新增 SRAM。仅当所有后续消费者都在同一 worker 且生命周期不重叠时准入，KV共享区域不驻留省写。
- 驻留 producer 不做 HBM mirror，consumer 经 timed LTCM localRead 读取；跨 worker 消费仍走真实 HBM/NoC，不做零成本共享。
- 相邻同 worker Add→RMSNorm 直接交接，保留 Add 的 FP16 舍入点，并发布 residual 消费者需要的 Add 输出。
- 启用现有投影 A prefetch / early A / weight window bridge。
- Decode 使用 parallel_n_prefetch，每 worker 最高 64 TU。

边界说明：这是 Hybrid 数值契约下的优化适配，不等于已复刻主项目全部流水。主项目的 8+8 PV-window 与 Hybrid tile64 online O 的舍入边界不同；当前保持后者。跨 worker PV→Wo 直接片上 handoff、主项目专用 FFN producer/down 分组流水、完整层输出驻留尚需单独适配与验收，不能宣称已迁入。

## 真实硬件通路与验证

所有真实 HBM 读取仍先 DMA 落到现有 LTCM staging，再 timed localRead，随后经 TE/TU 编程端口。驻留与融合不得绕过端口或创建无容量约束的 payload cache。

驻留元数据由 `dataflow_plan.py` 生成，payload 只存在现有 LTCM。`resident_observed.bin` 是实际完成写入的验证观察记录，仅验证器 overlay 对照参考，不写回模拟器 HBM、不作为运行输入。最终报告会区分 HBM 实体输出与片上驻留检查点。

小规模两层/65-token测试 `fused_verified` 和 `host_simd_verified` 通过527/527张量及KV逐位验证。16项测试通过，另有FP16 underflow边界和400组随机全CU SIMD对照。

`HYBRID_HOST_FP16_SIMD=1` 仅加速宿主执行 Projection 的数值计算，保留每CU K顺序、FP16乘积和加法舍入；不改变模拟 TU latency、完成事件或资源。独立参考使用另一个无生产依赖的SIMD实现，并与NumPy逐位对照。

正式运行在 `formal/`，日志 `formal.log`。缺少 PASS 验收文件时结果仍属进行中。
