# 32 行同核 FFN 驻留的纯 Prefill 试验

S512 和 S1024 均为 H2048、两层、16 workers、真实 Merlin/Ramulator2。对照沿用全图驻留、混合读取和 DMA 落地页逐页复用。候选通过 `--ltcm-ffn-row-blocks` 将 Gate、Up、SwiGLU 和 Down 的同一 32 行分配给同一 worker。按原有顺序分批生产 Gate/Up/SwiGLU，Down 覆盖全部输出列。候选在首个 SwiGLU 生产任务开始前，复用联合准入为完整激活和消费者工作区申请页面，并核对中间 GEMM 的推进空间。每个输入窗口为 512 KiB，按 Down 完成和在途访问排空归还。Down 沿用本地 gather 和 A scratch，因此本次结果包含现有的片上复制开销。[任务映射](../../../experiment/scheduling.py#L132) · [联合准入](../../../src/sst/elements/golem/hybrid/hybridRuntime.cc#L1115)

同形状对照与候选使用同一模拟器库、NoC/端口配置、物理 HBM 初始数据和逐位 oracle。FFN 任务切分及依赖按方案更新，非 FFN 的任务描述符逐个匹配。TTFT 从请求开始计到首 token 完成。SRAM 平均占用按所有 worker 的已分配页字节与周期积分计算。HBM 字节取 Prefill 的逻辑传输统计。[对照汇总](summary.json) · [复算脚本](compare.py)

| 指标 | S512 对照 | S512 同核 | S1024 对照 | S1024 同核 |
|---|---:|---:|---:|---:|
| TTFT cycles | 5,109,650 | 6,894,743 | 9,947,654 | 13,745,661 |
| TTFT 变化 | | +34.94% | | +38.18% |
| Prefill HBM 读取 MiB | 1,636.23 | 3,949.98 | 2,635.73 | 7,389.18 |
| Prefill HBM 写入 MiB | 59.23 | 44.73 | 86.57 | 58.18 |
| SwiGLU HBM 写入 MiB | 16.00 | 0 | 8.34 | 0 |
| LTCM 平均占用 | 26.25% | 41.92% | 50.60% | 51.53% |
| 已发布输出的驻留下界 | 3.17% | 13.67% | 29.58% | 22.97% |
| 单 worker 峰值页数 | 343 | 415 | 452 | 462 |
| TU 计算忙占比 | 19.04% | 14.11% | 19.85% | 14.36% |

S512 的 32 个窗口和 S1024 的 64 个窗口全部准入。Down 的 A 输入通过运行时本地读取断言，SwiGLU 的输出写入皆留在 LTCM。512 KiB 窗口从 grant 到实际归还页的中位数分别为 2,060,923 和 2,133,885 cycles，从 close 到页归还均为 127 cycles。平均占用增加主要反映实际分配的生命周期。S1024 已发布输出的驻留下界下降，与 Prefill 延长及输出类型、生命周期变化同时发生。[S512 窗口](s512-rows32/trace.csv.ltcm.csv.windows.csv) · [S1024 窗口](s1024-rows32/trace.csv.ltcm.csv.windows.csv)

| 两层算子 HBM 读取 MiB | S512 对照 → 同核 | S1024 对照 → 同核 |
|---|---:|---:|
| Gate + Up | 520 → 2,168 | 1,024 → 4,336 |
| Down | 360 → 1,024 | 578.75 → 2,048 |

32 行 descriptor 超出现有跨核权重共享和 Gate/Up 输入缓存的 64 行适用条件。候选两个 Down worker 各读取整份权重，Gate/Up 也对不同的 32 行块重复读取同一组权重，并重复读取 RMSNorm 输出。Gate、Up 和 Down 实际增加的 HBM 读取合计为 2,312 MiB 和 4,781.25 MiB。两种形状的原生 TU 忙周期分别与各自对照完全相同。两层 Down 的 A 装载 worker-cycles 总和从 8,035,402 降为 3,258,054、从 11,420,621 降为 6,520,867。该和同时统计多个 worker，端到端效果由 TTFT 单独衡量。[权重共享条件](../../../src/sst/elements/golem/hybrid/hybridRuntime.cc#L262) · [Gate/Up 输入复用条件](../../../src/sst/elements/golem/hybrid/hybridRuntime.cc#L2187) · [阶段明细](summary.json)

两组纯 Prefill 均通过校验，S512 的 14,489 个和 S1024 的 53,401 个张量逐位一致，KV 精确，架构审计通过，全部页和目录项归还。候选作为显式实验选项保留。新增留存约 7.1 GiB，主要是两种任务映射的程序和校验输出。共享原 oracle，节点 HBM 临时镜像已清理。
