# 按 DMA 占用计算 LTCM 目录准入余量

当前性能比较采用 S512 和 S1024 的[纯 Prefill 对照](LTCM_PREFILL_ONLY_EVALUATION_ZH.md)。本页保留此前含一步 Decode 的原始实验记录。

## 实验方法

`dma-credit` 在同核跨 KV tile 的 Attention `.out` 申请时使用 `8 + (16 − 尚未关闭的 DMA 暂存目录项数)` 作为目录余量。LTCMManager 在分配与关闭 DMA 对象时更新计数。开始关闭后该项仍占目录，直到最后一页回收。必需工作区申请一旦等待，Hybrid manager 在该 worker 的后续就绪扫描中先尝试这项申请。等待期间暂停这一个 worker 的推测性 KV 预取。零重试组在生产前确定输出驻留或 HBM 回退。[设计](LTCM_DYNAMIC_SRAM_SST_DESIGN_ZH.md#按未占用的-dma-额度计算目录余量)

每个 worker 的 512 页、64 个目录项与 16 笔并发 DMA 窗口是共同的实验条件。存储位置由全局空闲页分配。实验采用 16 workers、H2048、两层、Prefill + 1 Decode 和真实 Merlin/Ramulator2。每种输入长度共用程序镜像、数值 oracle、计算与传输构建和网络配置。动态组共用 DAG 和逻辑对象表。TTFT 从请求开始至首 token HBM 写 ACK 和 manager 完成，完整请求计到 Decode 和最终排空。

| 组 | S1024 | S512 |
|---|---|---|
| 固定布局 | 既有静态布局 | 既有静态布局 |
| 动态 `joint` | FFN 联合准入，Attention 通用余量 24 | 同左 |
| 最快动态零重试 | 跨 tile `.out` 余量 16 | 跨 tile `.out` 余量 20 |
| `dma-credit` | 随 DMA 占用计算 8–24 项，零重试 | 同左 |

SST 微测先通过 512 页碎片与跨段读写，在 cycle 1,641 结束。接着构造 43 个有效目录项，其中 16 个是 DMA。旧门槛拒绝 5 个可选输出，按当前 DMA 占用计算余量后获准。目录占用到 48 项，后续工作区按 16 项余量检查被拒。同周期关闭 16 个 DMA 对象，计数立即扣除，工作区在第一个真实目录回收后获得分配。全部排空在 cycle 1,882 完成。Python 回归 36 项通过。

## 复现

在项目根目录执行。以下是 S1024 候选命令，S512 使用对应的独立 oracle。

```bash
export HYBRID_BUILD_DIRECTORY="$PWD/experiment/results/ltcm_dma_credit_20261127/build"
python3 experiment/run.py --prompt 1024 --decode 1 \
  --source /data/jjgong/.ltcm-eval.a0JKrX/s1024-fixed_source \
  --out /tmp/ltcm-s1024-dma-credit --ltcm segmented --ltcm-ffn-admission joint \
  --ltcm-attention-admission dma-credit --ltcm-timeline
```

`trace.csv.ltcm.csv.dma.csv` 统计每个 worker、每个阶段的 DMA 队头申请失败周期，区分 allocator 忙、目录、页和段数。这些是可跨 worker 相加的 core-cycles。必需工作区统计从逐任务准入轨迹提取首次被拒到最终 grant 的间隔。PV、score、P/scale 的申请计数按任务和输出角色统计，P 与 scale 使用同一笔 Softmax 申请。

## 端到端结果

| 形状 | 策略 | TTFT cycles | 完整请求 cycles | Prefill TU 利用率 | Prefill HBM 读 B | Prefill HBM 写 B |
|---|---|---:|---:|---:|---:|---:|
| S512 | 固定 | 5,142,418 | 6,293,342 | 18.915% | 1,715,679,744 | 62,106,116 |
| S512 | `joint` | 5,201,450 | 6,341,047 | 18.701% | 1,728,639,488 | 73,894,404 |
| S512 | 20 项，零重试 | 5,201,882 | 6,330,253 | 18.699% | 1,725,870,592 | 71,510,532 |
| S512 | `dma-credit` | 5,201,302 | 6,391,625 | 18.701% | 1,723,265,536 | 68,930,052 |
| S1024 | 固定 | 10,213,672 | 11,353,967 | 19.329% | 2,857,089,536 | 84,126,212 |
| S1024 | `joint` | 10,831,847 | 12,059,672 | 18.226% | 2,980,952,576 | 192,113,156 |
| S1024 | 16 项，零重试 | 10,653,907 | 11,814,154 | 18.530% | 2,950,404,608 | 161,753,604 |
| S1024 | `dma-credit` | 10,768,971 | 11,925,293 | 18.332% | 2,960,136,704 | 169,896,452 |

8 组通过逐位校验、精确 KV 校验、架构审计和时间线校验。S512 每组 18,108 个张量，S1024 每组 60,092 个。动态组期末页与目录项全部回收。6 组基线的任务轨迹与上一轮对应配置逐字节相同。[汇总与原始运行路径](../experiment/results/ltcm_dma_credit_20261127/summary.json) · [SST 微测](../experiment/results/ltcm_dma_credit_20261127/microtest.log)

| 形状 | 指标 | 最快动态零重试对照 | `dma-credit` |
|---|---|---:|---:|
| S512 | 跨 tile `.out` 本地交接数 | 1,476 / 1,792 | 1,792 / 1,792 |
| S512 | `.out` 读 HBM B | 2,588,672 | 0 |
| S1024 | 跨 tile `.out` 本地交接数 | 6,325 / 7,680 | 7,635 / 7,680 |
| S1024 | `.out` 读 HBM B | 11,100,160 | 368,640 |
| S1024 | 第二层 score 目录拒绝任务数 | 1,406 | 2,110 |
| S1024 | 第二层 PV 目录拒绝任务数 | 386 | 1,532 |
| S1024 | 第二层 Softmax P/scale 联合目录拒绝任务数 | 847 | 566 |
| S1024 | Prefill 必需工作区发生目录拒绝的任务数 | 354 | 210 |

**S1024 的收益集中在跨 tile `.out`。** 相比 16 项零重试，`.out` 少读 HBM 10,731,520 B，但整个 Prefill 多读 9,732,096 B、多写 8,142,848 B。第二层 score 和 PV 目录拒绝增加，是观察到的主要回退变化。同组第二层 Attention 首次提交均为 cycle 5,621,513，最后退休晚 24,258 cycles。TTFT 比 16 项组慢 115,064 cycles，完整请求慢 111,139 cycles。完整请求仍比动态 `joint` 快 134,379 cycles。

**S512 完整请求增加的时间集中在首 token 之后。** 新策略比 20 项组的 TTFT 快 580 cycles。首 token 到 Decode token 的间隔增加 61,952 cycles，Decode 的 HBM 读写总量相同。以首 token 对齐后，Decode 最终 RMSNorm 退休晚 3,155 cycles，logits 最后退休晚 61,907 cycles。该时间线把变化定位到 logits 窗口，HBM 控制器和本地数据通路的各自贡献仍未分解。完整请求比 20 项组慢 61,372 cycles。

所有动态组的 Prefill DMA 队头因目录、页或段数申请失败均为 0。相对各自最快动态零重试组，S512 和 S1024 的 DMA 队头因分配器忙分别增加 19,198 和 9,834 core-cycles。S1024 必需工作区目录拒绝从 3,079 次降到 2,155 次，受影响任务从 354 降到 210。S512 从 2 次升到 21 次，涉及任务从 1 增到 2。两种形状均没有触发因必需工作区挂起而暂停的 KV 预取。

两种形状中，固定布局的完整请求最快。已有动态零重试组在各自形状上都比 `dma-credit` 更快。此次实验保留 `dma-credit` 作为显式选项。
