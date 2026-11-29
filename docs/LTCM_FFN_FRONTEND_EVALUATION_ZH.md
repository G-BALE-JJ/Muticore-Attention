# S1024 Gate/Up → SwiGLU 动态 LTCM 准入对照

## 实验条件

原始运行目录、任务轨迹和分配计数在 [本轮实验目录](../experiment/results/ltcm_frontend_20261125)。


标准 H2048、L2、16 workers、S1024 Prefill + 1 Decode，使用 `final_share_scatter`、真实 Merlin/Ramulator2 和相同的独立数值 oracle。四组的程序镜像、计算与传输库哈希以及 NoC/HBM 配置一致。动态三组的任务依赖与逻辑对象表字节一致。每核共享 GM 为 2 MiB、1R1W、读写各 256 B/cycle。TE 私有 partial-C SRAM 为 64 KiB、读写各 256 B/cycle。

TTFT 从 `request_begin` 到首 token 的 HBM 写入 ACK 和 manager 完成。完整请求从 `request_begin` 到 `request_end`，包含一步 Decode 与最终排空。时钟为 1 GHz。原生 TU 记录使用 1000 SST ticks/cycle，TU 利用率是实际计算忙 cycles 除以 Prefill cycles × 1024 TU。

| 组 | 单一变化 |
|---|---|
| 固定 | 旧布局及其地址复用顺序约束 |
| 原动态 `segmented` | 全 512 帧动态可用，延续 64 个目录项及 24 项、160 帧的可选输出准入余量 |
| `headroom` | Python 从同核逻辑对象的读者集合识别 Gate/Up 配对。仅这些生产者的目录余量从 24 降到 16，分别申请输出 |
| `joint` | 沿用 `headroom` 的余量。接纳第一个生产者时，一起申请它的工作区和两路输出，第二个生产者随后使用已取得的输出句柄。SwiGLU 使用现有 SFU 执行空间，保留页余量和 DMA 进展空间 |

DAG 中共识别 512 对。每对有两个 FP16 `64 × 512`（各 64 KiB）输出，以及四个同核 SwiGLU 消费者。联合准入时，控制器返回目录、页、段数或忙等失败原因。如果已有可安全回收的对象，最长等待 64 cycles，在同一 DAG 就绪集合中有界重试。联合拒绝后，退回单生产者的 `headroom` 策略。新增元数据限于融合关系与软件的重试状态。两种策略均延续任务完成释放和原有预取时序。

## 复现

先从已有标准 S1024 oracle 目录取得 `source`，或省略第一组的 `--source` 并使用它生成的 `fixed_source`。使用项目根目录运行。

```bash
python3 experiment/run.py --prompt 1024 --decode 1 --source "$source" \
  --ltcm fixed --out "$out/fixed"
python3 experiment/run.py --prompt 1024 --decode 1 --source "$source" \
  --ltcm segmented --out "$out/segmented"
for policy in headroom joint; do
  python3 experiment/run.py --prompt 1024 --decode 1 --source "$source" \
    --ltcm segmented --ltcm-ffn-admission "$policy" --out "$out/$policy"
done
python3 scripts/ltcm_profile/evaluate.py "$out/fixed" "$out/segmented" \
  "$out/headroom" "$out/joint" --out "$out/summary.json"
```

## 结果

四组均通过 60,092 个张量逐位校验、KV 精确校验、架构审计和原生 TU 计数闭合。动态组结束时 512 帧全部归还。四组 Prefill 实际 TU 忙周期分子均为 2,021,564,416。

| S1024 策略 | TTFT cycles | 完整请求 cycles | Prefill TU 利用率 | Prefill HBM 读 B | Prefill HBM 写 B |
|---|---:|---:|---:|---:|---:|
| 固定布局 | 10,213,672 | 11,353,967 | 19.329% | 2,857,089,536 | 84,126,212 |
| 原动态 | 12,865,456 | 14,036,320 | 15.345% | 3,035,757,056 | 254,142,980 |
| 动态，放宽目录余量 | 12,192,643 | 13,363,727 | 16.192% | 2,979,699,200 | 195,119,620 |
| 动态，联合准入与有界重试 | 10,831,847 | 12,059,672 | 18.226% | 2,980,952,576 | 192,113,156 |

| S1024 策略 | Prefill Gate 本地发布 B | Prefill Up 本地发布 B | Prefill P 本地发布 B | 全请求输出回退数 |
|---|---:|---:|---:|---:|
| 固定布局 | 33,554,432 | 33,554,432 | 71,303,168 | — |
| 原动态 | 851,968 | 2,359,296 | 59,211,776 | 13,563 |
| 动态，放宽目录余量 | 28,573,696 | 33,554,432 | 59,285,504 | 12,603 |
| 动态，联合准入与有界重试 | 33,554,432 | 33,554,432 | 59,260,928 | 12,541 |

- **放宽目录余量**恢复了大部分 Gate/Up 交接，TTFT 相对原动态下降 5.23%，完整请求下降 4.79%。目录深度仍为 64。
- **联合准入与有界重试**让 512 对 Gate/Up 全部本地发布，期间发生 5,629 次可重试的目录拒绝，联合申请的页或段数拒绝、整组回退均为 0。相对原动态，TTFT 下降 15.81%，完整请求下降 14.08%，Prefill HBM 少读 54,804,480 B、少写 62,029,824 B。相对只放宽余量，联合策略进一步将 TTFT 缩短 1,360,796 cycles，同期 HBM 多读 1,253,376 B、少写 3,006,464 B。结果支持分配时机与执行顺序也影响延迟。当前消融共同启用了联合申请和有界重试，未拆分两者的收益。
- 联合组相比固定布局仍多用 618,175 TTFT cycles 和 705,705 完整请求 cycles，Prefill 仍额外读 123,863,040 B、写 107,986,944 B。Attention 的 QK score、P、scale 本地发布低于固定组。三组动态运行均未用到多段映射。联合策略保留为实验开关，统一默认策略仍为固定布局。

重新跑出的固定和原动态两组与历史 64 B/cycle 配置的 TTFT 和完整请求 cycles 一致。现有路径在共享 GM 保存跨 K 的中间 C，本轮结果覆盖的是前端准入。更细的条带释放、下一组预取以及私有 TE SRAM 数据通路各自需要独立对照。

原始分析入口见 [四组汇总](../experiment/results/ltcm_frontend_20261125/summary.json)。Python 回归 36 项通过，原生碎片微测在第 1,641 cycle 通过。
