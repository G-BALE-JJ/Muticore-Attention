# 全量 LTCM 动态管理实现与实验评估

2026-11-25。SST 的全地址动态分配通过功能与数值验收，标准形状的性能门槛未通过。S256、S512 和 S1024 的 TTFT 分别增加 1.82%、1.35% 和 25.96%。本次将动态模式作为显式实验策略交付。

性能表由 `scripts/ltcm_profile/evaluate.py` 从各运行的验证、性能、原生 TU 事件、分配器计数及库哈希生成。实验结论和指标汇总已归档，原始运行目录已清理。[完整汇总](../experiment/results/ltcm_dynamic_20261125/summary.json) · [S256 页所有权汇总](../experiment/results/ltcm_dynamic_20261125/ownership_s256.json)

## 实现

- 每个 worker 的 `golem.LTCMManager` 管理从 0 到 511 的全部 4 KiB 帧。4 KiB 页、64 个对象槽、至多 8 个物理段、4 项翻译缓存。分配有扫描、选段、写表和排队延迟。单帧路径模拟两级优先编码和表更新。数据仍经过原 GM 读写端口。DMA 状态字使用独立的控制寄存器，DMA 暂存每笔传输重新申请物理帧。 [分配与回收](../src/sst/elements/golem/ltcm/ltcmManager.cc) · [访问与翻译](../src/sst/elements/golem/ltcm/ltcm.cc) · [GM 状态访问](../src/sst/elements/golem/globalmemory/globalmemory.cc)
- Python 对动态模式生成逻辑输出和按输出区分的消费者列表。SST 在任务准入时同时申请工作区和可选输出，FFN 与 Attention 沿用原计算图及舍入边界。GEMM A/B/partial C、权重共享、SFU score/P、KV 本地副本、DMA 暂存和各算子输出均在统一地址空间。生产前可以选定 HBM 输出路径。运行中的对象由带代号句柄保护，逻辑 reader 关闭和物理访问完成后才能归还帧。 [Planner](../experiment/dataflow_plan.py) · [运行时](../src/sst/elements/golem/hybrid/hybridRuntime.cc)
- 默认动态模式在 manager 看到任务完成时关闭消费者。独立开关可以提前至 worker 本地完成。KV 预取消融按近期传输完成估计和本地 DMA 压力限制下一 tile。负载均衡消融只允许 Prefill 中完全使用 HBM 路径的独立 Norm/RoPE 在同一 manager 下改派空闲核。 [实验参数](../experiment/prefill_optimized.py)

当前实现粒度为整个逻辑对象。逐页 CloseRange、FFN 新增期限预取、跨 manager 信用广播和 N stripe 融合组改派属于设计稿的后续机制。实验中新增控制器位图、表和寄存器独立计量，周期参数是 SST 模型假设。动态路径覆盖默认 Hybrid 优化图及真实后端。K-stream FP32 carry 扩展、接口后端、RTL 面积和时序有单独的验收工作。

动态准入中的空间和句柄余量是全地址共享的保守策略参数。可选输出与 KV 副本按 160 帧和 24 个目录项的进展阈值判定，普通工作区为 DMA 留出 16 帧与目录项额度。阈值只参与准入，所有物理块均具有相同分配资格。

## 复现

在项目根目录执行。以下命令生成 S256 oracle，并让各对照加载同一份输入。更换 `--prompt` 可重复 S512、S1024，输出路径使用新的空目录。

```bash
python3 experiment/run.py --prompt 256 --decode 1 --ltcm fixed --out /tmp/ltcm-s256-fixed
for policy in online contiguous segmented; do
  python3 experiment/run.py --prompt 256 --decode 1 --ltcm "$policy" \
    --source /tmp/ltcm-s256-fixed_source --out "/tmp/ltcm-s256-$policy"
done
python3 scripts/ltcm_profile/evaluate.py /tmp/ltcm-s256-fixed /tmp/ltcm-s256-online \
  /tmp/ltcm-s256-contiguous /tmp/ltcm-s256-segmented --out /tmp/ltcm-s256-summary.json
```

`--ltcm-release worker`、`--ltcm-prefetch deadline`、`--ltcm-balance-vectors`、`--ltcm-scan-single-frames` 分别改变本地 reader 关闭、KV 预取准入、向量任务改派和单页控制路径。加 `--ltcm-verify-frames` 可在请求启动前执行首尾页探针。动态 `--ltcm-profile events` 输出逐核物理帧所有权 CSV，`evaluate.py` 可重放分配及释放顺序。

## 功能验证

| 用例 | 验证结果 |
|---|---|
| 全地址，真实 GM 和 DMA | worker 0 一次取得全部 512 帧。真实 DMA 完成后读回第一页与尾部 64 B，归还后换另一种用途重新申请。探针在第 2,242 cycle 完成 |
| 强制外部碎片，真实 GM | 四个各 128 帧对象填满 SRAM，再释放其中两个交错的对象。256 帧连续请求被拒，两段请求成功，跨段 4 KiB 数据分成两次真实 GM 读与两次真实 GM 写，逐字节匹配。旧代句柄失效，全部帧释放。用例在第 1,641 cycle 完成 |
| S17 普通请求 | 固定和动态各 121 个张量逐位通过，KV exact，架构审计 PASS。动态组释放全部帧 |
| 逐核 ownership trace | S17 与 S256 的 trace 开关配对均具有字节相同的 `trace.csv` 和 `events.csv`。S256 逐帧复核 1,424,493 个对象代、46,145 次跨用途物理帧复用，所有权与期末排空均闭合。Prefill 所有核中最小的“最长连续空闲段”为 152 帧 |
| Python 回归 | `experiment/tests` 35 项全部通过，既有 shadow profiler 9 项全部通过 |

碎片微测的 SST 配置为 [ltcm_fragmentation.py](../experiment/tests/ltcm_fragmentation.py)，测试驱动为 [ltcm_fragmentation.cc](../experiment/tests/ltcm_fragmentation.cc)。使用前面完整请求构建产出的库，可单独运行此微测。

```bash
ltcm_test_lib=$(mktemp -d)
g++ -std=c++17 -O1 -shared -fPIC -I/local/sstcore/include -Isrc \
  -Iexperiment/build experiment/tests/ltcm_fragmentation.cc -Lexperiment/build \
  -Wl,--no-as-needed -lgolem -o "$ltcm_test_lib/libltcmtest.so"
ltcm_test_paths="$PWD/experiment/build:$PWD/build/hybrid-elements/src/sst/elements/merlin/.libs:$ltcm_test_lib"
LD_LIBRARY_PATH="$ltcm_test_paths" /local/sstcore/bin/sst --no-env-config \
  --lib-path="$ltcm_test_paths" experiment/tests/ltcm_fragmentation.py
```

## S256 策略消融

各组加载同一份请求镜像与计算、传输库，真实 Merlin/Ramulator2，16 workers，Prefill + 1 Decode。全部 6,332 张量逐位匹配、KV exact、架构审计 PASS。动态组的数据 SRAM 均为 2 MiB/worker。

| 策略 | TTFT cycles | 完整请求 cycles | Prefill TU 利用率 |
|---|---:|---:|---:|
| 默认固定布局 | 2,939,976 | 4,023,456 | 16.472% |
| 原固定布局 + online credit | 2,936,218 | 4,085,417 | 16.493% |
| 全量动态，连续 | 2,993,591 | 4,139,289 | 16.177% |
| 全量动态，多段 | 2,993,591 | 4,139,289 | 16.177% |
| 多段 + worker 提前关闭 | 3,076,411 | 4,184,288 | 15.741% |
| 多段 + KV 期限预取 | 3,024,162 | 4,149,949 | 16.013% |
| 多段 + Norm/RoPE 改派 | 2,993,032 | 4,138,134 | 16.180% |

动态连续与多段完全相同，空闲帧的连续性没有挡住这组已进入选址的请求。多段对照的输出回退数为 124，目录余量拒绝 90 次，整核容量拒绝与段数失败均为 0。最高占用 319 帧，全请求跨核时间加权占用率 17.56%。同库固定与多段组的 Prefill TU 忙周期分子均为 495,886,336，动态组利用率随 TTFT 增长。动态组的 Prefill HBM 写入增加 1,015,808 B。

提前关闭组的输出回退从 124 减到 110，完整请求多用 44,999 cycles。期限策略暂停 1,215 次 KV 预取，及时到达的唯一有效字节从 663,552 B 降至 8,192 B，首 token 多用 30,571 cycles。改派组移动了 9 个 Norm/RoPE 任务，相对普通多段组少用 559 TTFT cycles，仍高于固定布局 53,056 cycles。三种策略在此形状均未达到采用条件。

单页扫描消融把同一多段策略的 TTFT 和完整请求变为 3,289,718 / 4,414,220 cycles。两级单页分配快路径分别节省 296,127 / 274,931 cycles。全核累加的分配器服务从 15,736,041 降至 5,845,276 core-cycles。扫描版同时改变了 DMA 到达顺序和输出回退数，因此这是一项完整控制策略消融。

## S512

| 策略 | TTFT cycles | 完整请求 cycles | Prefill TU 利用率 |
|---|---:|---:|---:|
| 默认固定布局 | 5,142,418 | 6,293,342 | 18.915% |
| 全量动态，多段 | 5,211,991 | 6,341,819 | 18.663% |

两组各 18,108 张量逐位通过，KV exact，架构审计 PASS。TTFT 增加 1.35%，完整请求增加 0.77%，Prefill 计算忙周期同为 996,057,088。动态组峰值 320 帧，全请求跨核时间加权占用率 22.65%，申请有效字节面积占容量时间的 22.21%。1,477 个输出回退，1,218 次目录余量拒绝，整核容量拒绝、最长段不足和多段成功均为 0。Prefill HBM 额外读 13,271,040 B、写 12,238,848 B。最晚完成 worker 相对活跃 worker 中位位置的拖尾从 3,542 增至 6,888 cycles。

## S1024

| 策略 | TTFT cycles | 完整请求 cycles | Prefill TU 利用率 |
|---|---:|---:|---:|
| 默认固定布局 | 10,213,672 | 11,353,967 | 19.329% |
| 全量动态，多段 | 12,865,456 | 14,036,320 | 15.345% |

两组各 60,092 张量逐位通过，KV exact，架构审计 PASS。动态组完整请求增加 23.62%。Prefill 实际 TU 忙周期同为 2,021,564,416，动态组首次 token 等待更长。动态组峰值 371 帧，全请求跨核时间加权占用率 33.29%，申请有效字节面积占容量时间的 32.85%。

动态组出现 13,563 个输出回退、32,618 次目录余量拒绝及 31 次容量或进展余量拒绝。提交到选址阶段的需求单段均可满足，多段映射成功数为 0。Prefill 的 HBM 读增加 178,667,520 B，写增加 170,016,768 B。活跃 worker 中位位置到最后完成的拖尾增加 177,619 cycles。以当前配置扩大请求长度时，出现了更多小对象并发和目录限制，整核容量本身仍有余量。

## 融合交接检查

下表按算子输出的逻辑地址归类，累计经真实 GM 写 ACK 的生产者发布字节。这个指标对应片上交接的生产侧，可和 HBM 回写及消费者等待对照。

| Prefill 形状 | Gate / Up 的本地发布字节，固定 → 动态 | Softmax P 的本地字节，固定 → 动态 | Scale 的本地字节，固定 → 动态 |
|---|---:|---:|---:|
| S256 | 两者各 8,390,656，持平 | 5,275,776 → 4,997,248 | 5,283,840 → 5,005,312 |
| S512 | 两者各 16,779,264，持平 | 18,940,032 → 16,744,576 | 18,948,096 → 16,752,640 |
| S1024 | Gate 33,556,480 → 854,016，Up 33,556,480 → 2,361,344 | 71,434,368 → 59,342,976 | 71,442,432 → 59,351,040 |

Gate/Up 交接在短形状保持原来的字节量，在 S1024 大幅下降。Attention 本地交接在三种形状下均减少，方向与目录余量拒绝、HBM 流量和 TTFT 一致。正式负载中首先遇到的是目录与准入压力。碎片微测证明了多段访问的正确性。真实请求的选址计数显示，这一能力在当前三种配对中没有覆盖上述开销。

## 计量口径

1 GHz、1000 SST ticks/cycle。TTFT 从 `request_begin` 到首 token 完成，完整请求到 `request_end`，包含末尾排空。TU 利用率用真实 TU 计算忙周期除以阶段 cycles × TU 数。加速器延迟统一用 cycles。

动态分配的 claimed byte-cycles 包含保留、填充、在用和回收期间的页占用。requested byte-cycles 按这些页的申请有效字节累计，两者之差反映整页取整损失。两者从控制器计数获取，用于比较内存使用和尾页开销。已发布且后续仍消费的精确字节时间面积属于后续 profiler 指标。基础输出还包括各用途 byte-cycles、分配失败原因、整核峰值占用、分配与翻译服务、翻译缓存命中、KV 预取按时/迟到/未使用的字节，以及原生 TU 和 HBM 指标。动态实验中的读写使用真实端口，统计用的驻留观测副本参与结果校验。
