# LTCM 纯 Prefill 配对实验

本页记录 2026-11 的消融实验，命令对应当时的 runner。当前标准纯 Prefill 入口固定采用 2026-12-04 验收的配置。 [当前实验入口](../experiment/README.md) · [全图验收](../experiment/results/prefill_default_20261204/REPORT_ZH.md)

S512 与 S1024 均使用 `--decode 0`。程序镜像只含 Prefill 任务，从输入 prompt 开始，到 Prefill LM head 输出首 token，再完成期末 SRAM 回收。TTFT 计到首 token 的写入与 manager 确认。最后的 LTCM 排空周期单独统计。HBM 流量和 TU 利用率按 Prefill 窗口统计。

两种形状均使用 16 workers、H2048、两层和真实 Merlin/Ramulator2。各形状以独立的纯 Prefill 数值 oracle 验证。生成 oracle 时沿用前一轮的 KV 容量 `prompt + 4`，从而保持 KV 地址布局。重放优化前，每种形状的 Prefill 指令描述符均与上一轮对应描述符逐字节相同。

| 组 | S512 | S1024 |
|---|---|---|
| 固定 | 既有静态布局 | 既有静态布局 |
| 动态 `joint` | FFN 联合准入，Attention 通用目录余量 24 | 同左 |
| 动态固定余量 | 跨 tile `.out` 留 20 项，零重试 | 跨 tile `.out` 留 16 项，零重试 |
| 动态 `dma-credit` | 按已分配的 DMA 目录项计算剩余配额，零重试 | 同左 |

## 复现

在项目根目录执行。每种形状共用一个纯 Prefill 输入与 oracle。

```bash
out="$PWD/experiment/results/ltcm_prefill_only_20261127"
export HYBRID_BUILD_DIRECTORY="$out/build"
python3 experiment/run.py --prompt 1024 --decode 0 --source "$out/s1024-source" \
  --out /tmp/ltcm-s1024-dma-credit-prefill --ltcm segmented --ltcm-ffn-admission joint \
  --ltcm-attention-admission dma-credit --ltcm-timeline
```

标准 Prefill CLI 将 Decode 步数默认设为 0。指定 `--source` 时，输入长度和步数应与 source 的 manifest 一致。

### 一次运行整套配置

在项目根目录执行下面的命令。它对 S512 和 S1024 各运行四组纯 Prefill。每个长度共用输入和数值 oracle，整批共用一个构建目录。每组完成后验证逐位输出、KV 和架构，成功的组会清理逐节点 HBM 镜像。最后校验配对条件并生成 `summary.json`。

```bash
python3 experiment/run.py --ltcm-suite --out experiment/results/ltcm-suite
```

四组为固定布局、RMSNorm 整组驻留、统一准入与 Down 重叠读取，以及在统一准入上加一个 LM head 预取槽。用 `--prompt 1024` 可只跑该长度，此时可以加 `--source` 复用已有输入与 oracle。`--ltcm-suite-jobs` 指定并行 SST 进程数，默认逐组运行。

只运行完整的统一准入配置时，可直接用预设。该预设启用动态页分配、RMSNorm 整组驻留、Attention 和 FFN 准入，以及 Down 重叠读取。单槽 LM head 预取通过 `--ltcm-logits-prefetch 1` 启用，SwiGLU 共用目录项通过 `--ltcm-swiglu-groups` 启用。

```bash
python3 experiment/run.py --ltcm-preset unified --prompt 1024 \
  --source experiment/results/ltcm_prefill_only_20261127/s1024-source \
  --out experiment/results/s1024-unified
```

## 纯 Prefill 结果

| 形状 | 策略 | TTFT cycles | Prefill TU 利用率 | Prefill HBM 读 B | Prefill HBM 写 B | 首 token 后排空 cycles |
|---|---|---:|---:|---:|---:|---:|
| S512 | 固定布局 | 5,142,418 | 18.915% | 1,715,679,744 | 62,106,116 | 0 |
| S512 | 动态 `joint` | 5,201,450 | 18.701% | 1,728,639,488 | 73,894,404 | 35 |
| S512 | 20 项，零重试 | 5,201,882 | 18.699% | 1,725,870,592 | 71,510,532 | 35 |
| S512 | `dma-credit` | 5,201,302 | 18.701% | 1,723,265,536 | 68,930,052 | 35 |
| S1024 | 固定布局 | 10,213,672 | 19.329% | 2,857,089,536 | 84,126,212 | 0 |
| S1024 | 动态 `joint` | 10,831,847 | 18.226% | 2,980,952,576 | 192,113,156 | 23 |
| S1024 | 16 项，零重试 | 10,653,907 | 18.530% | 2,950,404,608 | 161,753,604 | 27 |
| S1024 | `dma-credit` | 10,768,971 | 18.332% | 2,960,136,704 | 169,896,452 | 26 |

S512 的 `dma-credit` 组比 20 项组早 580 cycles 到达首 token，比动态 `joint` 组早 148 cycles。1,792 个跨 KV tile `.out` 全部在片上交接。S1024 的 `dma-credit` 比 16 项组晚 115,064 cycles，尽管跨 KV tile `.out` 本地交接从 6,325 增至 7,635 个。S1024 的 Prefill HBM 读写相对 16 项组仍分别增加 9,732,096 B 和 8,142,848 B。两种形状中固定布局的 TTFT 均最低。

八组均通过逐位、精确 KV、架构和时间线校验。S512 每组校验 14,489 个张量，S1024 每组 53,401 个。程序镜像和任务轨迹均为零个 Decode 任务，事件只含首 token，模式切换次数为零。每组执行轨迹与上一轮同策略的 Prefill 段逐条相符。[八组数据与原始运行目录](../experiment/results/ltcm_prefill_only_20261127/summary.json)

## S1024 驻留收益与阻塞点

以下复盘已有的同构建纯 Prefill 轨迹。任务按 ID 和退休周期对齐。任务服务时间从 worker 开始到完成，阶段窗口从首次 manager 提交到末次退休。阵列日志的 1,000 simulator ticks 等于 1 个 worker cycle。

### 全局物理页与目录余量

每个 worker 的全局 LTCM 有 512 个 4 KiB 页和 64 个对象目录项。动态 16 项组的物理页时间加权占用为 36.05%，请求字节时间加权占用为 35.71%，单 worker 峰值为 362 页。两项占用均以所有 worker 的 SRAM 容量和请求运行时间为分母。固定布局缺少同口径的页占用记录。

任务准入轨迹记录了 17,239 次目录拒绝。按当时的目录占用，本次申请都能放进 64 项的硬件目录，触发拒绝的是额外的余量门槛。17,221 次按页数同时容得下申请和页余量。目录拒绝先于扫描页段，因此这项统计只验证数量约束。拒绝时已占页中位数为 130。拒绝次数包含重试。另有 17 次页数拒绝、零次页段拒绝。DMA landing 因目录、页数或页段拒绝的记录均为零。[准入轨迹](../experiment/results/ltcm_prefill_only_20261127/s1024-headroom/trace.csv.admission.csv) · [页占用](../experiment/results/ltcm_prefill_only_20261127/s1024-headroom/trace.csv.ltcm.csv) · [DMA landing](../experiment/results/ltcm_prefill_only_20261127/s1024-headroom/trace.csv.ltcm.csv.dma.csv)

### 固定布局对比动态 16 项组

第二层 RMSNorm 每个 worker 生产 16 块 16 KiB 的激活。固定组全部在片上发布，动态组只发布 8 块。每次 RMSNorm 输出被拒时，40 项目录由 16 项 KV、16 项上一层残差和 8 项已准入的 RMSNorm 组成，DMA 和关闭中对象均为零，只用了 128 页。普通输出仍需留 24 项目录余量，第 9 块 RMSNorm 即触发写回。上一层残差还有第二层 Attention 后的残差加法读取，目录无法在 RMSNorm 消费后立即释放。每个 worker 上，Q、K、V 各自回读缺失的 128 KiB，16 个 worker 共多读 6 MiB。[准入与最后 reader 记录](../experiment/results/ltcm_prefill_only_20261127/s1024-headroom/trace.csv.admission.csv)

Q/K/V 的 A 视图每次读取 64 行、64 列，行距 4 KiB，每行有效数据 128 B。一个窗口同时命中本地与片外时，`readMatrix` 按连续地址切成片段，收到当前片段的回调后才提交下一个。动态组每个 worker 的每个投影有 32 行需要回读，分散为 32 个 K 步中的 1,024 个 128 B 片段。Q、K、V 各执行一次这套装载。这个串行回读路径放大了片外流量在 TTFT 上的代价。[混合读路径](../src/sst/elements/golem/hybrid/hybridRuntime.cc#L552)

| GEMM | 固定组输入 A 装载 P50 cycles | 动态组输入 A 装载 P50 cycles | 固定组 worker 服务 P50 cycles | 动态组 worker 服务 P50 cycles |
|---|---:|---:|---:|---:|
| 第一层 Down | 426,485 | 545,723.5 | 1,115,976 | 1,256,226.5 |
| 第二层 Q | 9,731.5 | 107,475.5 | 180,699 | 279,662 |
| 第二层 K | 10,794 | 118,244.5 | 53,600 | 161,200 |
| 第二层 V | 10,165 | 109,731 | 49,683.5 | 152,133.5 |

`phase_load` 覆盖每个 K 窗口读取 A 并写入 LTCM 工作区的过程，B 预取可以与之并行。两组同算子的阵列启动次数一致。Q/K/V 的额外 worker 时间集中在装载 A，B 等待和阵列编程变化更小。第二层首个 QK 比固定组晚提交 315,166 cycles，其中 315,103 cycles 已在最后一个前驱完成前累计，ready 到提交只占 63 cycles。[输入 A 装载实现](../src/sst/elements/golem/attention/reuseWindowGemm.h#L286) · [固定组日志](../experiment/results/ltcm_prefill_only_20261127/s1024-fixed/sst.log.zst) · [动态组日志](../experiment/results/ltcm_prefill_only_20261127/s1024-headroom/sst.log.zst)

### 放宽 Attention 跨 tile 状态准入的代价

`dma-credit` 让更多 `.out` 直接交给下一 KV tile，减少消费者 HBM 回读 10,731,520 B。两种动态策略在第二层 Attention 前的时序相同。第二层 QK score 和 PV 的输出目录拒绝分别从 1,406 增至 2,110、从 386 增至 1,532。新增的写回各为 11,534,336 B 和 9,388,032 B，分别由 Softmax 与 `.out` 回读。把其它角色的增减一并计入，整段 Prefill 的 HBM 读写净增 9,732,096 B 和 8,142,848 B。策略调整使局部数据交接获益，同时增加了同一计算链上中间结果的往返。[16 项组任务流量](../experiment/results/ltcm_prefill_only_20261127/s1024-headroom/trace.csv) · [信用组任务流量](../experiment/results/ltcm_prefill_only_20261127/s1024-dma-credit/trace.csv)

信用组 TTFT 增加 115,064 cycles。LM head 首次提交晚 47,424 cycles，从首次提交到末次退休的窗口又长 67,661 cycles。两组 LM head 的 HBM 字节数和阵列启动数相同。信用组末次退休发生在 worker 1 的第二个 logits 条带。它依赖该 worker 的第一个条带（任务 53937），后者从阵列输出收集完成到 worker 完成的区间由 1,840 增至 107,665 cycles，解释该条带新增 114,163 cycles 中的 105,825 cycles。两组该任务都写出 8,192 B。worker 1 全请求的远端 DMA 写往返最大值由 13,794 增至 107,603 cycles。任务级等待可定位到输出写回完成。现有 DMA 往返统计按 worker 聚合，无法对该写回进一步拆出 NoC、HBM 队列与返回 ACK 的周期。[LM head 写回路径](../src/sst/elements/golem/hybrid/parallelNGemv.h#L119) · [信用组日志](../experiment/results/ltcm_prefill_only_20261127/s1024-dma-credit/sst.log.zst)

## 按消费链准入的同构建实验

在真实 Merlin/Ramulator2 上用同一构建和各自形状的同一份输入重放。六组均为纯 Prefill（`--decode 0`）。`--ltcm-projection-groups` 只对 planner 证明完整、同核且连续派发的第二层 RMSNorm → Q/K/V 组生效。S1024 识别到 16 组，S512 的图在本实验中没有符合条件的组。`--ltcm-attention-admission consumer` 用下一消费者依赖和实际工作区试放决定 score、P/scale、PV 与跨 tile `.out` 的准入。Softmax 的 P 和 scale 联合申请失败时，允许再试 P 后走各自的发布路径。[准入实现](../src/sst/elements/golem/hybrid/hybridRuntime.cc) · [消费组规划](../experiment/dataflow_plan.py)

RMSNorm 首块生产前，LTCMManager 在同一事务内提交整组输出句柄，并用动态位图保护通过试算的工作区位置和目录项。首个投影使用这次试算转成实际 grant，之后 Q、K、V 顺序复用实际工作区，最后一个投影完成后释放。这个作用域覆盖一个消费组，所有数据仍经原有端口，页全部来自每 worker 的全量 LTCM。这次实现将分配扫描、grant 和回收计入 SST cycles。Attention 的候选排序由 Hybrid driver 作出，候选比较器的单独硬件时序和面积尚未建模。[分配器](../src/sst/elements/golem/ltcm/ltcmManager.cc)

| 形状与策略 | TTFT cycles | Prefill TU 利用率 | HBM 读 B | HBM 写 B | 页占用 | 首 token 后排空 cycles |
|---|---:|---:|---:|---:|---:|---:|
| S1024 固定布局 | 10,213,672 | 19.329% | 2,857,089,536 | 84,126,212 | — | 0 |
| S1024 动态 16 项 | 10,653,907 | 18.530% | 2,950,404,608 | 161,753,604 | 36.05% | 27 |
| S1024 RMSNorm 整组 | **10,501,018** | **18.800%** | 2,944,743,936 | 160,033,284 | 36.15% | 24 |
| S1024 RMSNorm 整组 + Attention 仲裁 | 10,515,373 | 18.774% | 2,923,248,128 | 128,887,300 | 36.71% | 35 |
| S512 动态 20 项 | 5,201,882 | 18.699% | 1,725,870,592 | 71,510,532 | 26.20% | 35 |
| S512 Attention 仲裁 | 5,203,436 | 18.694% | 1,716,605,440 | 62,327,300 | 26.14% | 35 |

**RMSNorm 整组准入**使 S1024 的 256 块激活全部本地发布，对照为 128 块。消除这条边的 2 MiB HBM 写回和 Q/K/V 合计 6 MiB HBM 回读。K 的输入 A 装载中位数由 118,244.5 降至 12,671.5 cycles，第二层首个 QK 提前 285,877 cycles。和动态 16 项组相比，TTFT 少 152,889 cycles（1.435%），TU 利用率增加 0.270 个百分点。和固定布局相比，TTFT 仍多 287,346 cycles（2.813%）。工作区目录阻塞的任务由 354 降至 331，DMA 因目录拒绝等待由 0 增至 1,471,986 core-cycles。后者是各 worker 的等待累加。[逐阶段及 DMA 统计](../experiment/results/ltcm_consumer_admission_eval_20261127/consumer_attribution.json)

**Attention 仲裁**在 S1024 让 7,680 个跨 tile `.out` 全部片上交接，RMSNorm 专项组为 6,354 个。第二层 score、P/scale 和 PV 都在片上发布，`.old` 的 HBM 写回增加约 23.8 MiB。整段 Prefill 相对专项组仍少读约 20.5 MiB、少写约 29.7 MiB。LM head 启动提前 16,577 cycles，执行窗口却长了 30,945 cycles，TTFT 最终多 14,355 cycles。目录拒绝主要转向其他输出和 KV，DMA 目录等待为 1,486,605 core-cycles。S512 也减少了读写，LM head 启动提前 34,988 cycles、执行窗口长 36,543 cycles，TTFT 多 1,554 cycles。两种长度的结果支持把 RMSNorm 专项作为 S1024 动态对照，Attention 仲裁作为流量与延迟取舍的实验配置。[任务、拒绝及窗口](../experiment/results/ltcm_consumer_admission_eval_20261127/consumer_attribution.json)

六组均通过逐位张量、精确 KV、架构和任务时间线校验，动态组全部归还已分配页与对象。38 项 Python 测试及两项 SST 分配器微测通过。微测覆盖目录占满、在途 DMA pin、真实回收后重新发射、分段不足时整组拒绝，以及受保护工作区成功取得局部多段 grant。经检查，六组输出目录均已自动清理逐节点 HBM 输入和输出镜像。[六组校验与原始路径](../experiment/results/ltcm_consumer_admission_eval_20261127/summary.json)

可复现 S1024 的两个新配置。在项目根目录执行，并为输出指定空目录。

```bash
runs="$PWD/experiment/results/ltcm_consumer_admission_eval_20261127"
source_dir="$PWD/experiment/results/ltcm_prefill_only_20261127/s1024-source"
export HYBRID_BUILD_DIRECTORY="$runs/build"

python3 experiment/run.py --prompt 1024 --decode 0 --source "$source_dir" \
  --out /tmp/s1024-projection --ltcm segmented --ltcm-ffn-admission joint \
  --ltcm-projection-groups --ltcm-attention-admission headroom --ltcm-timeline

python3 experiment/run.py --prompt 1024 --decode 0 --source "$source_dir" \
  --out /tmp/s1024-consumer --ltcm segmented --ltcm-ffn-admission joint \
  --ltcm-projection-groups --ltcm-attention-admission consumer --ltcm-timeline
```

## 统一准入、消费链与 LM head 权重预取

本轮使用真实 Merlin/Ramulator2 后端，同形状各组共用构建、程序、oracle、NoC 和 SRAM 配置。所有比较均为纯 Prefill（`--decode 0`）。全部 512 页和 64 个目录项从同一分配器取得。统一准入对普通输出、KV、预取和工作区读取实际的 DMA 待发片段及下一工作区需求。Attention 叠加实际 DAG 上同核 PV 与 `.old` 的成对准入，FFN 版本将联合 Gate/Up 申请纳入新的余量检查。应用开关分别为 `--ltcm-admission demand`、`attention`、`all`。[准入实现](../src/sst/elements/golem/hybrid/hybridRuntime.cc) · [DMA 队列](../src/sst/elements/golem/hybrid/networkMemory.h)

| 形状与策略 | TTFT cycles | TU 利用率 | LTCM 页占用 | HBM 读 B | HBM 写 B | Demand DMA 分配阻塞 P95 cycles |
|---|---:|---:|---:|---:|---:|---:|
| S1024 RMSNorm 整组对照 | 10,501,018 | 18.800% | 36.15% | 2,944,743,936 | 160,033,284 | 4 |
| S1024 统一准入 | 15,985,510 | 12.350% | 50.55% | 2,824,788,480 | 107,555,332 | 106 |
| S1024 加 Attention 消费链 | 16,309,652 | 12.104% | 49.23% | 2,821,519,872 | 107,284,996 | 106 |
| S1024 再加 FFN 消费链 | 16,309,501 | 12.105% | 51.62% | 2,812,557,824 | 99,707,396 | 101 |
| S512 动态 20 项对照 | 5,201,882 | 18.699% | 26.20% | 1,725,870,592 | 71,510,532 | 4 |
| S512 完整统一准入 | 5,172,306 | 18.806% | 26.20% | 1,715,728,896 | 62,106,116 | 4 |

DMA P95 的样本为曾在发行时受分配器阻塞的 demand 片段，从第一次拒绝计到取得 landing，包含控制器忙。目录拒绝的 core-cycles 在其他表单列。LTCM 页占用取物理分配页随请求时长的积分。S512 完整方案减少 795 次任务目录拒绝，PV 与 `.old` 成对准入 2,304 次，TTFT 减少 29,576 cycles。S1024 完整方案成对准入 8,704 次，HBM 读写分别下降约 126.1 MiB 和 57.5 MiB。任务遭遇物理目录不足由 17 次增至 7,033 次，DMA 因目录等待从 1,471,986 增至 18,498,664 core-cycles。[指标、校验和配对口径](../experiment/results/ltcm_unified_prefill_20261127/summary.json)

S1024 的第一层 Down 从 4,728,447 推迟到 7,931,980 cycles 退休。其 HBM 读少了 37,732,352 B，输入 A 装载的任务中位数由 545,885.5 增至 2,887,444 cycles，B 等待 DMA 的任务中位数由 46,168.5 增至 267,275.5 cycles。混合来源的输入按本地或 HBM 地址拆成片段，原实现等当前片段回调后才提交下一片。随着 SwiGLU 驻留变化，片外字节降低，片段之间的等待在 A 装载累积。下方同构建实验检验把同一 A 视图的多个片段重叠发出。[阶段与算子流量](../experiment/results/ltcm_unified_prefill_20261127/consumer_attribution.json) · [混合读取路径](../src/sst/elements/golem/hybrid/hybridRuntime.cc#L575)

### LM head 一个额外权重槽

开启 `--ltcm-logits-prefetch 1` 后，每个 worker 按需申请一个可复用的 8 KiB 页对象。权重经真实 DMA 搬运及 SRAM 写 ACK 发布，再由正常消费路径读出。四个原有编程槽和 GEMV tile 描述符用于两组对照。预取进入消费时可提升 DMA 优先级，且该 tile 保留唯一的 HBM 请求。以下两对的 HBM 读写字节与 TU 工作量各自一致。

| S1024 准入配置 | 预取槽数 | TTFT cycles | 发出的 tile | 首次消费前写 ACK |
|---|---:|---:|---:|---:|
| RMSNorm 整组对照 | 0 | 10,501,018 | — | — |
| RMSNorm 整组对照 | 1 | 10,554,808 | 16,508 | 340（2.06%） |
| 完整统一准入 | 0 | 16,309,501 | — | — |
| 完整统一准入 | 1 | 16,307,386 | 16,375 | 279（1.70%） |

现有调度在四个工作槽满时才发起提前读取，消费缺片时大多数预取仍在途。在基线准入上，TTFT 多 53,790 cycles。叠加统一准入后，TTFT 少 2,115 cycles，但约 98% 的预取依旧迟到。按时获得权重的比例和端到端延迟共同用于评估这一个槽的作用。[预取实现](../src/sst/elements/golem/hybrid/parallelNGemv.h) · [预取统计](../experiment/results/ltcm_unified_prefill_20261127/summary.json)

### FFN Down 混合读取的修正对照

`--ltcm-overlap-down-reads` 允许 Down 的同一个 A 视图最多有 8 个片段待完成。片上片段经过原有 GM 端口，片外片段进入原有 DMA 队列，所有 ACK 到齐后按逻辑偏移交付。四组复用同一份程序、oracle、硬件配置和更新后的模拟器构建。保留的两组控制在新构建中复现了之前的 TTFT。[同构建数据](../experiment/results/ltcm_unified_overlap_20261127/summary.json)

| S1024 策略 | TTFT cycles | TU 利用率 | LTCM 页占用 | HBM 读 B | HBM 写 B | Demand DMA 分配阻塞 P95 cycles |
|---|---:|---:|---:|---:|---:|---:|
| RMSNorm 整组对照 | 10,501,018 | 18.800% | 36.15% | 2,944,743,936 | 160,033,284 | 4 |
| 完整统一准入 | 16,309,501 | 12.105% | 51.62% | 2,812,557,824 | 99,707,396 | 101 |
| 完整统一准入 + 重叠 Down 读取 | 10,825,043 | 18.237% | 43.84% | 2,813,311,488 | 100,690,436 | 78 |
| 再加一个 LM head 预取槽 | 10,850,299 | 18.195% | 43.77% | 2,813,311,488 | 100,690,436 | 79 |

重叠读取让两层 Down 的输入 A 装载中位数分别由 2,887,444 降至 510,889.5 cycles、由 2,806,654 降至 486,995.5 cycles。每层 Down 的 HBM 读取字节与串行对照相同。重叠读取补回 5,484,458 cycles，但相对 RMSNorm 整组对照的 TTFT 仍高 324,025 cycles（3.09%），DMA 目录等待为 19,111,475 core-cycles，说明真实目录容量和 DMA 争用仍然限制 S1024。此配对新增 7.69 个百分点的页占用，并减少约 125.3 MiB 片外读和 56.6 MiB 片外写。按 TTFT 验收，S1024 的择优基线仍为 RMSNorm 整组驻留。S512 的完整统一准入在主实验中通过性能验收。[算子、阶段及控制流统计](../experiment/results/ltcm_unified_overlap_20261127/consumer_attribution.json)

在修正后的准入路径上加一个权重槽，发出 16,576 个预取 tile，331 个在首次消费前完成 SRAM 写 ACK（2.00%）。该组保持 HBM 字节和计算量一致，TTFT 增加 25,256 cycles。三对 S1024 实验中，这一槽的按时率介于 1.70% 和 2.06%。其位置只提供很短的预取提前量。

真实后端共完成 12 组标准纯 Prefill 对照和 2 组小规模探测。各组通过逐位验证、精确 KV、架构审计，标准组通过任务时间线与分配器回收审计。38 项 Python 测试通过。逐节点 HBM 输入和输出镜像已自动清理并核实。[主实验数据](../experiment/results/ltcm_unified_prefill_20261127/summary.json) · [混合读取对照](../experiment/results/ltcm_unified_overlap_20261127/summary.json)

复现 S1024 的两个混合读取配置，指定一个新的输出目录。预取对照在同一命令上增加 `--ltcm-logits-prefetch 1`。

```bash
runs="$PWD/experiment/results/ltcm_unified_overlap_20261127"
source_dir="$PWD/experiment/results/ltcm_prefill_only_20261127/s1024-source"
export HYBRID_BUILD_DIRECTORY="$runs/build"

python3 experiment/run.py --prompt 1024 --decode 0 --source "$source_dir" \
  --out /tmp/s1024-unified-overlap --ltcm segmented --ltcm-ffn-admission joint \
  --ltcm-projection-groups --ltcm-attention-admission headroom --ltcm-timeline \
  --ltcm-admission all --ltcm-overlap-down-reads
```

### 剩余 TTFT 差距及下一轮对照

将 S1024 的 RMSNorm 整组对照与完整统一准入加 Down 重叠读取按 task ID 和退休边界对齐。表中差额为后者减前者。算子可重叠，各行差额是检查点，切勿累加。[对照任务时间线](../experiment/results/ltcm_unified_overlap_20261127/s1024-projection/trace.csv.tasks.csv) · [统一准入任务时间线](../experiment/results/ltcm_unified_overlap_20261127/s1024-all-overlap/trace.csv.tasks.csv)

| 检查点 | RMSNorm 整组 cycles | 统一准入加重叠读取 cycles | 差额 cycles |
|---|---:|---:|---:|
| 第一层 Attention 核心最后退休 | 1,274,650 | 1,275,216 | +566 |
| 第一层 SwiGLU 最后退休 | 3,457,223 | 3,687,452 | +230,229 |
| 第一层 Down 最后退休 | 4,728,447 | 4,989,490 | +261,043 |
| 第二层 Attention 核心最后退休 | 6,190,307 | 6,248,312 | +58,005 |
| 第二层 SwiGLU 最后退休 | 8,299,480 | 8,881,999 | +582,519 |
| LM head 首次提交 | 9,826,326 | 10,163,141 | +336,815 |
| 首 token 完成，按 TTFT | 10,501,018 | 10,825,043 | +324,025 |

修正后的 LM head 从首次提交至最后退休的窗口反而缩短 12,789 cycles。两层 SwiGLU 合计新增 31,850,496 B 的 HBM 读取，与同层 Gate/Up 新增 HBM 写入完全一致。两层 Gate 的必需工作区因物理目录不足被拒 7,130 次，占全部 7,557 次物理目录拒绝的 94.4%。在这些 Gate 拒绝快照中，第一层和第二层的物理页占用中位数分别为 292 和 289 页，目录占用中位数均为 64 项。[算子流量和时序](../experiment/results/ltcm_unified_overlap_20261127/consumer_attribution.json) · [准入和关闭轨迹](../experiment/results/ltcm_unified_overlap_20261127/s1024-all-overlap/trace.csv.admission.csv)

用目录句柄匹配申请和真实关闭，再与对象旁表的完整 reader 列表交叉核对。7,130 个快照中，每个 worker 当时存活的 SwiGLU 输出都只由同一个 Down 消费。快照中两层这类条目的中位数分别为 23 和 22。将同一 Down 的候选按逻辑地址排序，每四片作为一组，在原快照上用每组一个目录项重算，两层都可少占中位数 11 项。7,130 个快照中的 Gate 当前工作区均能通过这一项数检查，当前缺口的中位数为 2 项。计数沿用旧轨迹的驻留和时间顺序，尚需实测共享映射的段数、发布时序、DMA 争用以及端到端收益。[读者旁表](../experiment/results/ltcm_unified_overlap_20261127/s1024-all-overlap/ltcm_objects.bin) · [对象视图旁表](../experiment/results/ltcm_unified_overlap_20261127/s1024-all-overlap/residency.bin)

下一轮先在 S1024 的统一准入加 Down 重叠读取上做单变量对照。让同 worker、逻辑地址相邻且只有同一个 Down reader 的 SwiGLU 分块，每组至多四片，共用一个目录项。按已准入范围从全局页位图取得物理页，保留每片独立的写 ACK 和可见状态。Down 根据原逻辑视图选择已发布的本地范围或对应的 HBM 部分，最后 reader 和在途访问结束后回收整组。实验核对 Gate 必需工作区的物理目录拒绝、Gate/Up → SwiGLU 的 HBM 往返、DMA landing 阻塞 P95、TU 利用率和 TTFT。对照为 10,825,043 cycles，采用目标为低于 RMSNorm 整组的 10,501,018 cycles。S1024 达标后再以 S512 纯 Prefill 复核。若 Gate 阻塞下降而端到端收益受限，按任务和读写用途补录 DMA 从排队、落地申请到数据可见的周期，量化关键需求的暴露等待，再决定是否调整 DMA landing 的短期复用。

## S1024 SwiGLU 共用目录项

同一构建、输入、oracle、调度旁表和真实 Merlin/Ramulator2 后端的两组纯 Prefill。两组均使用统一准入和 Down 重叠读取，候选开启 `--ltcm-swiglu-groups`。[配对汇总](../experiment/results/ltcm_swiglu_s1024_20261127/summary.json)

| 指标 | 对照 | SwiGLU 共用目录项 |
|---|---:|---:|
| TTFT cycles | 10,825,043 | 10,482,938 |
| 包含排空的请求 cycles | 10,825,048 | 10,482,973 |
| Prefill TU 利用率 | 18.237% | 18.832% |
| Gate 必需工作区物理目录拒绝次数 | 7,130 | 0 |
| Demand DMA landing 阻塞 P95 cycles | 78 | 42 |
| Gate/Up 的 HBM 写入 B | 31,850,496 | 14,876,672 |
| SwiGLU 的 HBM 读取 B | 31,850,496 | 14,876,672 |
| Down 的 HBM 读取 B | 657,735,680 | 679,346,176 |
| Prefill HBM 总读取 B | 2,813,311,488 | 2,818,251,264 |
| Prefill HBM 总写入 B | 100,690,436 | 84,199,940 |

TTFT 比同构建对照少 342,105 cycles（3.16%），比之前的 RMSNorm 整组驻留少 18,080 cycles，比之前的固定布局多 269,266 cycles。全部物理目录拒绝由 7,557 次降至 176 次。Planner 生成 512 个四片组，运行时成功追加 532 次，有 39 次因目录余量拒绝、5 次因物理段数拒绝。准入失败的分块走既有 HBM 路径。Down 增加的读取抵消了 Gate/Up → SwiGLU 交接省下的读流量，整段 Prefill 的读流量略增、写流量下降。[候选准入轨迹](../experiment/results/ltcm_swiglu_s1024_20261127/shared/trace.csv.admission.csv) · [算子流量](../experiment/results/ltcm_swiglu_s1024_20261127/role_attribution.json)

两组各 53,401 个张量逐位验证通过，KV 精确、架构审计通过，16 核全部归还页和目录项，逐节点 HBM 镜像已清理。SST 微测验证目录占满时追加页面、跨段读写和回收。该实验覆盖 S1024 纯 Prefill。[对照校验](../experiment/results/ltcm_swiglu_s1024_20261127/control/validation.json) · [候选校验](../experiment/results/ltcm_swiglu_s1024_20261127/shared/validation.json) · [SST 微测](../experiment/results/ltcm_swiglu_s1024_20261127/extension-test.log)

## Prefill 全图驻留与算子交接

`--ltcm-prefill-residency` 按整个 Prefill 任务图识别可共用目录项的输出。每组最多四片，要求同 worker、同一张量中沿行或列相邻、页对齐、完整读者集合相同。投影整组准入以共用的目录项预留空间，普通准入可以在申请工作区的同一事务中追加输出片。每片写 ACK 到达后发布，全部读者与在途访问结束后回收。并发混合读取复用 8 片在途上限，适用于经通用矩阵读取路径消费的 Prefill 输入。`--ltcm-prefill-handoff` 进一步用同一在途上限发出已驻留的 LTCM 切片，按逻辑偏移组装后交给消费者。两种配置使用原有的 SRAM、端口和 DMA 窗口。[分组规划](../experiment/dataflow_plan.py#L186) · [读取路径](../src/sst/elements/golem/hybrid/hybridRuntime.cc#L566)

| 配置 | S512 TTFT cycles | S1024 TTFT cycles |
|---|---:|---:|
| 固定布局 | 5,142,418 | 10,213,672 |
| 统一准入、Down 重叠读取与 SwiGLU 分组 | 5,172,306 | 10,482,938 |
| 全图驻留与通用混合读取 | 5,179,119 | **9,959,757** |
| 追加片上交接并发读取 | **5,153,293** | 9,976,999 |

八组使用同一模拟器构建和真实 Merlin/Ramulator2，同形状使用同一程序、输入及 oracle。各组通过逐位张量、精确 KV 和架构审计，动态组全部归还页和目录项。S512 每组 14,489 个张量，S1024 每组 53,401 个张量。47 项 Python 回归通过，SST 微测验证了工作区和分段追加原子准入、跨段读写与回收。[配对汇总](../experiment/results/ltcm_prefill_pipeline_20261127/summary.json) · [SST 微测](../experiment/results/ltcm_prefill_pipeline_20261127/extension-test.log)

S1024 识别到 784 个组，覆盖 512 个 SwiGLU 组、256 个 RMSNorm 组和 16 个 Attention 汇合组。全图驻留实际将 1,843 个输出归入已使用的组句柄，通用读取处理了 27,137 次分片请求。这组比固定布局快 253,915 cycles（2.49%），TU 利用率从 19.329% 升到 19.822%，HBM 少读约 88.84 MiB、多写约 6.64 MiB。与 SwiGLU 专项相比，DMA landing 阻塞 P95 从 42 降到 4 cycles，两层 Down 的 A 装载中位数分别从 569,677 和 556,557.5 降到 345,762.5 和 345,019 cycles，第二层 Wo 任务 51345 的权重 DMA 等待从 181,149 降到 5,466 cycles。全图组仍有 172 次 Gate 物理目录拒绝，局部准入次数与端到端结果需要共同观察。[全图候选日志](../experiment/results/ltcm_prefill_pipeline_20261127/s1024-prefill/sst.log.zst) · [算子流量](../experiment/results/ltcm_prefill_pipeline_20261127/role_attribution.json)

S512 没有符合共用目录条件的分组。片上交接并发读取处理了 13,872 次请求，TTFT 比全图驻留少 25,826 cycles，仍比固定布局多 10,875 cycles（0.21%）。S1024 同一交接策略使第二层 Down 早退休 31,944 cycles，LM head 的提交时刻晚 5,910 cycles，执行窗口长 11,328 cycles，最终 TTFT 多 17,242 cycles。这些检查点显示收益在下游消失，跨队列的直接因果仍需验证。[S512 候选任务轨迹](../experiment/results/ltcm_prefill_pipeline_20261127/s512-handoff/trace.csv.tasks.csv) · [S1024 候选任务轨迹](../experiment/results/ltcm_prefill_pipeline_20261127/s1024-handoff/trace.csv.tasks.csv)

下一轮以全图驻留作为动态对照，验证一套适用于两种长度的片上读取准入。依据实际待发 demand DMA、可用读端口和消费者就绪状态调整在途读取，重点核对 Attention 汇合到 Wo、SwiGLU 到 Down、最终归一化到 LM head 三条交接。用同一构建批跑 S512 和 S1024，在 TTFT、HBM 读写、TU 利用率和排空结果齐全后判断是否值得采用。

## Prefill 按压力限制片上并发读取

`--ltcm-adaptive-handoff` 在全图驻留和片上交接并发读取上，按同 worker 的 demand DMA 队列、活动 DMA 和本地读端口积压，动态限制每个 gather 的在途片上读。标准配置有一个读端口，实际使用 1、2、8 三种上限。片段仍按原有次序发出，并按逻辑偏移收集。本轮在同一构建中对照固定布局、全图驻留和自适应交接，使用相同程序和独立 oracle，运行真实 Merlin/Ramulator2。[策略实现](../src/sst/elements/golem/hybrid/networkMemory.h)

| 配置 | S512 TTFT cycles | S1024 TTFT cycles |
|---|---:|---:|
| 固定布局 | 5,142,418 | 10,213,672 |
| 全图驻留与混合读取 | 5,179,119 | 9,959,757 |
| 自适应片上交接 | 5,197,155 | 9,988,220 |

候选相对全图驻留分别多 18,036 和 28,463 cycles，两种形状的 demand DMA landing 阻塞 P95 都维持在 4 cycles。S512 到第二层 Down 退休时已晚 23,020 cycles，LM head 开始晚 12,647 cycles，执行窗口增加 5,363 cycles。S1024 的第二层 Down 提前 10,675 cycles 退休，LM head 提前 5,445 cycles 开始，但执行窗口增加 33,898 cycles。两组的 LM head HBM 流量和计算量相同。阶段检查点支持优先检查 LM head 权重请求与片上读取的重叠等待，现有计数还无法拆出这段延迟的来源。[六组数据](../experiment/results/ltcm_adaptive_handoff_20261127/summary.json) · [算子流量](../experiment/results/ltcm_adaptive_handoff_20261127/role_attribution.json)

六组逐位张量、KV 和架构校验通过，动态组均完成页与目录项回收。S1024 的全图驻留仍是最快动态方案，比同构建固定布局快 253,915 cycles。S512 的最低 TTFT 仍由固定布局给出。下一轮可用请求级等待数据验证 DMA 回读与驻留读取是否在同一读端口上相互阻塞，再用两种长度评估针对共享端口的准入规则。

本次通过 `--compact-artifacts` 保留完整 TU 计算事件和任务诊断，输出镜像以稀疏方式保存。程序和 oracle 与已有实验硬链接共用，四组控制的输出和驻留验证镜像在逐字节比较后也共用已有文件。实验新增留存约 4.64 GiB，六组并发时观测到的临时占用约 67 GiB，主要来自逐节点 HBM 镜像。这些镜像在验证成功后已清理。后续批跑可限制并发进程数来压低峰值。

## Prefill 完整输入的保留式驻留

`--ltcm-required-residency` 从整个任务图找由同一 worker 生产、只有一个 GEMM 读者、能完整覆盖该读者输入 A 的数据链。实验在请求启动时从现有 LTCM 页池预留每个 worker 所需的最大输入空间，上限为 1 MiB，并检查剩余空间能容纳 GEMM 工作区与 DMA 落地需求。同一个 worker 的链按读者完成顺序复用预留页。生产者写 ACK 后发布，读者的输入 A 若出现 HBM 片段会触发运行时断言。S512 离线重放识别到零条符合这一布局的链。[Planner](../experiment/dataflow_plan.py) · [运行时](../src/sst/elements/golem/hybrid/hybridRuntime.cc)

S1024 同构建配对覆盖 32 条 SwiGLU → Down 和 2 条 Attention 汇合 → Wo。34 条链都完成并回收，所选生产者的 HBM 写入从 8,732,672 B 降到 0。完整 Prefill 的 HBM 读入从 2,763,930,112 降到 2,752,977,408 B，写入从 91,089,412 增到 140,528,132 B。TTFT 从 9,959,757 增到 10,012,841 cycles（+0.53%）。启动时预留的代价反映在整段实验结果里，驻留承诺和预留生效的时机可分别评估。[端到端数据](../experiment/results/ltcm_required_residency_20261127/summary.json) · [角色流量](../experiment/results/ltcm_required_residency_20261127/role_attribution.json)

两组各通过 53,401 个张量逐位验证、精确 KV 和架构审计。逐节点 HBM 临时镜像已清理，共用输入、oracle 和字节相同的历史控制输出后，新增留存约 2.47 GiB。

## Prefill 消费窗口联合准入

本轮用 `--ltcm-window-residency` 在首批生产者就绪时申请完整输入和消费者 GEMM 工作区，同时试算中间 GEMM 所需工作区，并保留 demand DMA 落地余量。准入失败且有可回收对象时，在 64 cycles 内重试。在开始生产前为整组确定数据路径。获准的输入全部从 LTCM 消费，末次读者结束后释放并记录最后一页实际归还的周期。本轮窗口沿用现有 GEMM 的完整输入和任务划分。[实现](../src/sst/elements/golem/hybrid/hybridRuntime.cc) · [统计](../scripts/ltcm_profile/timeline.py)

| 形状及策略 | TTFT cycles | SRAM 平均占用 | 输出发布后驻留下界 | KV 预取按时字节占比 |
|---|---:|---:|---:|---:|
| S512 全图驻留对照 | 5,179,119 | 26.18% | 3.14% | 54.88% |
| S512 消费窗口 | 5,179,119 | 26.18% | 3.14% | 54.88% |
| S1024 全图驻留对照 | 9,959,757 | 50.47% | 29.50% | 58.71% |
| S1024 消费窗口 | 9,967,737 | 41.16% | 15.44% | 59.30% |

S512 在现有任务映射下有零条由同一 worker 完整生产且只有同一个 GEMM 读者的合格输入链。S1024 的 34 条候选中，两个 256 KiB Attention 汇合 → Wo 窗口获准，写 ACK 全部到达分别用 278,642 和 280,178 cycles，从末次读者关闭到最后一页归还均为 63 cycles。32 个 1 MiB SwiGLU → Down 窗口走 HBM。记录了实际分配尝试的 16 个 Down 窗口在首次尝试时只剩 233 页，完整输入独占 256 页。消费者、中间 GEMM 和 DMA 余量分别还要 152、88、1 页。按先后复用两个 GEMM 工作区的理想上界计算，仅有 80 页可容纳输入，实际可用量还取决于目录和物理段。端到端 HBM 读增加 97.06 MiB，写减少 12.38 MiB，TTFT 增加 7,980 cycles。结果保留现有全图驻留作为后续对照。[四组配对结果](../experiment/results/ltcm_consumer_windows_20261128/summary.json) · [窗口生命周期](../experiment/results/ltcm_consumer_windows_20261128/s1024-windows/trace.csv.ltcm.csv.windows.csv)

四组均通过逐位、KV 和架构校验，页和目录项全部归还。共用已有程序、oracle 和逐字节相同的验证产物，清理逐节点 HBM 镜像后新增留存约 2.75 GiB。

## Prefill DMA 落地页逐页复用

`--ltcm-dma-landing-reuse` 在全图驻留基线上开启逐页复用。每个 DMA 落地对象映射一整页 4 KiB，供后续任意同页大小以内的片段复用，每页使用一个目录项。读方向等本地抽取 ACK，写方向等 HBM 写 ACK。完成时若仍有排队搬运，空闲页可供下一个搬运片段使用。必需工作区出现资源拒绝时关闭此时空闲的落地页，已有工作区在等待时也归还后续完成的页。两组沿用相同的页池、目录容量、物理端口和 16 笔 DMA 在途上限。[复用实现](../src/sst/elements/golem/hybrid/networkMemory.h) · [配对结果](../experiment/results/ltcm_dma_landing_reuse_20261128/summary.json)

| 指标 | S512 对照 | S512 逐页复用 | S1024 对照 | S1024 逐页复用 |
|---|---:|---:|---:|---:|
| TTFT cycles | 5,179,119 | 5,109,650 | 9,959,757 | 9,947,654 |
| DMA 落地页申请次数 | 1,919,887 | 732,049 | 2,232,904 | 1,282,030 |
| 分配器忙造成的 DMA 发射等待 worker-cycles | 4,367,723 | 2,211,287 | 5,660,775 | 3,499,285 |
| 输出发布后驻留下界 | 3.135% | 3.166% | 29.500% | 29.578% |

TTFT 以请求开始至首 token 完成为边界，S512 和 S1024 分别改善 69,469 cycles（1.34%）和 12,103 cycles（0.12%）。两种长度的页申请分别减少 61.9% 和 42.6%。DMA 发射等待是各 worker 计数的和，包含需求和预取。按每个 worker 的每周期采样，等待复用的空闲落地页约占全局容量时间的 0.0028% 和 0.0012%。S512 的 HBM 读写字节相同，S1024 小幅减少读取 0.16 MiB 和写入 0.30 MiB。驻留增量有限，观测到的主要收益来自减少 DMA 分配器等待。[S512 落地页计数](../experiment/results/ltcm_dma_landing_reuse_20261128/s512-reuse/trace.csv.ltcm.csv.dma_landing.csv) · [S1024 落地页计数](../experiment/results/ltcm_dma_landing_reuse_20261128/s1024-reuse/trace.csv.ltcm.csv.dma_landing.csv)

四组使用同一构建和真实 Merlin/Ramulator2。逐位张量、精确 KV 和架构审计均通过，所有页与目录项全部归还。47 项 Python 回归和两项 SST 分配器微测通过。复用已有程序和 oracle，逐字节确认相同的产物也共用，节点 HBM 镜像在校验后清理，新增留存约 2.92 GiB。[验证及性能汇总](../experiment/results/ltcm_dma_landing_reuse_20261128/summary.json)
