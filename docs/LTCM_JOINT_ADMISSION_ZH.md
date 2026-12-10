# Prefill 工作区与 DMA 联合准入

目标是在相同硬件容量下减少准入造成的等待与 HBM 回退，以请求启动到首 token 写回确认的整段延迟验收。两种输入长度均启用上一轮的残差目录合并开关，并采用每核 2 MiB SRAM、4 KiB 页、64 个目录项和每项最多 8 段。

## 页预算归因

对每次调度器页拒绝，用当时的物理空闲页依次与本次申请页、本次加后续工作区、本次加后续工作区和 DMA 余量比较。表中统计第一次超过空闲页的类别，重试计为独立事件。

| 页预算超额位置 | S512 对照 | S1024 对照 |
| --- | ---: | ---: |
| 本次申请 | 18 | 61 |
| 加入后续工作区 | 769 | 999 |
| 加入 DMA 余量 | 0 | 152 |
| 总计 | 787 | 1,212 |

S1024 的 C 工作区申请固定需要 128 页。53 次拒绝中，45 次物理空闲页少于 128 页，另外 8 次空闲页恰好为 128 页并需要留 1 页 DMA 余量。53 次重试对应 8 个任务，第一次拒绝到获批合计 1,239 worker·cycles。对照上一轮开启物理所有权追踪的同配置运行，8 个任务各自第一次被拒绝时都有 320 页输出驻留，DMA 落地实际占用 0 页，并且有 3 个对象已经可回收。联合分配的优化先处理重复工作区预算，保留 C 申请和 DMA 的保护条件。

S1024 有 575 次 FFN 联合申请在加上后续工作区时超过空闲页。在一笔典型申请中，空闲 158 页，本次需 64 页，后续任务预算 96 页，DMA 余量 1 页。其中后续 A 占 64 页和 1 个目录项。能复用的 A 已由当前任务保留，或包含在本次事务中。后续权重、累加和共享工作区仍按原描述符分别试算。

## 预算试验

`--credit-retained-workspace` 在 GEMM 的输出和 FFN 联合准入路径启用。运行时核对当前与后续 GEMM 是否已有图上的 A 交接，且地址、形状和步长一致。当前任务须已持有 A 或提交其分配。满足条件时，从后续工作区的试算里去掉 A 描述符，同时减少页与目录项的预算。C++ 运行时通过既有 LTCM 事务接口提交描述符。

首版只改 A 预算。S512 完成整图，首 token 从 4,669,325 降到 4,585,018 cycles。S1024 在 8 个奇数编号 worker 上发现当前 Down 窗口已接收 A，但 C 要等消费派发时才分配。各 worker 在首次申请前已有 392 页占用，只剩 120 页，C 单独需要 128 页，同时没有已可回收的对象。以 worker 1 为例，A 窗口在 2,076,797 cycles 提交，首次尝试分配 C 在 3,361,705 cycles。SST 最终触发停滞检查。

修订版在启用 A 预算扣减的同时，让 Down 的 A 窗口、B 和 C 一起参加首次原子分配。只有整组获批才让生产者写入片上窗口。整组被拒时，生产者还可走原有 HBM 路径。该改动复用现有非延后工作区分配路径。

## 同构建整图结果

| 指标 | S512 对照 | S512 修订版 | S1024 对照 | S1024 修订版 |
| --- | ---: | ---: | ---: | ---: |
| 首 token（cycles） | 4,669,325 | 4,585,018（−1.81%） | 9,042,708 | 9,168,505（+1.39%） |
| 页预算拒绝 | 787 | 352 | 1,212 | 2,377 |
| 目录拒绝 | 68 | 63 | 713 | 746 |
| FFN 联合申请获批 | 32 | 137 | 240 | 112 |
| 输出回退到 HBM | 473 | 183 | 1,073 | 1,316 |
| HBM 逻辑读写合计（MiB） | 1,608.06 | 1,572.16 | 2,622.00 | 2,641.18 |
| SRAM 平均分配占比 | 38.84% | 38.81% | 44.32% | 49.66% |
| SRAM 已发布驻留占比 | 5.61% | 6.29% | 22.46% | 19.97% |

S512 的任务图未触发延后 C 分配，缩减 A 预算后，241 笔可与对照对应的获批事务均在下一笔同核 GEMM 观察到 A 复用命中。首 token 提前 84,307 cycles，第二层 Down 的末任务提前 73,736 cycles。一般工作区从首次拒绝到获批的等待合计由 639 增至 747 worker·cycles。

S1024 的 32 笔 Down 窗口事务全部在片上取得 A、B 和 C，原先卡住的 8 个任务全部退休。提前分配的每笔 C 工作区占 128 页。下一 A 窗口的页拒绝从 16 增至 802，其中 736 次连本次 64 页申请也无法满足。第二层 Down 的末任务推迟 89,052 cycles。一般工作区首次拒绝至获批的等待由 6,060 降至 5,392 worker·cycles，延后 C 所对应的等待从 1,239 降至 0 worker·cycles。整个请求仍晚 125,797 cycles。

四组使用相同 SST 构建，逐位核对 S512 的 14,489 项与 S1024 的 53,401 项张量，KV 精确、架构审计以及页和目录回收检查通过。42 项 Python 回归通过。由于 S1024 整图回归，修订版保留在实验开关下。 [S512 汇总](../experiment/results/ltcm_joint_admission_20261210/s512-summary.json) · [S1024 汇总](../experiment/results/ltcm_joint_admission_20261210/s1024-summary.json)

## 复算

在仓库根目录运行以下命令。对照组省略 `--credit-retained-workspace`，使用独立输出路径。S512 替换输入长度及其两处路径。

```bash
export LD_LIBRARY_PATH="/local/packages/dramsim3${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
HYBRID_REPLAY_IMAGE=experiment/results/ltcm_exchange_window_20261129/s1024-reused/program.bin \
GOLEM_LTCM_SAMPLE_OCCUPANCY=1 python3 experiment/ltcm_geometry.py \
    --prompt 1024 --source experiment/results/ltcm_prefill_only_20261127/s1024-source \
    --compact-artifacts --share-residual-entries --credit-retained-workspace \
    --out experiment/results/ltcm_joint_admission_replay/s1024-credit
archive=experiment/results/ltcm_joint_admission_20261210
python3 "$archive/analyze.py" "$archive/s1024-control" "$archive/s1024-commit"
```
