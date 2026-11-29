# 纯 Prefill 的全图 LTCM 准入保护

`--ltcm-prefill-protect` 在现有 `--ltcm-prefill-exchanges` 的通用入口执行。Planner 继续给出生产者、目的 worker 和完整读者集合。运行时从 DAG 找出未来仍需准入的 FFN 接力，以及各 worker 上还未完成的 Attention 内部交接。通用副本在生产者启动前选择 LTCM 或现有 HBM 路径，已准入的副本仍由完整读者集合和真实访问 ACK 控制释放。

- **FFN。** 以本侧最早的 Gate/Up 前驱或 SwiGLU 生产任务为起点，待准入的 Down 读者为终点。先判断新副本的读者范围是否跨入这个窗口。副本跨窗口时走 HBM，给两侧的 1 MiB 输入、Down 工作区和前序 Gate/Up 留出机会。两侧实际申请仍走现有分配器，接力一旦准入便由真实句柄保有各自页和工作区。这里的窗口使用拓扑编号估计，实际退休仍由运行时完成事件确认。
- **Attention。** 在每个落地 worker 上检查该副本预计覆盖的未完成同核交接。预检前两个候选阶段及其直接消费者尚未分配的输出，包含预计需要的 score 临时区。保留原先下一 GEMM 与 DMA 的余量检查。分配器一起试排物理页、连续段和目录项。试排压缩了普通副本能占用的余量，真正执行到中间态时才分配实际页。交换日志标记触发保护的任务和受保护检查的失败类型。该类型也可能在原检查下发生，标签表示预检口径。

保护决策由 SST 的 Prefill Driver 执行，`LTCMPageManager` 执行页、段和目录项检查。原有 `Protect/Claim` 每 worker 同时只容纳一个事务，用于 Q/K/V 工作区。这个实验在每次通用副本准入时重算约束，避免提前占满 Gate/Up 仍要使用的页。约束覆盖通用交接副本。局部输出和 DMA 继续参与原来的分配流程，所以它是可选副本的准入优先级，无法保证以后每次关键申请都成功。SST 计入分配器试排成本，Driver 扫描 DAG 的管理开销没有独立的模拟周期模型。[Driver 准入实现](../../../src/sst/elements/golem/hybrid/hybridRuntime.cc#L1384) · [LTCM 分配器](../../../src/sst/elements/golem/ltcm/ltcmManager.cc#L17)

## 验证方法

S512、S1024 均以现有 H2048、两层、16 workers 配置运行纯 Prefill。每个形状分别比较 FFN 接力对照、全图交接、加保护的全图交接。使用同一构建、程序、oracle、任务图、DMA 复用和硬件配置。TTFT 为请求开始到首 token 的周期数。占用为已分配页 byte-cycles 除以所有 worker 的总容量周期，含工作区、驻留和分配器归还前占用。HBM 读取和写入使用 Prefill 的逻辑流量计数。Attention 中间态按生产者输出角色统计。末依赖链可解释任务等待、派发和完成之间的周期差，不能归因到全部共享资源竞争。[复算脚本](compare.py)

三种策略共用下列参数。对照追加 `--ltcm-peer-activations`，全图交接追加 `--ltcm-prefill-exchanges`，加保护的版本再追加 `--ltcm-prefill-protect`。`shape` 取 512 或 1024，`variant` 使用尚不存在的输出目录名。

```bash
export HYBRID_BUILD_DIRECTORY="$PWD/experiment/results/ltcm_prefill_commitments_20261128/build"
export HYBRID_REPLAY_IMAGE="$PWD/experiment/results/ltcm_prefill_exchanges_20261128/s${shape}-global/program.bin"
python3 experiment/prefill_optimized.py --prompt "$shape" --decode 0 \
  --source "experiment/results/ltcm_prefill_only_20261127/s${shape}-source" \
  --out "experiment/results/ltcm_prefill_commitments_20261128/s${shape}-${variant}" \
  --ltcm-preset unified --ltcm-prefill-residency --ltcm-dma-landing-reuse --compact-artifacts
```

首轮 S512 在 Attention 输出回退 HBM 后仍尝试读取已删除的本地记录，SST 拒绝了无效的申请。修复后的检查跳过已完成准入的阶段。首轮 S1024 在切换构建时中止。两种情况均保留诊断文件，镜像内容经过无损稀疏化。正式对照仅使用修正后的构建。

## 端到端结果

每列按接力对照、全图交接、全图交接加保护的顺序列出。

| 指标 | S512 接力 / 全图 / 加保护 | S1024 接力 / 全图 / 加保护 |
|---|---:|---:|
| TTFT cycles | 4,956,236 / 5,157,363 / 5,056,692 | 9,947,654 / 9,983,979 / 10,001,622 |
| HBM 读取 MiB | 1,574.17 / 1,615.37 / 1,564.50 | 2,635.73 / 2,641.07 / 2,638.24 |
| HBM 写入 MiB | 68.67 / 52.90 / 64.64 | 86.57 / 110.12 / 107.58 |
| LTCM 平均页占用 | 38.60% / 31.20% / 39.07% | 50.60% / 51.49% / 51.38% |
| 单 worker 峰值页数 | 496 / 352 / 496 | 452 / 452 / 452 |
| 单 worker 峰值目录项 | 53 / 64 / 64 | 64 / 64 / 64 |
| SwiGLU → Down 跨 worker 片上组 | 13 / 0 / 12 | 0 / 0 / 0 |
| Attention 跨 KV tile 同核驻留 | 1,792 / 1,568 / 1,580 | 7,680 / 6,559 / 6,617 |
| 通用交接准入 | — / 953 / 733 | — / 920 / 912 |

六组的库、程序、调度图和硬件参数在同形状内一致。四组重跑对照的任务轨迹与各自存档逐字节一致。S512 的 14,489 个张量和 S1024 的 53,401 个张量均逐位通过，KV 精确、架构审计通过，各组页和目录项已排空。39 项 Python 回归通过。成功运行目录删除了逐节点 HBM 镜像，重用程序、oracle 和字节相同的输出。六组新增独占文件约 4.63 GiB，另留首轮诊断约 6.10 GiB。

**S512。** 保护使 384 个与 FFN 时间窗重叠的残差及 RMSNorm 副本走 HBM，之后 12 组 SwiGLU → Down 能片上直读。相对全图交接，Down 少读 78 MiB，全图 TTFT 缩短 100,671 cycles（1.95%）。第一笔失败的双端接力仍差 1 页。该侧已有 192 页，再加 256 页输入、32 页 Down 工作区、32 页前序工作区和 1 页 DMA 余量，需 513 页。相比接力对照，候选少读 9.66 MiB、少写 4.03 MiB，TTFT 增加 100,456 cycles（2.03%）。沿各自首 token 的最后完成依赖链，logits 派发到退休占用多 61,991 cycles，多个 Attention 阶段也延长。该分解展示延长发生的任务区间，资源竞争因果仍需查证。

**S1024。** 此任务映射的 Down 在本核消费，FFN 跨核保护没有触发。两阶段 Attention 预检下，目录原因的工作区拒绝从 670 次降到 426 次，score 输出准入的目录拒绝从 833 次降到 691 次。全图读写各少 2.83 MiB、2.54 MiB，TTFT 仍较原全图增加 17,643 cycles（0.18%），较接力对照增加 53,968 cycles（0.54%）。两种全图策略在同一个 worker 的同一个 score 任务上首次拒绝。彼时 149/512 页在用，却有 16 个通用副本同时占目录项。加保护前有 15 个 RoPE Q 副本，加保护后为 14 个，其余为 KV。这些 Q 副本在读者跨多个 KV tile 时一直持有目录项，短期预检只挪出了少量额度。[汇总与准入快照](summary.json)

## 下一步

S1024 原全图策略的 RoPE Q 有 237 个 worker 副本，占用约 1.52 亿目录项周期，其中 93.1% 发生在首个读者派发前。副本发布到首个读者派发的间隔中位数为 622,612 cycles。加保护后的中位数仍为 567,590 cycles。这里用首个读者派发作为可能开始使用的边界，实际首读可以更晚，改变落地时机也会改变执行时序。[副本生命周期统计](summary.json)

下一轮把通用跨核副本的落地绑定到消费者的就绪进度。在每个目的 worker 上，先用依赖图识别即将消费的副本，在预计可隐藏的转发窗口内准入。对于较远的读者保留 HBM 路径。若多个读者集中消费，在共享窗口内复用副本，随后由完整读者集合与 ACK 控制回收。在同一全图准入入口验证两种纯 Prefill 长度的 TTFT、目录冲突、按时到达比例、HBM 流量和有效占用。当前版本保留为实验选项。
