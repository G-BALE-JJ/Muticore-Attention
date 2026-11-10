# 四个已结束实验工作区总结与清理记录

日期：2026-11-03（Asia/Shanghai）。按用户要求，仅新增本总结，不另外归档四个工作区的日志、构建、张量或原始仿真结果；完成依赖与运行检查后移除工作区。

## 范围与代码归属

主项目为 `/data/jjgong/LLM`，清理前 HEAD 为 `c0fc405`（`main`）。后续 Prefill 实验位置为 `/data/jjgong/LLM/Muticore-Attention-all-gemm`；该目录及其现有未提交改动不属于本次清理范围。

| 工作区 | 清理前 HEAD | 分支 | 代码归属与状态 | 清理前磁盘占用（约） |
| --- | --- | --- | --- | ---: |
| `exp-gemm-mechanism-alignment` | `26d9f8b` | `exp-gemm-mechanism-alignment` | HEAD 是 main 的祖先，已集成 | 57 GiB |
| `exp-native-tu-runtime` | `c43350a` | `feat/native-tu-runtime` | HEAD 是 main 的祖先，已集成 | 26 GiB |
| `exp-native-workloads` | `295fe0c` | `feat/llm-native-workloads` | HEAD 是 main 的祖先，已集成 | 17 GiB |
| `exp-prefill-scheduling` | `4c914d0` | `exp/prefill-scheduling-20261028` | 比共同基点多一个研究提交，未进入 main；无生产实现变更 | 4.5 GiB |

本次移除磁盘工作区及其 worktree 注册，不改写 Git 历史，也不删除已有分支引用。Git 不包含被忽略的原始仿真文件；这些文件清理后不会因保留分支而恢复。

## GEMM mechanism alignment

目标是在不引入 TileLang 编译器或 TileBin 依赖、不改变默认硬件、数值顺序和 Prefill guest ABI 的条件下，接入参考项目中的机制：

1. Partial-C 下一窗口预取的 readiness guard，处理未完成数据与乱序返回。
2. 每 pseudo-channel 的 HBM read-command statistics v2。
3. CU / TU / TE 职责拆分及兼容接口。
4. 显式 packed 八精度模式及 PE 时序；保留旧路径默认契约。
5. 显式 workload partition、HBM panel placement。
6. Timing 模式跳过数值物化的快捷路径，保留模拟传输与完成事件。

验收为 **6 项功能、7 道门禁、28 次四阶段正式功能运行**。额外门禁来自 native TU API 注册修复。修复还包括 packed active-K 数值执行必须使用每个 TU 的实际 launch 长度；历史中断或失败运行未计为通过证据。

历史门禁均保留以下周期：GEMM **3,500**、Attention **12,852**、GQA **37,928**、完整 Prefill **6,084,167.75 cycles**。Timing 对照为同构建比较，不能将宿主仿真加速解释成加速器 cycles 改善。

主项目保留的紧凑记录：

- `test/reports/mechanism_alignment_20261027/summary.json`
- `test/reports/mechanism_alignment_20261027/main_integration.json`
- `test/maintenance/mechanism_alignment/PLAN.md`、`RECOVERY.md`、`NATIVE_INTERFACES.md`

工作区有 35 个未跟踪日志/JSON，合计 3,937,398 bytes；按用户决定随工作区删除。该区另有约 45 GiB Prefill 原始结果，主要磁盘成本来自这些输出和 build/install。

## Native LLM workloads

目标是统一 GEMM、Attention、GQA、Prefill 的 functional/timing 入口，并在生产 TE、NoC、HBM 路径提供独立矩阵算子实验。

- 算子：QKV、WO、gate、up、down、LM-head。
- 精度：INT4、INT8、FP16、BF16、TF32、FP32、FP8 E4M3、FP8 E5M2；独立算子使用 INT32/FP32 累加和输出。
- 资源：16 workers、每 worker 64 阵列、4 个数据 HBM 节点；多实例划分已有资源，不增加硬件。
- 支持 panel placement、B replication，以及单实例的外部整数、FP16/FP32 输入。
- Timing 模式保留传输、计算完成和最终写 ACK，数值验证标记 SKIPPED，不生成真实 next token。

修复了矩形 GQA 中 Q-head stride 误用 KV band 长度的问题，并采用独立 MPI rank 日志合并，防止控制台行交错造成证据不完整。

历史验收包含四阶段正式功能门禁、10 组一般 functional/timing 配对、18 组 native operator 配对。四阶段正式周期均保持不变。正式 H2048 QKV 配对为 **66,934 cycles**。

某个 FP16 QKV 形状 M1024/N256/K128 的同构建 placement 对比：group-affine **4,989**、reuse-striped **4,474**、B replication **4,498 cycles**。这是单算子结果，不代表完整 decoder 提速。

原生算子维度补齐至 64，补齐工作计入 cycles；LM-head 的逻辑单行在该入口补齐成 64 行，不能与 selected 的 last-token LM-head 直接比较。八精度独立算子也不等于完整 decoder 八精度推理。

主项目保留 `test/maintenance/native_workloads/REPORT.md` 和 `result.json`，以及已集成的 runner、测试和生产实现。清理前该工作区没有未提交源码改动。

## Native TU runtime

该实验在已接入的 CU/TU/TE 接口基础上，把数值 bank、归约和计时事件放入 `TileUnitArrayModel`。原生 `TileUnitArray` 直接使用该模型，历史 MVM 类成为兼容适配层。

同时提供固定的静态 RISC-V guest launcher：主机生成 version-1 描述符，包含精度、形状、worker 所有权和 HBM placement；改变 workload 时复用同一 guest，无需逐形状重新编译。guest 将命令复制到已有 GM metadata，经生产 TE submit/wait token 执行，wait 边界覆盖最终输出写 ACK。

描述符校验长度、校验和、形状、内存区域和 core 所有权；每 core 的单提交槽由 token 占用，直到 wait 消费。物理 core 通过 `sched_getcpu()` 识别，不能把进程参数顺序当作物理 core 顺序。

最终验收覆盖四阶段正式功能门禁、10 组一般模式配对、18 组固定 guest native 配对、ABI 拒绝和生命周期、外部输入及主目录安装检查。36 次 native launch 的 guest hash 相同，记录为零编译调用。代码、构建配方和验收已进入 main。

该 ABI 是本项目接口，不是 donor TileBin wire compatibility；不包含 TileLang 编译器、完整多算子执行图或持久 KV cache / Decode ABI。native launcher 的控制路径和计时边界与旧 launcher 不同，不能用两者的 cycles 差值宣称 TU 硬件提速。

主项目保留 `software/native/README.md`、`test/maintenance/native_tu_runtime/REPORT.md` 和 `result.json`。清理前该工作区没有未提交源码改动。

## Prefill scheduling

研究提交 `4c914d0` 基于 `579957c`，增加 11 个分析、报告和筛选脚本文件，未修改生产实现，也没有可采用的端到端加速。

历史对象为 S1024、H2048、FFN8192、2 层、vocab128256；16 workers，每 worker 64 阵列，单 operand context，4 个 HBM 数据节点。完整基线为 **6,084,167.75 cycles**。

历史瓶颈证据：

- 两层 FFN span 为 **1,938,881 / 1,960,384 cycles**，合计约完整运行的 64.09%；它们包含在后半层阶段中，不能重复相加。
- 关键 FFN worker 的本地 GM 服务区间并集覆盖作业的 **91.93% / 91.47%**。
- 每个关键作业有 **203,948,032 bytes** compute GM 读取，其中 B 权重槽读取 **100,663,296 bytes**。
- 每 worker、每层有 **24,576** 次分组启动，矩阵装载 callback 累计 **958,464 cycles**。这些区间存在重叠，不是可直接相加的空转。

只改变 FFN 本地 B 读取提前深度的同构建、同输入筛选：

| 有效提前深度 | 独立 FFN cycles | 结论 |
| --- | ---: | --- |
| 4（参数 0 表示继承 4） | 1,967,583.500 | 对照 |
| 1 | 2,824,603.625 | 慢 43.56% |
| 2 | 1,959,801.750 | 局部快 0.40% |

三组数值、DMA ACK、资源所有权及实际工作检查通过，但 HBM/GM 字节数、矩阵装载与 MAC 工作量均未减少。深度 2 在历史完整链路中为 **6,142,633.75 cycles**，比当时同构建对照慢 **58,466 cycles（0.96%）**；该历史结果不冒充本轮完整配对。本轮未继续运行完整候选，也未更改默认值。

后续应优先研究减少实际 GM beats 和重复编程；短序列还应检查补齐计算。历史报告记录 S1/S65 补齐至 1024、S1025 至 2048，此为当时实现，不能直接套用于后续新版本。LM-head 增大 N 并行度及简单预取调整不应在缺少新假设时重复作为既定优化。

以上结论属于旧 selected 的历史数值与调度契约。当前 SFU FP16 v4 使用不同数值实现；必须同构建、同资源、同数值契约重新配对，不能把历史周期当作 v4 的验收目标。

## 删除影响与验证边界

主项目的 `src`、`test`、`scripts`、`software` 和独立 `install` 已包含前三项功能；第四项没有待合入的生产功能。`Muticore-Attention-all-gemm` 的原有源码、库和历史结果独立保留，且它尚未接入 main 的原生 TU/runtime，不能假设两个工作区实现完全一致。

删除前检查包括：保留工作区的符号链接解析、活动进程、关键环境路径、运行脚本的四目录引用，以及生产源码/配置/脚本和已安装共享库的哈希。历史报告中引用旧实验目录的绝对路径属于证据引用，清理后将不可访问；不改写旧报告为新的验收证据。

完整 Prefill 的历史计时边界为首次 token-ID DMA send 至最后有效 token 全词表 logits 最终 DMA ACK，排除宿主 argmax；tick 按 **1000 ticks/cycle** 换算。新增验证若仅为 host checks 或小规模 SST 检查，不声称重新验收完整 Prefill 延迟。

## 清理结果

四个工作区均已通过 `git worktree remove --force` 移除，包括各自的 build/install、依赖副本、原始日志、张量与仿真输出；目录内符号链接的目标未被跟随删除。`git worktree list` 仅剩主工作区；独立仓库 `Muticore-Attention-all-gemm` 仍在原位置。

文件系统可用空间增加 **110,093,975,552 bytes，约 102.53 GiB**。这是清理前后文件系统可用空间之差，不是逻辑文件长度之和。

验证结果：

| 检查 | 结果 |
| --- | --- |
| main 与保留实验区共 7,634 个生产源码、配置、脚本及安装共享库文件 | 删除前后 SHA256 一致 |
| 符号链接 | 没有新增失效链接；清理前已有的 9 个失效链接不属于本次新增问题 |
| 两个保留工作区的 libgolem / libmemHierarchy / libvanadis | 按 runner 使用的 Ramulator2、DRAMSim3 库路径解析依赖成功，无依赖指向已删除目录 |
| 主项目四阶段 host checks，删除前 | GEMM 37、Attention 127、GQA 28、Prefill 41 项，全部通过 |
| 主项目四阶段 host checks，删除后 | 同样 233 项，全部通过 |
| 主项目 native TE/TU SST 测试 | `test_native_engine.py` 通过，包含功能/时序、placement、多实例及同构建 timing 快捷路径检查 |
| 保留实验区的 SFU FP16 SST/契约测试 | `test_sfu_internal_precision.py` 的 8 项测试全部通过 |
| 两个工作区的 Prefill 公共入口配置解析 | 通过，所选运行脚本存在，命令不引用已删除目录 |

结论：本次删除没有改变主项目或保留实验区的生产实现、安装共享库和所检查的运行依赖；检查与小规模 SST 测试未发现新增运行问题。未重新执行完整规模四阶段 SST 性能门禁，不宣称重新测得历史端到端周期。历史原始证据路径失效是本次按用户要求删除的直接结果，后续如需原始 trace 或输出张量须重新运行实验。
