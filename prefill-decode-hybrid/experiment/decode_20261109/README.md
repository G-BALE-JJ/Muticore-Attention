# Decode 的组件命名与 64 TU 数据流

本次工作以 Decode 为范围。纯 GEMV 入口为 `experiment/decode_gemv.py`，不执行 Prefill、不包含完整 decoder 图；完整图入口 `experiment/run.py` 保留。

## 名称与职责

| 架构名称 | 当前实现 | 职责 |
|---|---|---|
| TE | `TileEngineAPI` / `TileEngineLocal`，slot `tile_engine` | TU 编程、命令队列、启动/完成、FP32→FP16 服务 |
| TU | `TileUnitAPI` / `TileUnitArrayModel` / `TileUnit`，slot `tile_unit` | 每 worker 64 个 TU，每个执行一块 64 输出 × 64 K 的 MV |
| CU | `ComputeUnit` | 每 TU 64 个 CU，每 CU 负责一个输出的点积 |
| LTCM | `ltcm/ltcm.h`、`LTCMAPI`、`golem.LTCM`，slot `ltcm` | 原 GM 与本地 SRAM 的统称；该组件实现其 GM SRAM 与 DMA/NoC 端点 |
| SFU | `SFU` | v5 非线性、归约和向量计算，通过 TE 请求格式转换 |

TE/TU/CU 名称与 `/data/jjgong/RISC-V-CIM-Manycore-SST` 对齐。参考工程仍使用 `GlobalMemory` 名称；LTCM 按用户确认涵盖原 GM 和本地 SRAM。当前保留 `GlobalMemoryAPI` 作为底层传输兼容接口，manager 控制端点仍使用 GlobalMemory，不把 manager 端点视作 worker 计算存储。

LTCM 的现有区域包括 GM SRAM 2 MiB、TE partial-C SRAM 64 KiB、SFU row SRAM 64 KiB 和 descriptor staging SRAM 256 KiB。统一命名与布局记录见 `experiment/architecture.py:LTCM_LAYOUT`。这些区域保留原所有者、端口和地址空间；不把它们假设成可任意互借容量的单一 SRAM。TU operand buffers 和 SFU 其他已有 scratch 保留各自实现，未因此次命名新增或搬移存储。接口模式的 GM 区域实现称 `hybrid.LTCMInterface`。

## 软件 N 映射

对 `y[1,N] = x[1,K] × W[K,N]`，N 每 64 列为一个 tile。`partition_n` 先把 N tiles 分到 worker，再把一个 worker 的 tiles 分给 TU 0..T-1，T 不超过所选预算和物理 64 个 TU。容量不足时增加 wave；最后一个输出 tile 和 K tile 补零，写回只保留有效输出。

每个 K tile：读取各 TU 的独立权重块，通过现有编程端口逐个写入 → 把同一个输入向量 scatter 到目标 TU → TE 发起 group launch → 等待每个 TU 的完成回调。首 K tile overwrite，后续按原顺序 accumulate；不做 split-K，不改变 FP16 累加顺序。最终 gather 输出并等待 HBM 写回 ACK。`parallel_n_prefetch` 利用已有预取路径准备下一 K tile，保持一个 TU operand bank。

`--tu-limit 1..64` 只限制软件分配，不改变物理 TU 数。比如一个 manager 的 4 个 worker、N=16384 时，预算 64 可给每个 worker 分配 4096 输出列，即 TU 0..63 各处理 64 列。预算 1 则按多 wave 执行相同任务。N 较小时不会为了填满 TU 而重复无效计算。

## 运行

```bash
cd /data/jjgong/LLM/prefill-decode-hybrid
# 真实 NoC/HBM，纯 Decode GEMV，默认使用全部可分配 TU 和预取
python3 experiment/decode_gemv.py --k 128 --n 16384 --tu-limit 64
# 同一硬件上限制软件每 worker 只分配 1 TU，便于对照
python3 experiment/decode_gemv.py --k 128 --n 16384 --tu-limit 1
# 完整图仍可显式选择相同映射
python3 experiment/run.py --decode-mapping parallel_n_prefetch --decode-tu-limit 64
```

`--backend interface` 可切换接口传输模型。GEMV 默认输入和权重为确定性随机 FP16，输出初始为零；独立参考只用于验证，不写入模拟器输出。

每次运行保存源码和动态库哈希，逐位核对整个 HBM image（包含未修改区），核对每个 group 的 TU launch/completion 位图和启动次数，并执行 TE/SFU 架构审计。`validation.json` 的 `tu_ids_per_worker` 为实际分配，`trace.csv` 的 `tu_launch_mask` / `tu_completion_mask` 来自 TE 接受的启动和 TU 完成回调。

GEMV 延迟边界为第一次 GEMV 派发到最终 manager completion，包含数据读取和写回 ACK；`request_cycles` 额外包含初始 Decode mode switch。所有延迟以 cycles 报告，1000 ticks/cycle。空间上覆盖全部 64 TU 并不等于整个请求期间 100% 计算利用率；装载权重、TE 编程、依赖和写回仍会消耗时间。

## 当前验收结果（2026-11-09）

11 项实验单元测试通过（`unit.log`）。覆盖映射不重叠不遗漏、1..64 TU 预算、N/K 尾块、多个 wave、不同映射数值一致，以及 Prefill/Decode 原有调度契约。

下列均为单 request 的纯 GEMV，固定每 worker 64 TU × 64 CU；只改变软件 TU 预算。所有 case 使用相同 golem/hybrid 动态库，源码哈希均与当前记录一致；真实模式经过本地 Merlin/memHierarchy/Ramulator2。输出逐位匹配独立参考，真实和接口模式相同输入的整个 HBM 输出也逐位一致。

| 后端 | K | N | 软件 TU 预算/worker | 任务数 | wave 数 | GEMV cycles |
|---|---:|---:|---:|---:|---:|---:|
| 真实 NoC/HBM | 128 | 16384 | 1 | 256 | 64 | 120,456 |
| 真实 NoC/HBM | 128 | 16384 | 64 | 4 | 1 | 76,618 |
| 真实 NoC/HBM | 65 | 16385 | 64 | 5 | 2 | 54,184 |
| 接口模型 | 128 | 16384 | 64 | 4 | 1 | 1,795,098 |
| 接口模型 | 65 | 16385 | 64 | 5 | 2 | 975,038 |

真实网络 K=128、N=16384 对照中，64 TU 映射比 1 TU 映射减少 **36.39%** 的 GEMV cycles（约 **1.57×**）。4 个 worker 的 TU launch 和 completion 位图均为 `18446744073709551615`，即 TU 0..63 全部参与且全部返回完成。物理资源、端口和容量未增加。

这不是完整 token 加速比，也不是持续 100% TU 忙周期利用率。当前每个独立权重块仍需通过现有端口装载；K 分块和输出写回有依赖。接口模型对 strided 权重 gather 的流量估算较保守，不能用其绝对延迟替代真实 NoC/HBM 的结果。

64 TU 压力测试还发现并修复了原看门狗的误报：旧代码只把任务完成视作进度，大任务仍在读取权重时会被判定超时。诊断日志记录在 `stall_diagnostic/`；读取完成和 TU 完成现在也更新进度，未放宽一百万 cycles 的无进度阈值。

额外完整 Decoder 回归（真实 NoC/HBM，prompt=2、decode=2、hidden=64、intermediate=1025、vocab=513）通过：173/173 张量逐位一致，KV 检查和架构审计通过，总计 97,846 cycles。该回归只用于检查兼容性，本次优化验收以纯 Decode GEMV 为主。

复核当前结果（缺少 case 时会运行）：

```bash
python3 experiment/verify_decode.py
```

汇总为 [acceptance.json](acceptance.json)，配对库哈希、实际 TU IDs、cycles 和边界均保存在报告中。此前 `architecture_20261109` 的结果是迁移时的历史快照，源码变更后不能直接将其当作当前二进制的验收。
