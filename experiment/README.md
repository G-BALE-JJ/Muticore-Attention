# Prefill / Decode Hybrid 实验区

标准模型入口为 `python3 experiment/run.py --prompt LENGTH --out PATH`，配置为 16 workers、H2048、L2，默认执行纯 Prefill。纯 Prefill 基线启用动态 LTCM、按块交接、图级 A 复用、同核 Down 按需回收、按消费时机安排的 K/V 预取，以及成对采用的 Down B 消费顺序和 TE 私有 C。 [统一配置](architecture.py) · [策略审查与验收](results/prefill_baseline_20261207/REPORT_ZH.md)

`--decode N` 指定追加的 Decode 步数，标准混合请求使用固定 LTCM 配置和已选的 `parallel_n_prefetch` GEMV。自定义模型、backend 和 manager 数量使用 `--legacy`。`python3 experiment/prefill_experiment.py` 提供历史内存策略对照。已移出的 Prefill 分支使用归档数据复算。GEMM、Attention、GQA 和原生 Prefill 的四阶段测试由各自的 `test/<阶段>/baseline.json` 定义。 [归档说明](results/prefill_baseline_20261207/REPORT_ZH.md)

当前架构为 **TE + SFU v5（2026-11-09）**，已替换旧 TE/SFU 实现。
标准模型参数、NoC 带宽和 Prefill 调度配置集中在 [architecture.py](architecture.py)。每次运行记录当前源码和加载库的哈希到 `provenance.json`。历史验收和冻结库随带日期的实验目录一起归档。

Hybrid 架构与实验源码已并入主项目。实验直接使用主项目的 `src/sst/elements/` 和 `deps/`，并在主项目中单独构建实验库。历史结果位于 `experiment/results/`。

实现单 request 的 decoder-only 推理模拟，使用小型、确定性合成权重，覆盖：
RMSNorm → Q/K/V → RoPE → KV 写回 → causal GQA Attention → Wo/残差 →
RMSNorm → Gate/Up → SiLU×Up → Down/残差 → final RMSNorm → LM head → greedy token。
下一步 Decode 的 embedding 由模拟器实际生成的 token 读取，不采用预先指定的 token。
可配置多层，Prefill 后执行多步 Decode。

## Decode 专项入口

只测 Decode GEMV、无需 Prefill：

```bash
python3 experiment/decode_gemv.py --k 128 --n 16384 --tu-limit 64
```

默认 `parallel_n_prefetch`、真实 NoC/HBM。`--tu-limit 1..64` 控制每 worker 的软件 TU 分配预算，物理资源保持 64 TU。运行 `python3 experiment/check.py decode` 可在 `experiment/results/decode/` 生成当前验收。低层 `run.py --legacy` 默认为 `serial_n`，可显式加 `--decode-mapping parallel_n_prefetch --decode-tu-limit 64`。

## 拓扑和运行模式

- 每个 manager 固定管理 4 个 worker，支持配置 manager 数量 1..16。
- manager/worker Mode 是软件任务准入策略；`worker / 4` 是 manager 编号。
- 当前请求先让全部 manager 进入 Prefill，待 TE、TU、SFU、DMA 写回排空，全部切换 Decode。
  带 generation 的准入/完成记录拒绝过期与重复回调。
- `Managers::switchManager` 提供单个 manager 选择模式的接口；第一版仍保守要求全局排空。
  当前端到端程序不做 Prefill / Decode 混合并发，也没有多 request 调度。
- Prefill 默认 `adaptive_2d`: M≤64 时，各 worker 处理完整 token 行并分担不重叠的 N 区间；
  M>64 时按至多 64 行的 M tile 分配。两种情况都使用原有 `ReuseWindowGemm` 窗口；
  `--prefill-mapping row_m` 可复现旧的 M-only 排布。Decode: M=1，N 方向拆分到 worker，仍用同一 TU/TE。
- 每个 Attention 的 head/query-band 由一个 worker 负责 QK→SFU→PV，独立 head 可并行。
  不固定 QK/PV 专用 worker；worker 数超过任务数时允许空闲。各 worker 只保持一个活动任务。
- 未扩展 worker 内的算力：每 worker 64 TU，每 TU 64 CU、K=64、1 个 operand bank、2 MiB GM，广播扇出 64（与原 Prefill 配置一致）。
  manager 不新增计算阵列。真实网络模式为每个 manager 实例化一个 GlobalMemory 控制端点；
  该端点沿用 2 MiB GM 实现，但没有 TU/TE/SFU，数据任务不使用其本地空间。
  不同 manager 配置会改变系统总 worker 数，不可据此声称同资源加速。

## 数值与 KV

- 每 worker 使用 64 TU、32-lane FP16 ALU 和 4 个 SFU special bank。SFU 使用 FP16 v5 单端口 packed PWL ROM，包含 EXP/SiLU/SQRT/RCP；RSQRT 依次执行 SQRT、RCP。每 bank ROM 22,528 bytes。
- FP32→FP16 转换器属于 TE，每 worker 1 个：32 lanes，latency 2 cycles，II 1 cycle，最多 2 beats 在途；采用 RNE 和渐进下溢。SFU 仅持有转换服务接口，不持有转换器实例、队列或 pump 事件。转换完成后才能继续依赖它的 SFU 计算，背压和周期均纳入模拟。2 cycles 是架构建模参数，尚无 RTL/综合验证。
- SFU 包括归约、补偿 RMSNorm 与 online softmax，逐操作 FP16 舍入。SiLU 最大绝对误差预算为 0.001。配置集中在 `experiment/architecture.py`。
- dense projection / GEMV 保持 FP16 乘加规则；Attention QK/PV 保持原 TU 的 FP32 MAC 规则、FP16 操作数，
  SFU 仍逐操作 FP16。`ReuseWindowGemm::Semantics` 只选择已有的命令类型，不增加硬件资源。
- Attention 用 64-key tile 的 online softmax；每个 tile 的旧 O scale / O 相加均通过 FP16 SFU。
  此调度的契约为 `hybrid-online-tile64-fp16-v5`。原 8+8 的多 tile PV-window 有不同的 O 舍入边界，
  不声称两种调度逐位等价。每个新调度中间结果与独立 NumPy 参考逐位验收。
- 每层、每 KV head 预留 `[capacity, head_dim]` 的 K 与 V 区域，FP16，K 保存 RoPE 后的值。
  Prefill 写前缀；Decode 在同一基址 `base + position * head_dim * 2` 追加，Attention 直接读取这些地址。
  不重分配、不迁移缓存。每次 append 验证地址、有效长度、capacity 和旧前缀摘要。
  验收同时检查所有缓存字节与未使用尾部的哨兵；没有 paging/淘汰/共享前缀。

## 运行

```bash
cd /data/jjgong/LLM
python3 experiment/run.py --legacy --managers 1 --prompt 17 --decode 2
python3 experiment/run.py --legacy --managers 2 --prompt 65 --decode 2
env GOLEM_CRITICAL_PATH_TRACE=1 GOLEM_RESOURCE_TRACE_DOMAINS=array python3 experiment/run.py --legacy --managers 1 --prompt 17 --decode 1 --layers 1 --heads 8 --kv-heads 2 --dim 256 --intermediate 2048 --vocab 2048 --prefill-mapping row_m --out experiment/results/prefill_util_trace_row_m_20261103
env GOLEM_CRITICAL_PATH_TRACE=1 GOLEM_RESOURCE_TRACE_DOMAINS=array python3 experiment/run.py --legacy --managers 1 --prompt 17 --decode 1 --layers 1 --heads 8 --kv-heads 2 --dim 256 --intermediate 2048 --vocab 2048 --prefill-mapping adaptive_2d --out experiment/results/prefill_util_trace_adaptive_2d_20261103
python3 experiment/check.py architecture
# 以下是历史测试集合，不代表当前版本的完整验收
python3 experiment/check.py real
# 接口模型回归（报告写入 experiment/results/acceptance.json）
python3 experiment/check.py interface
```

依赖系统 `/local/sstcore` 与 C++17 编译器，Python 需要 NumPy。
默认 `--backend real`；`--backend interface` 显式选择接口传输模型（使用相同的新 TE/SFU）。
`experiment/build.py` 从本目录的 TU/TE/SFU/内存源码构建独立 SST element 库；
`experiment/network_build.py` 在 `build/hybrid-elements` 构建本目录复制的 Merlin 和 memHierarchy，
链接本目录 `deps/ramulator2-2.1`，首次运行需要 Autotools 和本地构建依赖。
`--no-env-config --lib-path=<本目录各库目录>` 防止加载主工程库。
用 `sst.log` 或归档的 `sst.log.zst` 检查运行配置。分析脚本可通过 `zstd` 直接读归档。用 `trace.csv` 查看任务 worker/manager/mode 和 cycles；
`manifest.json` 查看拓扑、缓存地址、任务分配；`validation.json` 查看独立参考验收。
默认运行产物写入 Git 忽略的 `experiment/results/`。接口验收写入该目录的
`acceptance.json`，真实后端验收写入 `real_acceptance.md` 和 `real_acceptance.json`。
历次接口验收、真实后端验收和 `adaptive_2d` 利用率对照已归档。

## 测量边界

真实模式链路为 **GlobalMemory → Merlin Mesh → DirectoryController → MemController → Ramulator2 HBM2E**。
manager 派发、完成回复、Mode 切换和 ACK 也通过真实 NoC。1..4 manager 时使用固定 4×6 mesh、
512 GB/s mesh link、1024 GB/s crossbar、4 个 HBM 节点，后端配置为复制的 `hbm2e_2500.yaml`；大于 4 manager 时增加 mesh 宽度。
每个 worker 使用原有 2 MiB GM，其中 `0x180000..0x18ffff` 为 16 个 4 KiB DMA staging slot；
每次矩阵访问拆分为有界并发的实际 DMA，等待写 ACK 后才允许任务完成。
SFU 的整 tile GM 读写也按 4 KiB 请求上限分块，避免 16 KiB score tile 被永久拒绝；
65-token 跨 tile 验收同时检查分块次数与逐位结果，未增加 GM 容量或端口带宽。
4 KiB 逻辑页轮转到 4 个 HBM 节点：`node=page%4`、`node_offset=(page//4)*4096+offset`。
此映射在两阶段保持不变。功能数据从真实 MemController backing 读取，结束后从 backing 收集结果；
运行时镜像只用于 KV 前缀摘要，不向计算路径提供数据。

计时单位为 **cycle**（worker/manager 为 1 GHz，1ps timebase 下 1000 ticks/cycle）。
Ramulator2 采用自己的时钟，原始后端统计保留其原生单位；阶段指标统一按 worker cycle 计算。
SST 自带的结束行可能自行打印时间单位，不用于加速器延迟报告。

- 请求起点：HBM 中的 prompt token ID 被接纳，包含 embedding 的真实读取。
- **TTFT = 首 token 完成 cycle − 请求起点 cycle**；greedy token 写 HBM 获 ACK 后，manager 收到完成才记为 token ready。
- **每步 TPOT = 本次 token ready − 上次 token ready**；平均 TPOT = Decode 总周期 / Decode 步数。
  Prefill 产生首 token，N 步 Decode 产生 N 个后续 token，平均 TPOT 的分母为 N。
- **总延迟 = TTFT + Decode 总周期 + 最终排空周期**。一次全 worker 模式切换计入第一个 Decode 间隔。
  不把并行 worker 的 service cycle 相加作为阶段延迟。

`events.csv` 保留请求、模式切换、token 边界；`trace.csv` 保留任务提交/接收/写回排空/manager ACK。
`performance.json` 给出 TTFT、TPOT、Prefill/Decode 延迟、各步延迟、分阶段 HBM 有效负载字节和任务计数；
`phases.csv` 适合直接画图。`stats.csv` 是组件全程累计统计，不能当作逐阶段统计；
HBM 有效负载字节不等于 NoC 封包或 DRAM burst 字节。`provenance.json` 保存输入与动态库 SHA256，
`resolved_network.json` 保存本次实际网络配置。`check.py real` 校验统计闭合、真实控制消息数量和 HBM 读写命令，
并执行同构建的 100GB/s / 25GB/s 网络带宽敏感性测试。使用 `python3 experiment/check.py tu-utilization RUN_DIR` 从含原生 TU 区间的记录生成利用率报告。

这是小规模合成模型的架构仿真。CPU 指令、tokenizer、计时前的 HBM 初始化未建模；
gather/swizzle 与 greedy 比较由运行时实现，尚无独立指令延迟模型。计时包含运行期间的权重流量，
不能将此结果当作真实预训练大模型的服务延迟或吞吐。
