# 固定 Decode 映射的完整 Prefill–Decode 验收（2026-11-09）

结果：数值、KV、真实传输和架构审计全部 PASS。固定使用 `parallel_n_prefetch`、`decode_tu_limit=64`；本次代表性小模型的该映射比 `serial_n` 更慢，因此固定的是可复现评估配置，没有将其升级为对所有模型适用的更快默认值。

## 配置与测量边界

单 request，1 manager、4 worker，每 worker 64 TU × 64 CU；32-lane FP16 ALU、4 个 SFU special bank、TE 转换器归属和 LTCM 容量保持不变。真实 GlobalMemory/LTCM→Merlin→Directory→MemController→Ramulator2 链路。

沿用之前 Prefill 的代表配置：prompt=17，decode=2，layers=1，Query heads=4，KV heads=2，head_dim=64，hidden=256，FFN intermediate=256，vocab=128，KV capacity=22，seed=11。Prefill 为 `adaptive_2d`。Projection FP16 乘加、Attention FP32 MAC/FP16 operands、SFU v5 逐操作 FP16；未改变数值契约或增加硬件。

端到端边界为 HBM 中已有 prompt 被准入，到最后生成 token 的 manager completion；包含权重/KV 访存、写回 ACK、Prefill/Decode 排空切换。1 GHz、timebase 1 ps，1000 ticks/cycle。排除初始化、tokenizer、CPU 指令模拟和宿主准备/验证时间。Prefill 包括首个 greedy token，随后执行两步 Decode，因此最终有 3 个生成 token。

## 延迟与 TU 利用率

利用率来自 native TU 的 `traceMacBegin`/`traceMacDone` 计算区间，而非 worker 忙状态。每个同时启动的 group 记录真实 TU 数；累计 `duration × group TU count`，除以 `阶段 cycles × 256 TU`。时间范围包含整阶段的访存、SFU 和等待，但这些不计入 TU 计算忙周期。峰值空间占用采用同一时刻跨 worker 的活跃 TU 数，不把不同时刻的峰值相加。

| 阶段 | 延迟 cycles | TU 计算忙周期之和 | 平均 TU 计算利用率 | 峰值同时计算 TU / 256 |
|---|---:|---:|---:|---:|
| Prefill / 首 token | 53,711 | 113,664 | 0.826646% | 68 / 256 |
| 两步 Decode，含切换 | 74,661 | 14,336 | 0.075006% | 4 / 256 |
| 端到端 | 128,372 | 128,000 | 0.389493% | 68 / 256 |

Decode 两步分别为 **37,327** 和 **37,334 cycles**；平均 TPOT **37,330.5 cycles/token**。首步包含 56 cycles 的模式切换。

注意：这里的 TU 利用率是当前定时模型的计算占用，不是 CU 有效 MAC 利用率；未将填零 CU/K 槽扣除。因此不能解释成硬件能耗效率或实际芯片测量。

## 同构建对照与结论

| Decode 映射 | Prefill cycles | Decode cycles | 端到端 cycles | Decode 平均 TU 计算利用率 |
|---|---:|---:|---:|---:|
| serial_n | 53,711 | 67,639 | 121,350 | 0.082792% |
| parallel_n_prefetch | 53,711 | 74,661 | 128,372 | 0.075006% |

固定映射的端到端增加 **5.79%**，Decode 增加 **10.38%**。两种方案都执行 224 次 Decode TU launch、14,336 TU compute-cycles；任务数与数值工作量相同。Prefill 的延迟和计算忙周期完全一致。

该模型的 N 只有 128 或 256，沿 N 切分只有 2 或 4 个 TU 任务，分到 4 个 worker 后每 worker 只有 1 TU。`decode_tu_limit=64` 是允许使用的上限，不会创建额外输出任务；因此与 N=16384 的纯 GEMV 不同，空间并行度没有增加。并行 GEMV 的装载/预取执行路径在本配置下耗时更长，worker service sum 增加，而计算忙周期未减少。当前证据足以说明不能把大 N GEMV 的 36.4% 降时外推到该小模型；没有对具体端口或预取子阶段做未经测量的归因。

## 正确性与证据

两组均为 173/173 张量逐位匹配独立参考，生成 token 为 [116, 30, 16]；两种映射所有被检查张量逐位一致。KV cache 在 Prefill/Decode 之间基址保持不变，原位 append，前缀、有效区及未用容量检查通过。每组的控制消息、HBM 事务、32 个 Ramulator 通道、TE/SFU 转换归属和 ROM 资源审计通过。

利用率 trace 校验覆盖 **2000 次 TU launch**，与 program.bin 中逐任务计算的 M×ceil(N/64)×ceil(K/64) 完全一致；每次原生 TU 计算时长为 64 cycles。计算区间总和与阶段划分闭合。利用率统计器另有 2 项测试，验证 group 权重、阶段分母和缺失 trace 拒绝。

固定配置：[selected_config.json](selected_config.json)。汇总和同构建库哈希：[acceptance.json](acceptance.json)。逐任务见各运行目录的 `trace.csv`，延迟见 `performance.json`，利用率见 `tu_utilization.json`，源码与动态库哈希见 `provenance.json`。旧历史结果未被覆盖。

## 复现

```bash
cd /data/jjgong/LLM/prefill-decode-hybrid
GOLEM_CRITICAL_PATH_TRACE=1 GOLEM_RESOURCE_TRACE_DOMAINS=array python3 experiment/run.py \
  --backend real --managers 1 --prompt 17 --decode 2 --layers 1 \
  --heads 4 --kv-heads 2 --dim 64 --intermediate 256 --vocab 128 \
  --decode-mapping parallel_n_prefetch --decode-tu-limit 64 \
  --out experiment/results/fixed_prefill_decode
python3 experiment/tu_utilization.py experiment/results/fixed_prefill_decode
```

## 搬运路径说明修正

真实后端的 `NetworkMemory::readMatrix` 并非 HBM 直达 TE。其每个 DMA span 先经 `dma_read_from_host_to_globalmem` 落到 LTCM 的 4 KiB staging slot，再经 `localRead` 读取。旧 ReuseWindow 输入路径在此基础上进入 TE/TU 的编程端口；并行路径则额外写入并读回固定 operand scratch。因此两条真实后端路径均经过片上 SRAM。此前把旧路径简写为“HBM 读出后直接交给 TE”会掩盖 staging，应以上述完整路径为准。额外 scratch 搬运是否必要取决于目标硬件的软件缓冲约束；不应将绕过 LTCM staging 作为优化。
