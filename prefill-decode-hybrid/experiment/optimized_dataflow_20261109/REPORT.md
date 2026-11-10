# 优化版完整 Prefill–Decode 验收（2026-11-09）

当前适配版本通过完整验收，**不代表主项目专用流水已全部迁入**。已完成项目和待迁移项目在下表明确列出。

配置：单 request，S=1024，Hidden=2048，32 Query heads / 8 KV heads，head_dim=64，FFN=8192，2层，Vocabulary=128256，Prefill 后2步 Decode。4 manager / 16 worker / 1024 TU，每TU64CU；HBM4节点，每节点2GiB，通道/带宽/时序与片上容量不因数据流改造改变。确定性合成权重，不是预训练模型。

## 软件优化落地范围

| 项目 | 当前状态 |
|---|---|
| Attention 独立任务排布 | head/query-band job 按负载分配到 worker，保持每个 online 状态的 KV 顺序 |
| 跨算子流水推进 | producer/consumer DAG，保留单 worker 顺序；不再每 wave 全系统排空 |
| LTCM 驻留/省中间 HBM 写回 | 仅单 worker 全部消费者、容量和生命周期可证明时准入；跨 worker仍走HBM |
| 输入复用 | 对驻留 producer 的重复读取走真实 LTCM 端口，重排后的64行所有权保持稳定 |
| Add→Norm 融合 | 相邻且同 worker / 同形状时直接传递已舍入 Add 输出；仍发布 residual 所需输出 |
| 投影预取 | 开启既有 A prefetch、early A、B window bridge |
| LM/Decode N 并行 | Decode parallel_n_prefetch，每 worker至多64TU；各TU完成位图记录 |
| Eager final norm | DAG允许最后一层各worker依赖满足即推进，无独立全局wave屏障 |
| 主项目专用 FFN producer/down 分组流水 | **尚未完整迁入**，当前仍为Hybrid算子级数据流 |
| 跨 worker PV→Wo 直接GM handoff | **尚未迁入**，当前不假装跨worker共享片上数据 |
| 主项目全部层输出/残差驻留 | **未完整覆盖**，当前仅静态准入的单worker区间；融合多输出和跨worker消费者保留落地 |
| 主项目8+8 PV-window图 | **未替换**，其O舍入边界与Hybrid tile64契约不同，不静默改变数值语义 |

本次 DAG 有 454,905 条依赖；准入 46,312 个驻留 producer 输出。使用现有 LTCM 两段空闲区域，总计786432 bytes/worker，无新增存储。实际片上驻留读取1,176,651,264 bytes、写入422,184,448 bytes。片上输出的检查记录仅供验证，不会灌回模拟器作为输入。

## 验收结果

**PASS：66,783/66,783 张量逐位匹配，KV cache有效区、前缀和未使用区域一致；生成token为 [5124, 24428, 60750]。** TE转换归属、SFU ROM、真实NoC控制消息/HBM事务/32个Ramulator通道审计通过。

| 阶段 | 延迟 cycles | TU计算忙周期之和 | 平均 TU 计算利用率 | 峰值同时计算 TU / 1024 |
|---|---:|---:|---:|---:|
| Prefill / 首token | 44,550,922 | 2,021,564,416 | 4.431298% | 416 / 1024 |
| 两步Decode，含切换 | 11,114,247 | 12,288,000 | 0.107970% | 128 / 1024 |
| 端到端 | 55,665,169 | 2,033,852,416 | 3.568091% | 416 / 1024 |

Decode两步分别为 5,555,623 / 5,558,624 cycles；平均 TPOT 5,557,123.5 cycles/token。phase切换56cycles，计入Decode和端到端。

利用率定义：真实TU start/done区间×该group的TU数，除以完整阶段cycles×1024TU。不是worker busy比例，也不是CU有效MAC利用率。逐任务TU启动数与program.bin严格闭合；每次TU计算64cycles。峰值按所有worker同一时间的活跃TU计算，不把不同时间峰值相加。

端到端边界：HBM prompt准入至最后token manager completion，包含HBM/LTCM、TE/TU/SFU、依赖等待、写回ACK和phase切换；不包括初始化、tokenizer/CPU指令模拟或宿主运行耗时。1GHz、1ps timebase、1000 ticks/cycle。

## 与旧结果的关系

原未优化大尺寸运行虽得到122,885,456 cycles，但未通过数值/KV校验，最早偏差为FP32→FP16 underflow边界，修复后才开始此次正式优化验收。该旧数据**不能作为通过验收的同构建性能基线**，本报告不据其宣称严格加速比。主项目608万cycles的历史记录采用另一执行图、优化组合和数值/资源配置，也不能视为当前实现的预期保证。

本轮已完成多项软件优化，但剩余专用流水仍需要迁移与独立验收。因此不能宣称用户要求的主项目全部优化迁移已经完成。

## 复现

```bash
cd /data/jjgong/LLM/prefill-decode-hybrid
HYBRID_HOST_FP16_SIMD=1 OMP_NUM_THREADS=8 HYBRID_REFERENCE_BACKEND=simd \
GOLEM_CRITICAL_PATH_TRACE=1 GOLEM_RESOURCE_TRACE_DOMAINS=array \
python3 experiment/run.py --optimized-dataflow --backend real --managers 4 \
  --prompt 1024 --decode 2 --layers 2 --heads 32 --kv-heads 8 --dim 64 \
  --intermediate 8192 --vocab 128256 --hbm-node-mib 2048 \
  --sim-timeout 86400 --max-cycles 10000000000 \
  --decode-mapping parallel_n_prefetch --decode-tu-limit 64 \
  --out experiment/results/optimized_formal
python3 experiment/tu_utilization.py experiment/results/optimized_formal
```

本轮证据：[acceptance.json](acceptance.json)、`formal/validation.json`、`formal/performance.json`、`formal/tu_utilization.json`、`formal/provenance.json`、`formal/resident_observed.bin`。16项Python测试、FP16边界、400组全CU随机SIMD对照及两层小规模527张量端到端通过。SIMD仅加速宿主数值模拟，不改变任何TU事件/模拟周期；关闭SIMD的小规模配对与开启时均为294960cycles、输出相同。
