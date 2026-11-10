# Prefill S=512 固定资源优化验收

配置：S=512、hidden=2048、FFN=8192、2 层、32 Q heads / 8 KV heads、head_dim=64、vocab=128256；4 manager / 16 worker，每 worker 64 TU、每 TU 64 CU。保留原 HBM/NoC、LTCM 容量和端口、TE 转换器与 FP16 数值契约。

## 正式结果

| 策略 | 完整 Prefill / TTFT cycles | TU 计算利用率 | 峰值 TU / 1024 | Prefill 延迟下降 |
|---|---:|---:|---:|---:|
| 原规则 | 37,637,204 | 2.584443% | 288 | 0.000% |
| 连续权重 tile＋A 复用 | 27,613,911 | 3.522543% | 352 | 26.631% |
| 再修正切片依赖 | 27,610,937 | 3.522923% | 320 | 26.639% |
| 再启用空闲 worker 的 N 分列 | 14,493,339 | 6.711442% | 480 | 61.492% |

选定：**再启用空闲 worker 的 N 分列**。相对本轮同构建原规则，Prefill 延迟下降 **61.492%**。

## 实现与正确性

- 将完整静态投影权重从 [N,K] 原地排列为 [N/64,K/64,N64,K64]，每个 64×64 tile 连续 DMA。权重容量不增加；尾形状保留原布局。真实 DMA 仍通过原 16 个 landing slot、LTCM 端口、Merlin 和 Ramulator2。
- 当完整 K 输入已装进原 A scratch 后，跨 N 窗口保留该副本，避免重复读取/写入；大 K 放不下时保持原路径，不添加缓存或 operand context。
- 原依赖图只比较矩阵切片的地址包围区间，对不同列产生虚假的 RAW/WAR/WAW。新候选在同一物理 tensor 的可证明对齐矩形上精确判断重叠，其他 strided 视图继续保守处理；保留真实依赖、每 worker 顺序、phase 排空、KV 可见性和 ACK。
- S=512 的 8 个 64-row 投影块原来通常只占 8 worker。N 分列候选把互不重叠输出交给空闲 worker，保留每组 M=64 和每输出 K 累加顺序；跨 worker 数据仍走真实 HBM。
- 每个正式候选均通过 **21,727 个张量逐位校验**、KV 完整性和架构审计；生成 token 一致。另独立还原所有 packed 权重，逐字节核对原输入/原 oracle；所有非权重输入与期望输出完全不变。
- 四个对照使用完全相同的编译库。Python 调度/布局开关及不同版本源码哈希均保存在各目录 provenance.json；不把调度图变化称为二进制资源变化。
- TU 忙周期总量在全部候选间严格相等；利用率提高来自阶段缩短/排布改善，没有增加模拟计算工作或更改 TU 计算延迟。

## 测量边界和局限

- Prefill/TTFT：HBM prompt 准入到首个 greedy token 写回 ACK 并由 manager 收到完成，包含 embedding、全部两层算子、final norm、LM head 和调度/搬运。
- TU 利用率 = 实际 TU start/done 区间的 TU-cycles 之和 / (完整 Prefill cycles × 1024 TU)。1000 simulator ticks/cycle；不把 worker busy 或空间分配当成计算利用率。
- 此次只选择本 S=512 形状下通过验收的最低 Prefill 延迟，不宣称已达到全局最优或阵列饱和。FFN producer/down、Attention 与 Wo 的更深流水仍需单独建模和验收。
- S=1024 的探索测试按用户改为 S=512 的要求中止，带 INCOMPLETE.json；不计入性能结论。粗依赖 N 分列诊断同样未计入。

## 宿主 wall time（秒）

这些是独立宿主耗时，不是加速器延迟。正式测试并发执行，因此不可直接视为独占机器上的速度比较。准备包括序列化/复制、构建检查和 HBM 图像准备；不含初次 oracle 生成。

| 策略 | 准备 | SST 仿真 | 输出收集 | 校验 | 合计 |
|---|---:|---:|---:|---:|---:|
| 原规则 | 5.41 | 1333.47 | 0.80 | 3.86 | 1343.54 |
| 连续权重 tile＋A 复用 | 4.22 | 778.25 | 0.83 | 3.82 | 787.12 |
| 再修正切片依赖 | 4.22 | 786.05 | 0.84 | 3.85 | 794.97 |
| 再启用空闲 worker 的 N 分列 | 4.26 | 858.07 | 0.87 | 3.66 | 866.86 |

## 复现选定策略

```bash
cd /data/jjgong/LLM/prefill-decode-hybrid
HYBRID_HOST_FP16_SIMD=1 HYBRID_REFERENCE_BACKEND=simd OMP_NUM_THREADS=8 \
GOLEM_CRITICAL_PATH_TRACE=1 GOLEM_RESOURCE_TRACE_DOMAINS=array \
python3 experiment/run.py --optimized-dataflow --backend real --managers 4 \
  --prompt 512 --decode 2 --layers 2 --heads 32 --kv-heads 8 --dim 64 \
  --intermediate 8192 --vocab 128256 --hbm-node-mib 2048 \
  --decode-mapping parallel_n_prefetch --gemv-pipeline \
  --packed-weights --retain-prefill-input --exact-dependencies --prefill-n-split \
  --sim-timeout 86400 --max-cycles 10000000000 \
  --out experiment/results/prefill_s512_selected
```

常规运行可关闭 GOLEM_CRITICAL_PATH_TRACE，避免大量诊断日志；如需重新计算原生 TU 利用率，则保留 array 跟踪。

证据：comparison.json / comparison.csv / selected_config.json；各 S512_* 正式目录中的 validation.json、architecture_audit.json、performance.json、tu_utilization.json、host_timing.json、provenance.json 和真实 HBM 输出。
