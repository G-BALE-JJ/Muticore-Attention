# S=1024 / Hidden=2048 的完整 LLaMA 结构测试

此次按用户要求完整对齐主项目正式结构：S=1024、Hidden=2048、32 Query heads、8 KV heads、head_dim=64、FFN=8192、2 层、Vocabulary=128256，16 workers。Prefill 后执行两步 Decode。权重为确定性合成权重，不是加载预训练模型。

## 存储数据流核查

真实后端的 `NetworkMemory::issue()` 对每个 HBM 读取 span 依次执行：

```text
HBM → DMA → LTCM staging（16 个原有 4 KiB slot）
    → LTCM localRead → 软件重排/拼接 → TE 输入编程端口 → TU operand buffer
```

因此旧 `ReuseWindowGemm` 路径并没有绕过片上存储。新 `ParallelNGemv` 输入/权重路径在上述基础上还会写入并读回固定 operand scratch；它与旧路径的差别是额外本地落地，而非“旧路径不走 LTCM”。此前对旧路径的简写已在前次报告中修正。真实模式的 LTCM staging/DMA、TU 编程端口均建模；接口后端仅用于功能对照，不据其绝对延迟推断真实链路。

## 本次支持扩展

- Vocabulary>65536 自动使用 uint32 token ID；prompt、greedy 输出和下一步 embedding 输入均使用一致宽度。<=65536 保留 uint16 兼容格式。token 是整数元数据，权重、激活和 KV 仍采用原 FP16/FP32 契约。
- 每个 HBM 节点配置 2 GiB 可寻址容量，与主项目正式测试容量一致。保持 4 个节点、原 32 个 Ramulator 通道和 HBM 时序/带宽。4 KiB 逻辑页条带映射跨阶段保持不变。
- LTCM 每 worker 的 2 MiB GM SRAM 和原 TE/SFU 私有 SRAM 不扩容，TU、CU、ALU、SFU 数量不变。
- 仿真最大 cycles 和宿主运行 timeout 可配置，长任务仍保留无进度看门狗。
- 独立参考可选 SIMD 宿主实现：保留每次 FP16 乘积、按 K 顺序 FP16 累加及每 64-K 部分和更新的舍入。不调用生产数值代码，不改变模拟器时间，也不把参考输出灌入模拟器。已对照原 NumPy oracle 检查尾块、舍入、subnormal 和抵消。

## 复现

```bash
cd /data/jjgong/LLM/prefill-decode-hybrid
OMP_NUM_THREADS=8 HYBRID_REFERENCE_BACKEND=simd \
GOLEM_CRITICAL_PATH_TRACE=1 GOLEM_RESOURCE_TRACE_DOMAINS=array \
python3 experiment/run.py --backend real --managers 4 --prompt 1024 --decode 2 \
  --layers 2 --heads 32 --kv-heads 8 --dim 64 --intermediate 8192 --vocab 128256 \
  --hbm-node-mib 2048 --sim-timeout 86400 --max-cycles 10000000000 \
  --decode-mapping parallel_n_prefetch --decode-tu-limit 64 \
  --out experiment/results/llama_s1024_h2048
python3 experiment/tu_utilization.py experiment/results/llama_s1024_h2048
```

此次运行目录为 `full/`，日志为 `full.log`。`manifest.json` 保存实际尺寸、token、KV 地址和检查项；`provenance.json` 保存源码与本地动态库哈希。完成后以 `validation.json`、`performance.json` 和 `tu_utilization.json` 为准，运行中的 trace 不能作为完成验收。

## 扩展功能的验证

- `unit.log`：15 项单元测试通过，含 SIMD 与 NumPy 的逐位对照和 token 宽度边界。
- `token32_smoke/`：Vocabulary=65537、2 GiB/节点真实后端完整小模型通过。
- `token32_boundary/`：强制 token=70000，验证真实 HBM 上的 embedding 读取和 greedy 写回均未截断，整个输出 image 逐位匹配，TE/SFU 审计通过。

本次 HBM 容量与旧小模型不同，不将其结果直接解释为与旧配置的同资源加速对照。新报告仍统一以 cycles 表示加速器延迟。
