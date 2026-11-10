# Prefill / Decode Hybrid

当前架构于 2026-11-09 从 `/data/jjgong/LLM/Muticore-Attention-all-gemm` 接入，使用 **TE（Tile Engine）+ SFU v5**。旧 WorkerCommandProcessor 模块已删除；FP32→FP16 转换单元集成在 TE 中，SFU 不持有转换单元。

每 worker 配置 64 TU、32-lane FP16 ALU、4 个 SFU special bank，以及 1 个 TE 转换器。保留本项目的 Prefill/Decode 调度、64-key online Attention、原位 KV append，以及真实 Merlin/Ramulator2 数据通路。

Decode 专项入口、TE/TU/CU/LTCM 命名与每 worker 64 TU 映射见 [Decode 数据流说明](experiment/decode_20261109/README.md)。

运行、数值契约与拓扑见 [实验说明](experiment/README.md)。当前验收和端到端延迟见 [迁移报告](experiment/architecture_20261109/REPORT.md)。`docs/`、旧 acceptance 文件和四阶段测试记录是历史资料，不能作为当前库的验收依据；旧 native precision/placement TE 扩展不属于当前支持接口。

```bash
cd /data/jjgong/LLM/prefill-decode-hybrid
python3 experiment/run.py --managers 1 --prompt 17 --decode 2
python3 experiment/verify_current_architecture.py
```

默认使用真实 NoC/HBM；`--backend interface` 使用相同新架构的接口传输模型。当前范围为确定性合成权重的单 request 推理模拟，不包含预训练模型精度验证。所有新加速器延迟统一报告 cycles。

最新完整 Prefill–Decode 测试及 TU 忙周期利用率见 [固定 Decode 映射验收](experiment/prefill_decode_20261109/REPORT.md)。

S1024/H2048、完整128256词表的当前优化版验收见 [软件数据流优化报告](experiment/optimized_dataflow_20261109/REPORT.md)。报告明确列出已实现和未完整迁移的优化，勿将其等同于主项目完整流水。
