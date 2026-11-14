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

S512/H2048、完整 128256 词表的最新同库验收见 [FFN 流水与驻留优化](experiment/ffn_overlap_final_20261111/REPORT.md) 和 [精确复现配置](experiment/ffn_overlap_final_20261111/selected_config.json)。完整请求 19,120,077 cycles、Prefill 12,890,735 cycles；已实现 Gate/Up→SwiGLU 分块驻留和实际 TE/SFU 数学重叠，Down 全链细粒度流水仍未完成。

2026-11-12 输出/计算重叠的增量验收见 [FFN 细粒度流水筛选](experiment/ffn_fine_20261112/REPORT.md)：完整请求 19,057,537 cycles。Down M=32 因额外权重供数开销被淘汰；完整 SwiGLU→Down K 流水尚未完成。

SwiGLU→Down K=512 分段流水原型及数值验收见 [K-stream 报告](experiment/ffn_kstream_20261112/REPORT.md)。FP32 部分 C 接续和提前消费已实现，但完整请求退化为 22,640,422 cycles，未替代当前 19,057,537-cycle 性能验收版本。

2026-11-13：共享 LTCM 本地端口改为 **256 B/cycle**，沿用验收调度。Prefill 12,884,637 → 12,106,840 cycles，原生 TU 利用率 7.55% → 8.03%；21,727 tensors bitwise、KV exact、架构审计 PASS。详细边界、下界及图见 [LTCM 带宽对照报告](experiment/ltcm_bandwidth_20261113/REPORT.md)。TE 私有 C SRAM 保持原参数。

2026-11-13 低带宽对照（更正：不是参考项目实际预设）：设置 mesh link/xbar **25 GB/s**、GM NIC **128 GB/s**、HBM NIC **100 GB/s**；Merlin 协商后四个 HBM 接口单方向合计 **100 B/cycle**。LTCM 保持256 B/cycle。Prefill **42,494,989 cycles**、TU利用率 **2.289%**；完整请求的主机wall time **744.396秒**（含2次Decode）。全部数值验收通过。[历史低带宽报告、下界及图](experiment/network_aligned_20261113/REPORT.md)。此项仅对齐带宽，不代表flit、缓冲和拓扑完全一致；历史100 GB/s实验复现需显式设置旧带宽参数。

2026-11-13 实际参考预设更正与验收：参考启动脚本会自动加载 `configs/30_network.env`，实际为 **NoC link512 / xbar1024 / GM NIC256 / HBM NIC512 GB/s**；hybrid默认已更新，LTCM保持256 B/cycle。相同冻结库和程序下，Prefill **5,889,203 cycles**，较旧100 GB/s配置降低51.36%，TU计算利用率 **16.517%**；全部21,727张量逐位一致、KV精确一致、架构PASS。整次Prefill+2Decode主机wall time867.062秒，存在其他SST进程并发，不代表硬件延迟。[最新报告、下界及图](experiment/network_reference512_20261113/REPORT.md)。此前25 GB/s目录仅作低带宽对照，不是参考预设；本次只对齐带宽，flit、缓冲及拓扑保留hybrid原配置。

## 最新 S512 Prefill 优化验收（2026-11-13）

固定硬件和 FP16，20 个正式候选/对照均通过完整数值验收。选定配置 Prefill **5,137,315 cycles**（−12.77%），完整 Prefill + 2 Decode **7,516,277 cycles**（−8.63%），TU 利用率 **18.934%**，Prefill HBM 读取减少 **35.94%**。

```bash
HYBRID_HOST_FP16_SIMD=1 OMP_NUM_THREADS=2 python3 experiment/prefill_optimized.py --out experiment/my_prefill_run
```

详情、消融对照、wall time、下界与未完成路径见 [完整报告](experiment/prefill_complete_20261113/REPORT.md) 和 [配置](experiment/prefill_complete_20261113/selected_config.json)。仍未达到理论最优；完整 SwiGLU→Down K-stream 原型保持性能拒收。
