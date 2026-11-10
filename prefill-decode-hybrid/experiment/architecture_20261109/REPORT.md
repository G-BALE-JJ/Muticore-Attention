# TE / SFU v5 接入验收（2026-11-09）

状态：PASS。最新架构已接入当前独立工作区，旧 WorkerCommandProcessor 实现已移除，默认运行入口已改用 TE / SFU v5。旧架构仅保存在 `before/architecture.tar.gz`，不参与构建和加载。

## 当前结构

每 worker：64 TU、32-lane FP16 ALU、4 个 SFU special bank、1 个 TE FP32→FP16 转换器。TE 类为 `TileEngineAPI` / `TileEngineLocal`，slot 为 `tile_engine`，开关为 `tileEngineEnable`。

转换器完全归 TE 所有，包括排队、pump 事件、完成回调和统计。SFU 通过非拥有接口请求转换，SFU 内转换器数量为 0。转换器为 32 lanes、2 cycles latency、1 cycle II、最多 2 beats 在途；舍入采用 RNE，保留 subnormal。转换等待和背压已进入数据处理时序；这些周期参数是架构假设，尚未做 RTL/综合验证。

SFU v5 每 bank 为 EXP/SiLU/SQRT/RCP 单端口 packed PWL ROM，22,528 bytes/bank，90,112 bytes/worker；RSQRT 使用 SQRT 后接 RCP。SiLU 最大绝对误差预算 0.001。SFU、归约和 online softmax 状态仍逐操作 FP16。不存在 SFU 私有格式转换队列。

## Hybrid 适配

保留原有 Prefill→排空→Decode 调度、manager/worker 拓扑、原位 KV append、并行 GEMV 和预取。Projection 保持 FP16 乘加；Attention QK/PV 保持 FP16 操作数与 FP32 MAC。Attention 使用本项目 64-key tile 的 online softmax，独立参考契约升级为 `hybrid-online-tile64-fp16-v5`。没有将上游 8+8 PV-window 的不同舍入边界直接替换进来。

真实链路保持 GlobalMemory→Merlin→Directory→MemController→Ramulator2，未扩展 GM 容量或增加内存端口。为适配最新事件 ABI，重建了本地 Merlin/memHierarchy；保留逻辑 endpoint discovery 和 SFU 分块传输，真实 GM 请求上限为 4 KiB，接口模式为 1 KiB。

上游原样文件、Hybrid 适配文件和库哈希见 [migration_manifest.json](migration_manifest.json)。每次测试另存 `provenance.json`，六组真实端到端验收使用相同二进制；记录中的源码哈希与当前源码一致。旧 native precision/placement TE 扩展已退出当前接口范围；历史四阶段脚本、配置和报告不代表此次验收。

## 验收结果

7 项实验单元测试、27 项 SFU/转换器/ROM 回归、9 项 GEMM/Decoder/FFN 回归通过。日志分别为 `unit.log`、`sfu_regression.log` + `lut_recheck.log`、`gemm_regression_final.log`。SFU 首次运行中缺失的 ROM 生成脚本已补齐，受影响测试重跑通过。

六组真实 NoC/HBM 端到端测试全部通过，逐位匹配独立参考，包括中间张量、生成 token、KV 字节和未使用区哨兵。覆盖跨 64-key tile、两层模型、动态 GQA、parallel_n 和 parallel_n_prefetch。每组还检查真实控制消息、HBM 事务、32 个 Ramulator 通道、SFU 分块以及 TE/SFU 资源归属。

| 测试 | worker 数 | 端到端 cycles | 逐位匹配张量 | 架构审计 |
|---|---:|---:|---:|---|
| real_m1_s17_verified | 4 | 121,350 | 173/173 | PASS |
| real_m2_s65_verified | 8 | 224,068 | 273/273 | PASS |
| real_m4_l2 | 16 | 258,468 | 426/426 | PASS |
| real_m3_gqa | 12 | 101,570 | 367/367 | PASS |
| real_parallel_n | 4 | 100,547 | 173/173 | PASS |
| real_parallel_prefetch | 4 | 97,846 | 173/173 | PASS |

延迟边界：HBM 中已有 prompt 被准入，到最后一次 manager completion；包含 Prefill/Decode 切换、写回 ACK。1 GHz、timebase 1 ps，即 1000 ticks/cycle。排除初始化、tokenizer 和 CPU 指令模拟。不同配置不能直接作同资源性能比较，也没有由这些结果推断相对旧 v4 的加速。

接口模式与真实网络模式在相同输入下输出逐位一致；两种 parallel Decode 映射的输出也逐位一致。汇总与完整分阶段延迟见 [acceptance.json](acceptance.json)，各 case 的 `architecture_audit.json` 保存 TE 转换数量、资源与 ROM 审计。

## 复现

```bash
cd /data/jjgong/LLM/prefill-decode-hybrid
python3 experiment/verify_current_architecture.py
```

脚本复核已存在结果的源码/库哈希和数值证据；缺少 case 时构建并运行。新输入可直接使用 `experiment/run.py`，默认真实网络，自动执行架构审计。当前验证使用小型确定性合成权重，不代表预训练模型精度，也未覆盖 manager 数的所有取值。
