# Hybrid 架构迁入主项目

2026-11-29 将 Hybrid 的 TE、SFU v5、LTCM、Prefill/Decode 运行时及实验源码迁至 `/data/jjgong/LLM`。原有分阶段入口和 packed GEMM 仍使用主项目。旧 packed-GEMM 描述符和 XTileMC 描述符通过各自的 magic 进入同一个 TE，提交和等待使用各自的令牌范围。历史实验整体移动到 `experiment/results/`，保留硬链接和过去运行的 provenance。

## 真实后端带宽

| 部件 | 当前 Hybrid 配置 |
|---|---:|
| NoC mesh 链路 | 512 GB/s |
| 路由器 crossbar | 1,024 GB/s |
| GM/LTCM NoC 网口 | 256 GB/s |
| 每个 HBM 节点的 NoC 网口 | 512 GB/s |
| 每个 HBM2E 节点的后端配置峰值 | 320 GB/s |
| 2 MiB 共享 LTCM SRAM，每 worker 1 读端口和 1 写端口 | 读写各 256 B/cycle |
| 64 KiB TE 私有 partial-C SRAM | 读写各 256 B/cycle |

HBM 后端的配置峰值由 8 个通道、每通道每 DRAM cycle 32 B 和 1.25 GHz 得出。四节点合计 1,280 GB/s。实际服务吞吐取决于请求分布、DRAM 时序和共享路径。Hybrid 路由配置继续使用 4×6 mesh、72 B flit 和 128 KB 路由端口缓冲。每次真实后端运行在 `resolved_network.json` 记录 NoC 与 SRAM 速率，在 `provenance.json` 记录 HBM 配置和所加载库的哈希。[运行配置](../experiment/real_config.py) · [存储与网络配置](../experiment/architecture.py) · [HBM2E 模型](../test/golem/architecture/ramulator/hbm2e_2500.py)

## 主项目入口

```bash
cd /data/jjgong/LLM
python3 experiment/run.py --prompt 512 --decode 0 --out experiment/results/my-s512
```

历史实验的日志和 provenance 保留原始绝对路径。复现实验使用主项目目录下的相对路径和当前构建入口。迁移期间用当前 Golem 头文件一并重建本地 Golem、Merlin、memHierarchy 和 Vanadis，避免分阶段入口混用不同版本的消息布局。[实验入口](../experiment/README.md) · [验证目录](../experiment/results/architecture_migration_20261129)

## 验证

主项目重跑 S512 纯 Prefill 的全图延后落地实验，TTFT 为 4,919,309 cycles，14,489 个张量逐位一致，KV 精确，架构审计通过。相同程序、oracle、调度、任务轨迹、准入记录和输出与迁移前逐字节一致。官方 CLI 仍使用 `--decode 0` 运行纯 Prefill，本次端到端验证覆盖 S512。[带宽记录](../experiment/results/architecture_migration_20261129/s512-final/resolved_network.json) · [数值验证](../experiment/results/architecture_migration_20261129/s512-final/validation.json)

GEMM、Attention、GQA、Prefill 的 `--check` 均通过，另通过 39 项 Hybrid 回归和 9 项 LTCM 分析测试。现有 packed-GEMM 的 QKV 固定 guest 在真 NoC/HBM 上验证 16 个 worker，ABI 自测和数值检查通过。初次测试遇到旧安装库混用和验证器按旧日志标记查找完成事件的问题，重建相关库并适配日志解析后通过。[原生 QKV 验收](../experiment/results/architecture_migration_20261129/native-qkv-final/result.json)
