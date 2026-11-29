# XTileMC 指令移植与 GEMM 对照（2026-11-23）

在本工作区的 Vanadis/RoCC 路径中，`tm.submit` 使用 `custom-0 / funct3=7 / funct7=0x15`，`tm.wait` 使用 `custom-0 / funct3=3 / funct7=0x16`。提交读取 worker GM 中的 XTileMC v0.1 描述符，校验 24 字节头和 256 字节 GEMM payload，再交给现有 Tile Engine。成功提交返回每核 token，完成后等待消费该 token。畸形输入通过长度、对齐及描述符检查处理，版本不匹配返回 `Unsupported`。旧版零操作数窗口命令继续可用。[ABI 定义](../src/sst/elements/golem/isa/xtilemc_isa.h) · [RoCC 实现](../src/sst/elements/golem/rocc/roccAnalog.h)

当前接入覆盖 v0.1 GEMM。v0.2 多精度 payload 需要对应的 Tile Engine 执行契约。全模型的 `experiment/run.py` 仍通过 `HybridRuntime` 和 `HybridDispatch` 调度，以下测量覆盖原生 RISC-V GEMM。[全模型派发](../src/sst/elements/golem/hybrid/hybridRuntime.cc)

## 同构建对照

两组使用同一 Vanadis/RoCC、Tile Engine、Merlin、Ramulator2 构建。每轮配置 4 个 manager、16 个 worker、每 worker 64 个阵列和 4 个数据 HBM 节点。每个形状使用相同的 FP16 HBM 初始镜像、矩阵分块和权重布局。三个形状分别激活 1、4、16 个 worker。两条路径的每个完整 C 文件逐字节相同，独立参考采样均通过且最大绝对误差为 0。

| GEMM M×N×K | 有效 worker | 旧窗口命令（cycles） | XTileMC 指令（cycles） | 延迟增加 | 描述符开始到 Tile Engine 启动的平均变化（cycles/worker） |
| --- | ---: | ---: | ---: | ---: | ---: |
| 256×256×128 | 1 | 4,967 | 5,382 | 8.36% | +351.0 |
| 512×2048×256 | 4 | 21,446 | 22,020 | 2.68% | +555.5 |
| 1024×4096×256 | 16 | 28,318 | 30,826 | 8.86% | +565.0 |

边界从最早的 guest 描述符开始时间到最晚的 Tile Engine 完成时间，包含末次 C 写回 ACK，首尾均计入。SST 为 1000 ticks/cycle。测量同时覆盖 guest 的 ABI 封装、描述符写入、提交以及实际执行。上表的启动前均值变化无法从单次配对进一步分摊到单条指令，也不能直接从端到端差值中相减。最大形状的计算活动总量两边均为 270,336 worker-cycles，等待和访存到达时序发生变化。三个测试点均未观察到性能改善。

完整 C 输出 SHA-256 依次为 `1e03ea72a7a6033c5589a499b1bca3229150800b10cf0d159547ae294f6fc2fe`、`5d97dc90e4835e22af0ee1039dd0aa9c756af228e60112688642fecd9e106614` 和 `de3a19faf02634cde80524cb11c119395c5d440cfbfda7d88ffdbfe122862c14`。同构建 `libgolem.so` 的 SHA-256 为 `40db84ed62821537d342645e357fd66ef1811e86843350395c31d69dbe966623`。

## 复现

从 Hybrid 项目根目录运行。将 `SST_INSTALL_LIB_PATH` 指向包含本工作区构建的 Golem、匹配的 Merlin/memHierarchy 和 Vanadis 的同一 SST 库目录。Golem 构建使用 `golem.cc`、`sfu/sfu.cc`、`globalmemory/globalmemory.cc`、`requestscheduler/requestscheduler.cc` 和 `groupctrl/groupctrl.cc`。切换 `GOLEM_XTILEMC_V01` 即可比较两条路径。

```bash
m=1024 n=4096 k=256
for mode in 0 1; do
    out="$(mktemp -d)"
    GOLEM_XTILEMC_V01="$mode" GOLEM_WORKER_COMMAND_PROCESSOR_ENABLE=1 \
    GOLEM_TE_ENABLE=1 GOLEM_ATTENTION_KV_BUFFER_COUNT=1 \
    GOLEM_ARTIFACT_ROOT="$out" GOLEM_TEST_BINARY="$out/guest/test_noc_dma" \
    bash test/golem/run_noc_dma_pipeline.sh \
        --mpi-ranks 1 --groups 4 --num-cores 20 --gemm-cores 20 \
        --num-mem-nodes 5 --mem-node-size 134217728 --mesh-dim-x 4 \
        --gemm-m "$m" --gemm-n "$n" --gemm-k "$k" \
        --gemm-block-m 64 --gemm-block-n 64 --gemm-block-k 64 --dtype fp16 \
        --tensor-source sample --tensor-a "$out/a.bin" --tensor-b "$out/b.bin" \
        --dump-c "$out/c.bin" --verify-c --memory-backend ramulator2
done
```
