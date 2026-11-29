# RISC-V 指令提交完整 Prefill 请求

2026-11-23。在 Hybrid SST 图中加入一个实验用 Vanadis 控制端。RISC-V guest 通过 `tm.submit` 提交预加载的唯一请求槽，使用 `tm.wait` 等待首 token 写回并收到 manager 完成通知。指令发射沿用 XTileMC 的 custom-0 编码。请求槽使用地址 0、宽度 8 字节的控制描述，执行计划来自当前运行预加载的 `program.bin`。这个 ABI 用于整请求原型，Prefill 的 GEMM、SFU、依赖与 worker 派发由现有 HybridRuntime 执行。[RoCC 接口](../src/sst/elements/golem/hybrid/prefillRoCC.h) · [RISC-V guest](../software/native/apps/prefill_guest.cpp)

对照组在模拟开始后直接启动 HybridRuntime，实验组在 RoCC 收到请求后启动同一调度器。每对共享计算库、传输库、程序镜像和参考镜像。实验组额外模拟一个带私有内存的 1 GHz 控制 CPU，worker、NoC、HBM 的硬件配置保持一致。各组包含一步 Decode，用于现有 KV 接续验收。

| 形状 | 直接启动的 Prefill cycles | 指令启动的 Prefill cycles | 差值 | RoCC 提交至等待应答 cycles | 逐位通过张量数 |
| --- | ---: | ---: | ---: | ---: | ---: |
| S17 / H256 / 1 层 / 4 workers | 96,726 | 97,186 | +460 (+0.48%) | 97,190 | 121 |
| S64 / H512 / 1 层 / 16 workers | 456,853 | 455,728 | -1,125 (-0.25%) | 455,732 | 233 |
| S256 / H2048 / 2 层 / 16 workers | 2,976,467 | 2,961,293 | -15,174 (-0.51%) | 2,961,297 | 6,332 |

Prefill 边界从 HBM-resident prompt 的 `request_begin` 到首 token 写回 ACK 后的 manager 完成。RoCC 边界从模拟器收到提交指令到生成等待应答，使用 1000 SST ticks/cycle。三组均观察到请求入口 2 cycles 和完成回送 2 cycles。guest 第一次发出提交前的启动时间为 4,690 cycles，表中两个边界均从启动后计时。

任务数、HBM 有效写入字节、阵列启动次数以及合并输出在每对中相同。S256 指令组 Prefill 的 HBM 有效读取多 40,960 字节。S256 的 Prefill 加一步 Decode 从 4,127,996 增至 4,159,541 cycles（+0.76%），从 request_begin 到最后一个 token 完成。两条路径开始计算的绝对时刻不同，DRAM 刷新与仲裁相位可随之改变，表中设备耗时差只代表本组实测。逐位参考、KV 精确检查和架构审计均通过。

## 复现 S256

从 Hybrid 项目根目录运行。将 `vanadis_libs` 指向包含兼容的 `libvanadis.so` 与 `libmmu.so` 的目录，按顺序运行控制组和实验组。两组使用相同的当前源码构建。控制组生成标准 S256 输入和 oracle，指令组直接复用这份输入。若要重放表中的历史输入，可从归档恢复 `S256_source`，再给两组传入相同的 `--source`。

```bash
python3 experiment/run.py --prompt 256 --decode 1 \
    --out /tmp/prefill-s256-control
source_dir=/tmp/prefill-s256-control_source
python3 experiment/run.py --prompt 256 --decode 1 --source "$source_dir" \
    --out /tmp/prefill-s256-xtilemc --xtilemc "$vanadis_libs"
```
