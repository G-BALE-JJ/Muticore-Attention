# Hybrid 基线与实验开关审查

标准入口为 `python3 experiment/run.py --prompt 512 --out <new-directory>`。纯 Prefill 的基础配置和已验收策略现在集中在 `experiment/architecture.py`。标准 CLI 直接应用这套设置，用户只需提供工作负载和输出位置。配置逐次记录在 `manifest.json`，参与运行的源文件与库记录在 `provenance.json`。

| 配置项 | 审查决定 | 依据 |
|---|---|---|
| 动态 LTCM、按 tile 交接、同核窗口延后分配 C | 正式基线 | S512/S1024 相对静态分配的首 token 分别减少 8.10%/8.22% |
| 图级 A 复用、真实回收后重试 Down、限时 K/V 预取 | 正式基线 | 同构建对照的首 token 从 4,725,871/9,373,617 降到 4,667,501/9,153,396 cycles |
| Down 按消费顺序读 B，与 TE 私有 C 配对 | 正式基线 | 联用使 S512/S1024 首 token 再减少 6,669/23,736 cycles。单项仅供历史对照 |
| 独立读者的驻留 tile 分组 | 移出运行时、规划器和 CLI | S1024 快 59,427 cycles，S512 慢 384 cycles。标准配置使用读者集合相同的分组 |
| 四页 DMA 落地页池 | 移出运行时与 CLI | S512/S1024 首 token 变慢 23,617/3,817 cycles。归档保留原始 trace、冻结库和实现补丁 |
| Down 旧版预取和跨核提前释放、LM Head 权重直达 | 移出运行时和 CLI | 端到端对照未通过基线验收 |
| 图级 A 复用、按需回收和 K/V 预取的对照 | 历史实验入口 | 对应 `--prefill-memory-policy` 的五种历史配置 |
| `--current-build` | 删除 | 原参数未参与分支，正式入口始终用当前源码构建 |

从标准入口和历史入口清理了已弃用的参数，历史入口保留 `--prefill-memory-policy`。移出了依赖废弃参数的 8 个脚本，并删除资源图归档中可重建的对象文件。归档保留原始 trace、汇总、图表、分析脚本、校验数据、组装镜像和冻结库。 [实现及脚本补丁](retired_prefill_trials.patch) · [动态布局验收](../prefill_default_20261204/REPORT_ZH.md) · [图级内存策略](../prefill_memory_policy_20261206/REPORT_ZH.md) · [Down 联用](../prefill_down_read_c_20261206/REPORT_ZH.md) · [分组](../prefill_resident_tiles_20261207/REPORT_ZH.md) · [DMA 页池](../prefill_dma_pool_20261207/REPORT_ZH.md)

审查同时覆盖 Hybrid 的纯 Prefill、Prefill 加 Decode、Decode GEMV 专项和低层自定义入口，以及 `test/` 下独立的四个阶段。标准混合请求继续由固定地址区和已选的 parallel-N Prefetch GEMV 运行。四阶段入口各读自己的 `baseline.json`，这些设置对应原生测试链，采用各自的验收口径。

## 正式入口复跑

| 长度 | 首 token（cycles） | 逐位一致的张量 |
|---|---:|---:|
| S65 | 2,472,703 | 1,433 |
| S512 | 4,660,832 | 14,489 |
| S1024 | 9,129,660 | 53,401 |

三个长度均通过 KV 与架构校验，程序镜像、任务 DAG、任务时间线和性能记录与各自已验收归档逐字节一致。S2 Prefill 加一步 Decode 通过逐位、KV 和架构校验。Decode GEMV 专项五组整形及尾形通过。四阶段主机检查和 43 项 Hybrid 单元测试均通过。四阶段检查发现旧的 GEMM 和 SiLU 测试替身缺少已采用接口的声明，已补齐替身声明。 [标准入口复跑数据](summary.json) · [Decode 专项验收](decode/acceptance.json)

清理后重新构建并复跑三个长度，首 token 周期、程序镜像、任务 DAG、任务时间线和组装输出均与上表对应的基线一致。S2 Prefill 加一步 Decode 再次通过，42 项当前 Hybrid 单元测试和四阶段主机检查通过。资源图归档的编译中间文件清理释放了 570.8 MiB，冻结库通过哈希核对。 [清理后复跑数据](cleanup/summary.json) · [混合请求验收](cleanup/mixed-s2/validation.json)

## 执行

标准入口可生成新的仿真结果。`replay.py` 和 `verify.py` 还需要本地归档的输入、程序镜像和参考运行文件。GitHub 提供验收汇总和分析材料。

```bash
python3 experiment/run.py --prompt 512 --out experiment/results/my-s512
python3 experiment/prefill_experiment.py --help
python3 experiment/results/prefill_baseline_20261207/replay.py --workspace /tmp/llm-prefill-replay
python3 experiment/results/prefill_baseline_20261207/verify.py --workspace /tmp/llm-prefill-replay
```
