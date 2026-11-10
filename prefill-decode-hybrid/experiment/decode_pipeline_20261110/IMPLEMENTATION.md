# Decode / 单行 Prefill 流水实验（已完成）

目标：在固定 16 worker × 64 TU、单 operand context、既有端口与存储容量下，降低端到端 cycles，并提高真实 TU 计算平均占用。五组正式同构建对照已完成，完整结果见最终报告。

当前开关：`--gemv-pipeline --gemv-coalesce --prefill-single-row-n`。

- 取消整组 N 块的权重全部到齐后才计算的屏障；每个 TU 保持同一输出块和原 K 累加顺序。
- 最多四个现有权重 staging 槽位，地址 0x90000–0x98000。槽位所对应矩阵编程完成、输入分发完成并提交计算后，方可复用。
- 同时至多一个矩阵编程命令未完成，以免共享传输端口将输入分发堵在整串矩阵编程之后。
- 计算中的 TU 不装载新权重；其他 TU 的编程、DMA 可与其计算重叠。最后的 TU 计算可以与下一 K 块读取重叠。
- 宽且 K 完整的投影可合并最多四个相邻 N 块 DMA，有效 payload 不增加，实际请求仍走 NetworkMemory / DMA / NoC / Ramulator2。
- Prefill M=1 的宽投影可使用同一实现，正式规模覆盖 LM Head。多行 Prefill 和 Attention 不切换。

## 已完成的局部证据

- 19 项 Python 测试通过。包含调度变化不改变输入、oracle、token，尾块覆盖，以及重放描述符与正常生成器逐项一致。
- K=256、N=16384、4 worker 真实 GEMV：旧规则 155,589 cycles，最终候选 133,217 cycles；输出与未修改 HBM 区域逐位一致。
- 同一样例 worker 0 的矩阵编程/原生 TU 计算重叠从 0 增加到 6,208 cycles。
- 16 worker 两层小模型：旧规则 1,683,822 cycles，候选 1,677,100 cycles，TTFT 均为 1,201,869 cycles；逐位校验与架构审计通过。
- K=65/N=16385、K=129/N=513、K=128/N=16383 等尾块与多波次真实仿真通过。
- K=64、vocab=32769 的另一个小模型，旧规则 107,942 cycles，候选 114,690 cycles：存在回退，故选项保持显式启用，不能宣称对所有形状均有收益。

正式规模结果尚未出齐，不能用这些局部结果代替正式端到端结论。不完整 v1 正式运行因继续改进命令交错而主动停止，已标注 INCOMPLETE，不作为验收或性能证据。

## 正式第一组结果（已通过数值和架构验收）

旧规则：TTFT 44,550,922 cycles，平均 TPOT 5,557,123.5 cycles/token，总延迟 55,665,169 cycles。

组合候选：TTFT 44,888,699 cycles，平均 TPOT 6,494,599.5 cycles/token，总延迟 57,877,898 cycles。端到端回退约 3.98%，不采用。候选与基线均为 66,783 张量、968,281,347 值逐位一致，KV exact，架构审计 PASS。

worker 0 Decode 平均 TU 利用率：0.110705% → 0.094725%；矩阵编程/计算重叠：0 → 208,145 cycles。增加重叠没有缩短延迟。

追加对照：仅 Decode 流水＋合并、Prefill 保留原 worker 列区间、仅 Decode 流水不合并。最终是否采用由完整请求结果决定。

## 最终选定

仅启用 `--gemv-pipeline`，Decode 使用 `parallel_n_prefetch` 映射，不合并搬运，Prefill 保持旧路径。TTFT 44,550,922 cycles；TPOT 5,409,936 cycles/token；端到端 55,370,794 cycles。相比同构建原规则 TPOT 下降 2.6486%，端到端下降 0.5288%。20 项测试和五组正式端到端数值/架构审计均通过。选定参数保存在 selected_config.json。
