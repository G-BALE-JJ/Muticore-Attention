# S1024 / S512 跨 KV tile Attention 驻留实验

## 实验设置

标准 H2048、L2、16 workers、Prefill + 1 Decode。每个序列长度的四组共用输入、独立 oracle、SST 构建和 Merlin/Ramulator2 配置。三个动态组使用相同依赖图，固定布局组沿用地址复用依赖。每 worker 共享 LTCM 为 2 MiB、512 页和 64 目录项，读写各 256 B/cycle，TE 私有 partial-C SRAM 读写各 256 B/cycle。TTFT 从请求开始计到首 token 的 HBM 写入 ACK 和 manager 完成。完整请求计到 Decode 和最终排空。Prefill TU 利用率分子为原生计数的实际计算忙 cycles。

| 组 | 策略 |
|---|---|
| 固定 | 默认布局 |
| `joint` | 全量动态 LTCM，Gate/Up 联合准入与有限重试 |
| `headroom` | `joint` 加跨 KV tile 的 Attention `.out` 优先准入，目录余量要求从 24 降至 16 |
| `retry` | `headroom` 加最多 64 cycles 的回收重试 |

每个候选输出必须由同 worker、同 query 的下一 KV tile 作为完整状态读取。planner 只生成生产者与消费者的对应关系。Hybrid manager 在运行时请求页和目录项，分配器从全局空闲页中选址。重试要求分配器可见至少一个已关闭且无访问 pin 的对象。超时后在生产前走 HBM 回退路径。发布和释放沿用真实写入 ACK 和最后一个 reader 的关闭协议。

## 复现

在项目根目录执行。为两个形状分别指定已有的独立 oracle 目录。

```bash
out="$PWD/experiment/results/ltcm_attention_replay"
mkdir -p "$out"
export HYBRID_BUILD_DIRECTORY="$out/build"
python3 experiment/build.py

for prompt in 1024 512; do
  source_dir="/data/jjgong/.ltcm-eval.a0JKrX/s${prompt}-fixed_source"
  python3 experiment/run.py --source "$source_dir" --prompt "$prompt" --decode 1 \
    --ltcm fixed --out "$out/s${prompt}-fixed"
  for policy in off headroom retry; do
    name="$policy"
    if [[ "$policy" == off ]]; then name=joint; fi
    python3 experiment/run.py --source "$source_dir" --prompt "$prompt" --decode 1 \
      --ltcm segmented --ltcm-ffn-admission joint --ltcm-attention-admission "$policy" \
      --out "$out/s${prompt}-$name"
  done
done

python3 scripts/ltcm_profile/evaluate.py "$out"/s{1024,512}-{fixed,joint,headroom,retry} \
  --out "$out/summary.json"
```

逐条跨 tile 交接的计数保存在 `trace.csv.ltcm.csv.attention.csv`。消费者读 cycles 从发出对旧 `.out` 的第一笔逻辑读取计至整个操作数可用，涵盖真实 SRAM 或 HBM 请求路径。申请失败出现多次时，每次均计数。目录高水位统计包括所有用途。

## 结果

每组均通过全部张量逐位校验、精确 KV 校验和架构审计。动态四组的依赖文件、逻辑对象表及 attention continuation 表相同。固定与动态组加载相同的计算和传输库及 SST 配置。Prefill TU 忙周期在每种序列长度下四组相同，S512 为 996,057,088，S1024 为 2,021,564,416。

| 形状 | 策略 | TTFT cycles | 完整请求 cycles | Prefill TU 利用率 | Prefill HBM 读 B | Prefill HBM 写 B |
|---|---|---:|---:|---:|---:|---:|
| S512 | 固定 | 5,142,418 | 6,293,342 | 18.915% | 1,715,679,744 | 62,106,116 |
| S512 | `joint` | 5,201,450 | 6,341,047 | 18.699% | 1,718,639,488 | 73,894,404 |
| S512 | `headroom` | 5,231,970 | 6,378,426 | 18.592% | 1,725,133,312 | 70,633,988 |
| S512 | `retry` | 5,244,560 | 6,393,327 | 18.547% | 1,724,994,048 | 70,593,028 |
| S1024 | 固定 | 10,213,672 | 11,353,967 | 19.329% | 2,857,089,536 | 84,126,212 |
| S1024 | `joint` | 10,831,847 | 12,059,672 | 18.226% | 2,980,952,576 | 192,113,156 |
| S1024 | `headroom` | 10,653,907 | 11,814,154 | 18.530% | 2,950,404,608 | 161,753,604 |
| S1024 | `retry` | 10,694,073 | 11,899,420 | 18.461% | 2,947,693,056 | 158,894,596 |

目录余量从 24 降到 16，让 S1024 的跨 tile 输出发布从 3,542 增至 6,325 个，共 7,680 个，约从 46.1% 增至 82.4%。对应消费者 HBM 回读由 33,898,496 B 减到 11,100,160 B，少 22,798,336 B。完整请求比 `joint` 缩短 245,518 cycles，但仍比固定布局多 460,187 cycles。最多 64 cycles 重试进一步发布到 6,443 个，消费者回读降至 10,133,504 B，较 `joint` 少 23,764,992 B。完整请求比 `joint` 缩短 160,252 cycles，但比 `headroom` 长 85,266 cycles。两种新策略都还没有胜过固定布局。

S512 下 `headroom` 和 `retry` 也都慢于固定布局。重试 166 次，跨 tile 输出本地交接从 `joint` 的 1,029 个增加到 1,658 个，HBM 回读只减少 92,768 B；完整请求却比 `joint` 多用 52,280 cycles。固定组比 `joint` 少用 47,705 cycles。低压力形状没有从这次准入放宽中获益。

因此，驻留优先级确实提高了动态版的跨 tile 输出驻留率，也降低了相应回读。它没有把这些流量减少转化成相对固定布局的端到端收益。S1024 的 `retry` 在 7,680 个候选中仅带来 1,079 次 Attention 重试，目录余量降低本身贡献更大。下一步应先分析因 `headroom` 增长的 SRAM 页占用、被挤出的 score/P/scale 和 KV/激活读流量，再比较更精细的目录余量与跨核拖尾。当前不应把动态驻留改成默认策略。

完整原始目录和逐对象 profiler 在 [配对运行与汇总](../experiment/results/ltcm_attention_20261126/verified)。本轮实现、复现命令与失败版本保留在同一日期目录，`verified` 子目录是通过校验的最终重跑。

## 第二轮归因结果

新增的 [逐层/worker/角色分析器](../scripts/ltcm_profile/role_attribution.py) 将 trace.csv 的任务键与程序 descriptor 对齐，再按逻辑张量名、Prefill 层、worker 和动态用途汇总已完成任务的 HBM 字节。重复任务键先检查其输出角色与层一致。分析数据在 [role_attribution.json](../experiment/results/ltcm_attention_20261126/verified/role_attribution.json)。Decode 另列，以下结论只计算 Prefill mode。

| S1024 Attention 角色 | 动态 joint 相对固定布局的 HBM 读增量 B | HBM 写增量 B |
|---|---:|---:|
| QK score | 7,028,736 | 24,707,072 |
| Softmax | 24,707,072 | 24,084,480 |
| PV | 13,197,312 | 1,564,672 |
| 旧在线状态 .old | 45,940,736 | 11,116,544 |
| 在线输出状态 .out | 12,681,216 | 34,152,448 |
| Attention 合并输出 | 0 | 229,376 |

Attention 合计新增 **103,555,072 B 读、95,854,592 B 写**。全 Prefill 新增 **123,863,040 B 读、107,986,944 B 写**。所以即使动态管理把跨 tile .out 保存在 LTCM，完整的 Attention 数据链仍有 score、P/scale、PV、.old 等明显回退。FFN 的主要 Gate/Up 流量近似不变，Attention 流量差是整体增量的重要来源。joint 下所有 Prefill 任务仍有约 684.6 MB HBM read 没有被当前逻辑张量名分类。这主要来自名称没有 layer 前缀的权重/输入类流量，归因脚本明确保留为 other，未将它算作某个 Attention SRAM 回退。

S1024 headroom 相对 joint 的 Prefill HBM 读、写分别少 **30,547,968 B、30,359,552 B**。其中 .old 读少 25,165,824 B，.out 写少 22,814,720 B；PV 写却多 1,597,440 B。回退变化存在用途间置换，因此减少单类流量不能直接视为总收益。S512 也有类似迹象，.old 和 .out 流量降低的同时，PV 读取和 Softmax 写入上升，最后的端到端时间没有改善。

S1024 各动态组每 worker 峰值占用约 342–362/512 页，目录项峰值为 64。页容量拒绝只有 17 次，目录拒绝约 17,000–20,000 次，当前主要准入压力在对象目录。headroom 的 Prefill 最晚 worker 减中位 worker 拖尾降至 7,399 cycles，优于 joint 的 31,347 cycles，但仍高于固定布局的 5,921 cycles。动态策略改善了 worker 结束时间分布，整体延迟仍更慢。

第二层 Attention 外包窗口从固定布局的 5,306,347–6,016,745 cycles 移到 headroom 的 5,621,513–6,457,154 cycles，完成晚约 440,409 cycles。这是窗口边界差异，不能直接解释成同等长度的关键路径等待。现有 trace 没有逐任务 ready cycle、LTCM grant cycle 和阻塞原因，无法判明第二层晚启动由 DAG 依赖、目录准入还是 HBM/NoC 仲裁导致。

逐对象的 Attention profiler 目前只覆盖跨 tile .out，SST allocator 报表只给用途汇总，尚不能指出具体哪个 live object 让某次 score/P/scale/PV/.old 申请失败。下一步先补统一的按 task/role reserve 与拒绝记录，包含当时占用目录项、占用者、关闭但尚未回收的对象及预计释放 cycle，同时在 ready queue 记录任务变 ready、grant、首个输入 ACK 和 retire cycle。随后再扫描目录余量和重试窗口，继续用固定布局、joint、S512/S1024 作同构建对照。新增 HBM 字节和重叠 service cycles 都用于定位，端到端是否变快仍以 TTFT 与完整请求 cycles 判定。
