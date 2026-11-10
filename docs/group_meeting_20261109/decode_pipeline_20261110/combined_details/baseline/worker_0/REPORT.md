# Worker 0：单 worker TU 利用率

固定选择 worker 0，只统计其 64 个 TU；Prefill 与 Decode 均来自同一次正式验收，Decode 为两步累计。不改变模拟器、执行图或测量边界。

## 阶段统计

| 阶段 | 阶段 cycles | TU 忙周期之和（TU·cycles） | 阶段平均利用率 | 峰值 TU | 峰值空间利用率 |
|---|---:|---:|---:|---:|---:|
| Prefill | 44,550,922 | 126,349,312 | 4.431352% | 64 / 64 | 100.000% |
| Decode | 11,114,247 | 787,456 | 0.110705% | 64 / 64 | 100.000% |

阶段利用率 = 本 worker 的 TU 忙周期之和 / (64 × 完整阶段 cycles)。包含该 worker 等待其他 worker、依赖、数据的空闲周期。

## 分算子统计

| 算子 | Prefill 窗口内利用率 | Prefill 峰值 TU | Decode 窗口内利用率 | Decode 峰值 TU |
|---|---:|---:|---:|---:|
| QKV | 8.1444% | 64 / 64 | 0.1110% | 2 / 64 |
| WO | 7.8920% | 64 / 64 | 0.1042% | 2 / 64 |
| Gate/Up | 6.9751% | 64 / 64 | 0.1231% | 8 / 64 |
| Down | 3.7049% | 64 / 64 | 0.0619% | 2 / 64 |
| LM Head | 0.1515% | 1 / 64 | 0.1241% | 64 / 64 |
| Attention QK | 3.5002% | 64 / 64 | 0.1434% | 1 / 64 |
| Attention PV | 4.6595% | 64 / 64 | 0.1452% | 1 / 64 |
| Other (SFU / data / control) | 0.0000% | 0 / 64 | 0.0000% | 0 / 64 |

算子窗口内利用率 = 该算子在本 worker 上的 TU 忙周期之和 / (64 × 该算子在本 worker 上执行窗口的并集长度)。窗口为 worker_start_cycle 至 worker_end_cycle，包含任务内搬运、计算、写回等服务，排除任务之间空档。没有该算子任务的窗口时返回 0，需结合 CSV 的 tasks 判断。

注意：阶段平均利用率与算子窗口内利用率使用不同时间窗口，不能直接比较。单 worker 的结果不是把全机百分比乘以 16：分子也只保留该 worker 的工作量。负载均衡时，单 worker 的阶段平均值可能与全机值接近。worker 0 是固定样本，不代表所有 worker；全机峰值不能由它乘以 16 推算。

## 校验及产物

- 每个任务原生 TU 计算启动数与 program.bin 描述符匹配。
- 阶段平均利用率与正式 tu_utilization.json 中 worker 对应条目一致。
- [CSV](statistics.csv) / [JSON](statistics.json)。
- [占用图 PNG](utilization.png) / [PDF](utilization.pdf) / [可编辑 SVG](utilization.svg)。仅展示空间峰值和 TU 计算利用率，不展示时间利用率。

复现：`python3 ../single_worker.py --worker 0`；生成图表需 matplotlib，当前环境使用 `PYTHONPATH=/tmp/jjgong-plot-tools`。
