# TU 利用率图

图包含两个子图，不包含时间利用率曲线或柱形：

- (a) 峰值空间利用率：同一时刻最大活跃 TU 数 / 1024。
- (b) 平均 TU 计算利用率：所有 TU 计算忙周期之和 / (阶段周期 × 1024)。它等价于整个阶段平均活跃 TU 比例，包含空闲时段，区别于“只在有计算时平均”。

两个子图的纵轴范围不同（0–50% / 0–5.5%），均从零开始，以明确显示较低的平均占用。柱上直接标注百分比，Decode 平均值显示到三位小数。TU 计算占用不是 CU 有效 MAC 效率；没有扣除填零操作。

数据：`prefill-decode-hybrid/experiment/optimized_dataflow_20261109/formal/tu_utilization.json`，单请求 S1024/H2048/FFN8192/L2/V128256、16 workers、1024 TU，Prefill 后两步 Decode。Decode 含 56 cycles 模式切换。统计包括阶段内访存、SFU 与等待时段作为分母，但这些不计入 TU 计算忙周期。

文件：600 dpi PNG；矢量 PDF；保留文字的 SVG；CSV 原始数据；可复现 Python/Matplotlib 脚本。图中文字采用英文衬线字体，白底、细线、低饱和度配色和纹理，可黑白打印。

建议图注：TU utilization of the full Prefill–Decode workload (S=1024, H=2048, two layers, 16 workers with 1024 TUs). (a) Peak fraction of simultaneously computing TUs. (b) Average fraction of computing TUs over each complete phase. The panels use different y-axis ranges. Occupancy is based on modeled TU computation intervals and does not measure useful CU-level MAC efficiency.
