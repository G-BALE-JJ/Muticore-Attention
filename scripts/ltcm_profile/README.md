# LTCM/SFU 被动 profiling

`analyze.py` 解析已有的 `[RESOURCE_INTERVAL]` 和 `[SFU_ROW_PIPELINE]` 日志，不改变仿真行为。它用于 Phase 1 的第一轮被动分析。

重建当前 runtime 后，在一次实验前设置：

```bash
GOLEM_LTCM_PROFILE=events python3 experiment/run.py --legacy --optimized-dataflow --out /path/to/run
```

runtime 会在 `trace.csv` 旁边写出 `trace.csv.memory.csv`，记录真实 LTCM local read/write 的提交和 ACK，以及当前 optimized-dataflow resident tensor 的 publish/reclaim。关闭 `GOLEM_LTCM_PROFILE` 时不创建该文件，也不执行这些输出路径。

```bash
python3 scripts/ltcm_profile/analyze.py \
  /path/to/first-run/sst.log \
  /path/to/second-run/sst.log \
  --out /tmp/ltcm_profile.json
```

若已有 memory profile，可按相同顺序传入：

```bash
python3 scripts/ltcm_profile/analyze.py run/sst.log \
  --memory run/trace.csv.memory.csv --out /tmp/ltcm_profile.json
```

输出包含每个 domain/resource/core 的请求数、字节数、busy union、排队等待、服务时间和观察到的 queue depth，以及 SFU row/staging 的 high-water 和 backpressure。

当前运行时尚未实现 4 KiB 块分配，因此该工具不会伪造 `largest_free_run` 或碎片率；`reclaimable_bytes` 在块级 reader lifetime 尚未实现前保持为 0。resident occupancy 和真实 local I/O 事件已经可以观测。

## 4 KiB shadow profiling（2026-11-20）

适用于当前 **real backend / 非 banked 1R1W GM**，开启方式：

```bash
GOLEM_LTCM_PROFILE=shadow HYBRID_HOST_FP16_SIMD=1 python3 experiment/run.py --legacy --optimized-dataflow --out /path/to/run
python3 scripts/ltcm_profile/shadow.py /path/to/run --out /path/to/analysis
python3 -m unittest discover -s scripts/ltcm_profile -p 'test_shadow.py'
```

此模式仍写原有 `trace.csv.memory.csv`，新增 `ltcm_blocks.bin`，独立于 `GOLEM_RESOURCE_TRACE_DOMAINS`/core/window 过滤。后者记录真实 GM port 的所有 local read/write 客户端，以及 DMA 从提交到 callback ACK 的 pin 区间；不是仅 runtime wrapper 的 I/O。`GlobalMemoryImplement` 的 native requests/bytes 与新 trace 逐 worker 核对。写队列等待期也视作 pin，避免在生产者写入尚未完成时回收。

二进制格式为每条 10 个 little-endian uint64（当前 x86 主机）：`worker, kind, request, client, submit_tick, start_tick, done_tick, physical_address, bytes, ok`。kind=0 read，1 write，2 DMA destination pin，3 DMA source pin，4/5 untimed read/write（出现则 audit 失败）。client 枚举为 DMA=0、RoCC=1、SFU=2、TE=3、Control=4、ProjectionOracleOperand=5。native SST ticks / 1000 = cycles；保留 sub-cycle 精度。

### 三步分别完成什么

1. **按块登记占用**：将物理地址转为 worker-local offset，再按 4 KiB 分块。按 input scratch、weight staging/share、partial C、resident、score、KV、DMA 分类。预留地址范围、已写入数据占用和未来还需要的数据分开统计；TE private C SRAM / SFU pipeline capacity 不计入 2 MiB GM。
2. **跟踪消费者**：写入产生独立 generation，partial write 仅覆盖相交字节；同一块的其它数据保持原版本。实际 reader 按 `(worker, block, generation, request, client)` 登记到 ACK。同时从 program/residency 描述符重建未来 reader task 集合，核对每个 task completion 和已有 resident release fence。不会把最后编号的 reader 当作最后完成的 reader。
3. **影子回收**：完整执行后，利用实际未来读取判断每个块何时不再需要；同时保留 DMA/write pin。对 resident 额外计算“全部 reader task 完成后”的保守回收窗口。这里只产出离线评估数据，不修改分配器，不真的回收，也不改变预取。

### 输出

| 文件 | 含义 |
|---|---|
| `summary.json` | 每 worker 的峰值、byte-cycles、回收窗口、端口计数闭合、初始化/释放审计 |
| `timeline.csv.gz` | 每个状态变化时刻的 initialized / future-needed-or-pinned / hindsight-reclaimable block bytes |
| `role_timeline.csv.gz` | 按地址用途分开的相同占用时间线 |
| `byte_versions.csv.gz` | 块内每代字节范围、生产请求、最后 reader ACK、读取次数及覆盖/结束时间 |
| `consumers.csv.gz` | 每个实际物理 reader request 对应的块/代及 ACK 时间 |
| `planned_consumers.csv.gz` | 每个 resident 对应的未来 reader task 集合和完成时间 |
| `resident_timeline_wN.csv.gz` | 实际 resident reservation、物理消费完成后的回收潜力、task fence 后的保守回收潜力 |

### 如何解释

`initialized_block_bytes` 包含已经写过但仍残留旧数据的缓存/scratch，并不是动态 allocator 的 allocated bytes。scratch 和 cache 是固定地址所有权，现实现没有独立 free 调用，因此只能把覆盖/请求结束作为存放终点；**有实际 release 事件的 resident timeline 才能与现有分配器释放时间比较**。

`hindsight_reclaimable` 是看完整次运行后计算的上界观测，不是当前 runtime 可查询的 free bytes，更不是已有在线策略可以立即释放的空间。不能据此跨 input/weight/resident 等所有权边界重新分配。`largest_unneeded_run_bytes` 不跨用途边界，排除 control/status/unassigned，但仍不是动态 free-list。

原有 memory CSV 的 `free_bytes` 仍只是 `2 MiB - resident tensor bytes`，不是全 GM 空闲容量；`reclaimable_bytes` 仍为 0。新 shadow 结果放在单独的输出列，避免给旧列悄悄改变语义。

本工具要求完整成功的数值验收，不支持从截断 trace 推测未来 reader；banked GM 必须进一步加 beat-level trace，当前检测到该模式会拒绝通过 audit。它不包含 NoC/HBM 中的数据占用，也不把 SFU row/staging 当成额外已实现的 SRAM。

DMA pin 还会与 DMA client 的真实 landing/extraction 字节数闭合核对。当前 shadow pin 来自 callback DMA API；若其它 workload 走 token-only async 或 controlled-DMA 分支而没有对应 pin，审计会失败，不能用其结果宣称安全回收。此时应先给该分支补充 pin，再做同库验收。

`resident_timeline_wN.csv.gz` 另给出当前 residency pool 内的 `whole_block_free_bytes`、`largest_whole_block_free_run_bytes` 和 `whole_block_external_fragmentation = 1 - largest/free`（无空闲时为 0）。pool 范围来自本次 manifest 的 `reserved_ltcm_regions`；只统计完整空闲 4 KiB 块，因此是现有细粒度字节分配器可用空间的保守块视图。两个不相邻的预留区域本身就会产生非零 fragmentation，即便还没有分配任何对象，也不能把该值全归因于分配策略。

请求结束时尚未收到 `resident_release` 的对象标记为 `resident_end_censored`，其占用时间线仅截断在本次测量终点；`resident_release_gap_cycles_*` 和 `conservative_task_fenced_release_gap_cycles_*` 只统计真正释放的对象。空间×时间面积则包含观察窗口内所有 resident 区间，不能解释成结束时发生了 free。
