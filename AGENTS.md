# Project reporting conventions

- 2026-12-07 standard pure Prefill policy is centralized in `experiment/architecture.py`. It combines the accepted segmented LTCM and `reuse-reclaim-kv` configuration with the paired Down B-read ordering and TE-private C policy. Use `experiment/run.py` for the standard model and `experiment/prefill_experiment.py` for historical memory controls. Retired branches, replay scripts, and end-to-end checks are documented in `experiment/results/prefill_baseline_20261207/REPORT_ZH.md`.

- 2026-11-17 default policy: `experiment/run.py` CLI and `experiment/prefill_optimized.py` select final_share_scatter for every prompt length, with the standard H2048/L2/16-worker shape. No shape-dependent baseline selection. Custom low-level CLI uses `--legacy`; Python run() API unchanged. S256/S512/S1024 acceptance: `experiment/prefill_generalization_20261117/REPORT.md`; S1024 regresses 0.83% but remains selected by user direction. Other lengths are unvalidated; ineligible FFN tails preserve original full-K descriptors.

- Report all new accelerator latency measurements, targets, comparisons, tables, and progress updates in **cycles**. Do not convert them to ms or us.
- Simulator tick timestamps may be retained as raw evidence, but identify the tick-to-cycle conversion explicitly in analysis outputs.
- Host preparation, simulation wall time, and validation wall time are separate from accelerator latency; label these explicitly if reported.
- Preserve the original units in archived historical evidence. New reports must use cycles and state their measurement boundaries.
- Keep fixed hardware resources and numerical contracts when evaluating software scheduling/dataflow changes. Adopt candidates using same-build paired end-to-end evidence, not isolated stage improvements.
- State the end-to-end objective for each Prefill experiment. Compare the entire Prefill graph and report how the change affects upstream and downstream waits, LTCM occupancy and useful residency, HBM traffic, and first-token latency.
- Map timing-relevant storage and queues to hardware resources in every simulator change. Model capacity, port and bandwidth contention, and backpressure. Any software container holding in-flight payloads must represent storage with these constraints.

# Experiment artifact retention

- After successful validation of each real-backend run, automatically delete the per-node `hbm_init_node*.bin` and `hbm_out_node*.bin` from that run's output directory. Keep the assembled `output.bin`, `golden.bin`, and validation evidence for later rechecks. Preserve the per-node files from failed or interrupted runs for diagnosis.

# SFU precision default

- All SFU computation entry points default to full FP16 arithmetic, including reductions, RMSNorm, and online softmax state. Keep architecture configuration, SFU component defaults, arithmetic helpers, and vector pipeline defaults consistent.
- Retain FP32 only as an explicit comparison mode (`GOLEM_SFU_INTERNAL_PRECISION=fp32`); never silently fall back to FP32.

# Current hybrid architecture (2026-11-09)

- The canonical entrypoint is `experiment/run.py`. Shared hardware settings and the standard Prefill policy live in `experiment/architecture.py`. The runner builds current project sources. References to dated experiment directories below identify archived evidence.
- Use TileEngineAPI/TileEngineLocal, slot `tile_engine`, parameter `tileEngineEnable`. Do not restore WorkerCommandProcessor.
- Each worker: 64 TU, 32 FP16 ALU lanes, 4 SFU special banks. TE owns the sole FP32-to-FP16 converter; SFU only requests conversion through its non-owning interface.
- Default converter: 32 lanes, latency 2 cycles, II 1 cycle, two in-flight beats, RNE with gradual underflow. These timings are architectural assumptions, not synthesis results.
- SFU v5 uses packed single-port PWL ROM for EXP/SiLU/SQRT/RCP, with RSQRT composed from SQRT then RCP.
- Preserve the hybrid tile-64 online attention FP16 boundaries and native TU projection/attention semantics. Do not substitute the upstream 8+8 attention graph silently.
- Migration snapshot: `experiment/architecture_20261109/REPORT.md`. Current Decode acceptance: `experiment/check.py decode`, with results in `experiment/results/decode/`. Historical acceptance files do not validate current binaries.

# Decode naming and software mapping

- Decode-only GEMV entrypoint: `experiment/decode_gemv.py`; this initializes one input vector and weights, executes no Prefill and validates against an independent oracle.
- Current worker slots: `tile_engine`, `tile_unit`, `ltcm` (real), `ltcm_interface` (interface). Keep manager control endpoints distinct.
- LTCM is the naming umbrella for existing GM and private local SRAM regions. `experiment/architecture.py:LTCM_LAYOUT` records existing storage; `golem.LTCM` implements the GM region through the original DMA/NoC implementation. Naming does not unify address spaces or add capacity/ports.
- `experiment/scheduling.py:partition_n` maps N tiles to fixed workers, then to up to 64 TU IDs per worker. Preserve per-output K accumulation order; do not silently introduce split-K or different rounding.
- Distinguish spatial TU allocation from compute busy-cycle utilization. Validate actual group launch/completion masks and same-build end-to-end output before performance claims.

# Optimized Hybrid dataflow

- Opt-in `--optimized-dataflow` uses `dataflow_plan.py` producer/consumer dependencies and bounded single-worker LTCM residency; keep existing capacities/ports and KV HBM ownership.
- `resident_observed.bin` contains actual producer completion observations for validation only. Never use it to feed runtime data or pretend it is physical HBM output.
- Current formal acceptance: `experiment/optimized_dataflow_20261109/REPORT.md`; dedicated upstream FFN/PV-Wo pipeline and full residency coverage remain incomplete. Do not claim all upstream optimizations are ported.
- FP16 underflow exponent -25 must round correctly around 2^-25; do not revert the gradual-underflow correction.

# Decode pipeline acceptance (2026-11-10)

- Same-build fixed-resource formal comparison selects `--decode-mapping parallel_n_prefetch --gemv-pipeline` for the accepted S=1024, 2-layer workload. Keep `--gemv-coalesce` and `--prefill-single-row-n` disabled in that selected configuration; their formal candidates regressed.
- Streaming uses four existing 8-KiB weight staging slots, a single operand context per TU, ready-TU launch, and unchanged per-output K accumulation order. No extra banks, ports, bandwidth or capacity.
- Selected end-to-end latency: 55,370,794 cycles; TTFT 44,550,922; mean TPOT 5,409,936 cycles/token. Baseline: 55,665,169 / 44,550,922 / 5,557,123.5. All 66,783 tensors bitwise, KV exact, architecture audit PASS.

# Attention pipeline acceptance (2026-11-11)

- Fixed S512/H2048/L2/HQ32/HKV8/d64/FFN8192/V128256, 16 workers, Prefill + 2 Decode: selected `complete_windowed` in `experiment/attention_final_20261111/run_variant.py`. Configuration and report: `experiment/attention_final_20261111/selected_config.json`, `REPORT.md`.
- Separate TE/SFU lanes include QK/PV and Softmax/vector updates; bounded one-tile lookahead, contiguous local transfers, single-reader score handoff, committed-KV prefetch and KV-head affinity. The cache carves 128 KiB from existing residency space; no added storage, ports or bandwidth.
- A largest-index reader is NOT a completion fence across lanes. Each resident output needs its own complete reader set; its last-reader fence must depend on all other readers before retirement or physical slot reuse. P and scale have separate reader sets. Preserve the regression in `experiment/tests/test_attention_concurrent.py`.
- Selected Prefill: 13,857,160 cycles; full request: 20,033,305; Attention service-window union: 749,241. Same-library baseline: 14,359,450 / 20,578,355 / 1,298,216. All 21,727 tensors bitwise, KV exact, architecture PASS. Service-window union is not exclusive critical-path attribution.
- The selected Attention resource lower bound is 149,760 cycles, including fixed EXP ROM throughput; it remains about 5 times below the measured window. Do not claim theoretical optimality, complete saturation, or acceptance for other shapes. Direct resident P input was rejected in a small-shape comparison and remains an unapplied patch, not runtime code.

# Attention critical-path diagnosis (2026-11-11)

- Passive SFU/ALU tracing and core/time output filters: `experiment/attention_critical_20261111/REPORT.md`. Detailed replay passes 21,727 tensors/KV/audit; all 23,123 task trace records are byte-identical to selected S512. No optimization is adopted by this diagnosis.
- Per-layer earliest Attention submit → last manager ACK spans total 749,510 cycles; 749,241 is the distinct execution-window-union boundary. Observed latest-DAG-predecessor chains close exactly; resource waits are charged at the blocked task, not a fully reconstructed cross-resource causal DAG.
- Softmax critical execution is 359,628 cycles; Update is 192,640. Their operand/publication phases total 333,586 cycles. Lookahead Sub admission blocks ready current EXP for 43,904 cycles; this is not a guaranteed speedup budget. EXP bank/ROM queue intervals have 100% ROM-port occupancy; lookahead-blocked intervals have 77.95%.
- Across serial critical Softmax tasks, all-row math spans total 183,024 versus EXP ROM throughput floor 149,760 cycles (81.83% port utilization). Critical Update jobs sustain 4,096 elements in 131 cycles versus 128 at 32 lanes (97.71%); a 16-element request beat does not imply half-width ALU use.
- Preserve FP16 rounding boundaries when exploring scale/add fusion. Mask/initial-alpha constant propagation is an unimplemented numerical-verification candidate, not an accepted performance result. QK/PV micro-attribution remains incomplete.

# Attention follow-up acceptance (2026-11-11)

- Report/config: `experiment/attention_followup_20261111/REPORT.md`, `selected_config.json`. Select `GOLEM_ATTENTION_NONBLOCKING_PREFETCH=1` and `GOLEM_ATTENTION_PACKED_P_OUTPUT=1` on the previous `complete_windowed` backbone. EXP predication and band streaming remain off.
- Same-library S512 control/P/predication: control 20,033,305 full / 13,857,160 Prefill / 749,510 Attention completion span; selected P 19,889,976 / 13,696,155 / 670,650. All 21,727 tensors bitwise, KV exact, audit PASS. The accepted frozen library directory is `experiment/build_attention_predicated`; source manifests and loaded-library hashes are in the campaign. The directory name does NOT mean predication is enabled.
- SFU writes already-FP16 P directly to its assigned resident LTCM region through real local memory ports; runtime registers visibility only after write ACK. `observedPackedP` is validation-only and must never supply PV operands. Preserve full resident-reader fences and FP16 boundaries.
- EXP constant elimination reduces native entire-request ROM reads 9,651,520 → 8,586,432, exactly matching descriptors, but full request 19,948,771 regresses relative to selected P. Banded input full request 19,911,144 also regresses versus selected P despite Attention span 633,491. Do not adopt on local-window gains.
- Banded input must launch a row only after its real input ACK. Early row completion must not reuse the context to fetch an unread future row. Initial screen_band was rejected; fixed candidate passes. Two frozen-build disabled controls have byte-identical task traces.
- Scale/add fusion and complete input/compute/output overlap are still unimplemented. This acceptance does not claim all proposed optimizations are complete.

# Attention SFU overlap acceptance (2026-11-11)

- Latest report/config: `experiment/attention_overlap_20261111/REPORT.md`, `selected_config.json`. On the accepted nonblocking-prefetch/packed-P backbone, select `GOLEM_ATTENTION_BAND_STREAM=1` and `GOLEM_ATTENTION_OUTPUT_BAND_ROWS=4`; EXP predication remains off. Frozen library: `experiment/build_attention_output_overlap`.
- Same-library S512 full-request selection: control 19,889,976 full / 13,696,155 Prefill / 670,650 Attention completion span; selected 4-row output 19,870,155 / 13,718,438 / 618,679. Attention improves 7.75%, full request improves 0.10%, but Prefill regresses 0.16%; do not claim all phases improved. The 16-row alternative improves both Prefill and full request (13,664,218 / 19,881,269), but is slower for the full request than the selected 4-row candidate. The 8-row candidate regresses full request and is not selected.
- All four formal runs pass 21,727 tensors bitwise, KV exact, architecture audit. Same program/oracle/library hashes; disabled new output path has a byte-identical task trace to the previous accepted P run. Source hashes and compact evidence are archived in the campaign.
- `AttentionRowDrain` is bounded metadata over existing tile payload, with one output write in flight. Preserve independent input/output tags, rejection rollback/retry, real local-write ACK publication, all-output-ACK task completion, FP16 boundaries and complete resident reader fences. No added payload FIFO, ports, bandwidth or hardware resources.
- Detailed small-shape native traces validate 2,418 cycles of math/output in-flight overlap and 634 cycles with input/math/output simultaneously in flight across 10 Softmax tasks. In-flight includes port queueing; these durations are not end-to-end savings or proof of simultaneous shared-port service.
- This implements SFU tile input/math/output overlap. PV still waits for full P task publication; row-wise PV launch and scale/add fusion remain unimplemented. The old 149,760-cycle ROM floor is a historical critical-chain reference, not a newly proven global lower bound for this schedule.

# FFN diagnosis and first-A-window residency acceptance (2026-11-11)

- Latest selected configuration/report: `experiment/ffn_diagnosis_20261111/selected_config.json`, `REPORT.md`. Select Attention bands=16 plus `GOLEM_REUSE_WINDOW_PIN_FIRST_A_WINDOW=1`; retain nonblocking prefetch/packed P and disable EXP predication. Frozen selected library: `experiment/build_ffn_a_residency`.
- Same-library Attention-16 paired control: 13,664,218 Prefill / 19,881,269 full cycles. Pinned A: 13,508,282 / 19,685,028, improvements 1.14% / 0.99%. Both pass 21,727 tensors bitwise, KV exact, architecture PASS. Disabled new path has a byte-identical full task trace to the previous Attention-16 run. Selected full request also beats the previously selected Attention-4 run.
- Pin the first K input window only for eligible long-K Projection tasks with enough unused A-to-B space. Original A offsets 0x10000–0x50000 remain pinned; transient K windows use 0x50000–0x90000. This occupies 256 KiB more existing LTCM, adds no SRAM/FIFO/ports, and does not overlap B/C/residency/score/KV/DMA regions. Real write ACK establishes readiness; all later consumers use real GM reads; reset metadata per task and preserve K order, rounding and C ownership. Direct A/Attention/incompatible shapes retain original behavior.
- Direct FFN HBM reads fall by exactly 25,165,824 bytes across 32 Down jobs, matching three saved 256-KiB input windows per task. Prefill/request net savings are 25,149,440 bytes: second-layer Attention has 16,384 bytes more net KV reads after scheduling changes. HBM writes do not decrease. Do not claim all FFN intermediate traffic is eliminated.
- Passive original control/Attention-4 diagnostic runs use a separate frozen `experiment/build_ffn_diagnostics`; both full traces are byte-identical to their originals. Same Down task 16097 gains 159,208 cycles: input-window load +162,579, other phases −3,371. Its input DMA mean transport latency rises 245.81→322.20 cycles with identical address/byte multisets; weight DMA mean decreases. Transport includes NoC/directory/controller/DRAM; internal arbitration/row/refresh attribution is not closed.
- Whole FFN uses `hybridRuntime.cc` / `ReuseWindowGemm`, not old ProjectionJob. Gate/Up task ordering, full producer completion before SwiGLU/Down, complete-A-window loading, K spill/restore and output ACK remain serial constraints; `independentOutput=false`, native output-compute overlap=0. No full Gate/Up→SwiGLU→Down tile pipeline is implemented.
- One-layer S512 FFN compute floor: 393,216 cycles at 65,536 MAC/cycle. Original current-traffic HBM / NoC floors: 721,716 / 2,243,953; sampled GEMM GM read-port floor: 2,642,304. The NoC bound uses max(read,write)/400 for full-duplex directions, not their sum. Resource floors are combined by max, not addition; current-traffic floors must be recalculated after dataflow changes. Pinned second-layer FFN: 3,986,653 cycles; revised HBM / NoC floors 711,885 / 2,212,496. No claim of theoretical optimality.


# FFN producer pipeline and rotating residency acceptance (2026-11-11)

- Latest S512 selection/report: `experiment/ffn_overlap_final_20261111/selected_config.json`, `REPORT.md`. Frozen library `experiment/build_ffn_producer_input`. Keep previous Attention-16/nonblocking/packed-P/Down first-window pinning; enable `GOLEM_FFN_PIN_INPUT_ACROSS_TASKS=1`, `GOLEM_FFN_PRODUCER_PIPELINE=1`, `GOLEM_FFN_ROTATE_RESIDENT=1`; keep `GOLEM_HYBRID_WEIGHT_SHARE=0`.
- Same-library full-request control 19,685,028 / Prefill 13,508,282 cycles; selected rotating candidate 19,120,077 / 12,890,735, improvements 2.87% / 4.57%. FFN core spans 3,861,913→3,554,936 and 3,986,653→3,757,732. Native TU utilization 10.18%→11.06%, 9.86%→10.46%. All four candidates pass 21,727 tensors bitwise, KV exact, architecture PASS. Reused controls/unrotated full runs are explicit symlinks and use the exact same frozen library; disabled full trace equals previous selected byte-for-byte. Disabled new allocator preserves prior schedule/residency bytes.
- Tile Gate/Up only in N=512, preserve M=64/full K=2048 and FP16 boundaries; same-worker SwiGLU requests are 16×512 to respect the unchanged 8,192-element SFU vector admission limit. Real ACKed LTCM producer residency removes 32 MiB of two-layer FFN HBM writes and 32 MiB of consumer reads. Cross-task physical A reuse saves another 8 MiB of reads versus the old untiled baseline: direct FFN R/W savings total 72 MiB. Versus tiling without A retention, 480 hits save 120 MiB across 512 producer GEMMs. No new SRAM/FIFO/ports/bandwidth.
- A-cache key is address/M/K/strides, limited to eligible full-window FFN producers. Publish only after completed GEMM ACKs; use real direct-A SRAM reads. Other main-worker tasks invalidate it; logical writes on any worker invalidate intersecting tracked generations. Preserve existing Down first-window scratch and all resident/score/KV/DMA ownership.
- Simply enabling TE/SFU lanes leaves sampled native math overlap at zero: first-fit resident allocation reuses old addresses and triggers required reader fences. Rotating allocation uses existing free regions, preserving all reader/reuse fences, and permits actual math overlap. Passive 1,800,000–4,000,000-cycle samples: worker 0 TU/SiLU ROM 21,419 cycles, TU/Gate-multiply 6,423; worker 8 24,277 / 7,301. These are actual resource interval intersections, not end-to-end savings. Native prefix deliberately stops at 4,000,000 and matches the full selected trace prefix exactly; it is not full numerical acceptance.
- Selected per-layer FFN traffic: R=864,026,624 / W=9,437,184 bytes. Compute floor 393,216; current HBM floor 682,394; current full-duplex HBM-NoC cut floor 2,160,067 cycles. Selected second FFN 3,757,732 = 9.56× compute / 1.74× NoC cut. Do not sum floors, claim theoretical optimality, or reuse the old 2,642,304-cycle GM bound without remeasurement.
- Cross-M 2/4-worker sharing is implemented/tested in `hybrid/weightShare.h` with real SRAM/NoC/landing ACKs, fixed 4×8-KiB cache in existing 0x98000–0xa0000 gap, delayed-consumer eviction protection and cohort dependency/release fences. Full requests regress to 20,185,443 / 20,579,507 despite saving 768 / 1,152 MiB of two-layer weight HBM reads. Keep off; report `experiment/ffn_weight_share_20261111/REPORT.md`. Extra leader staging/fanout/synchronization must not be treated as free.
- Down still waits for its complete input; no full Gate/Up→SwiGLU→Down fine-grained pipeline or GEMM output/compute overlap is claimed. Tiled tasks retain repeated historical wave labels: use `analyze_candidates.py`'s per-lane ordered trace join, not a collapsing wave-key dict. Source snapshots/hashes, compact acceptance evidence, PDF/SVG/PNG plots and reproduction flags are archived in the final campaign.

# FFN output overlap screening (2026-11-12)

- Latest incremental selection: `experiment/ffn_fine_20261112/selected_config.json`, `REPORT.md`; frozen library `experiment/build_ffn_fine_20261112`. Keep prior rotating residency configuration and enable `GOLEM_FFN_OUTPUT_PIPELINE=1`, `GOLEM_REUSE_WINDOW_OUTPUT_OVERLAP=1`. This permits normal Prefill Projection output/next-tile compute overlap through the existing single-output-in-flight scheduler; Attention path unchanged. All output ACKs still gate task finish; no added hardware.
- Same-library control 19,120,077 full / 12,890,735 Prefill cycles; selected output 19,057,537 / 12,884,637. FFN spans 3,532,320 / 3,751,266. All three full runs pass 21,727 tensors bitwise, KV exact, architecture PASS. Disabled trace byte-identical prior selected. Output-compute in-flight counter sum 1,096,127 core-cycles is not end-to-end savings.
- Down M=32 preserves full K/FP16 but regresses full request to 20,927,717; second FFN 4,721,399. Reject: splitting M repeats weight reads and raises second-layer current NoC cut floor from 2,160,067 to 2,831,156 cycles. Selected second FFN still 9.54× compute floor / 1.74× current-traffic NoC floor. No theoretical optimality claim.
- Full SwiGLU→Down K-streaming remains unimplemented. Requires explicit shared-TU ownership, FP32 partial-C preservation, input ACK readiness and cross-stripe real transport/backpressure. Do not describe output overlap or M splitting as completion of full fine-grained FFN pipeline.

# SwiGLU–Down K-stream prototype (2026-11-12)

- Prototype `experiment/ffn_kstream_20261112/REPORT.md`, frozen library `experiment/build_ffn_kstream`. `--kstream` interleaves producer N=512 chunks and M=64 Down K=512 fragments, preserving K order. Descriptor field 33: bit 0 stores FP32 carry, bit 1 restores previous carry. Ordinary descriptors remain 0. Nonfinal Down output drains as FP32 via new optional finalBytes; final fragment alone rounds FP16.
- Partial C uses existing 0x50000–0x90000 (16×16KiB), real local write/read and TE drain/restore ACKs. Standard RAW/WAW/worker-order dependencies serialize carries and wait actual SwiGLU completion; no new SRAM/TU/ports/FIFO. Cross-worker inputs still travel via real HBM/NoC, not free peer forwarding. Same worker lends TU through separate fragment tasks.
- Both same-library full runs pass 21,727 tensors bitwise, KV exact, architecture PASS; disabled trace matches previous output-overlap selection. First Down starts 2,023,689 cycles with 740 subsequent producer tasks, proving early consumption. Production FP32 carry test, unchanged scheduler regression and schedule dependency checks pass.
- Performance REJECTED: control 19,057,537 full /12,884,637 Prefill; stream 22,640,422 /16,463,630. FFN spans 5,454,522 /5,514,833. Keep `experiment/ffn_fine_20261112/selected_config.json` selected. Do not call functional K streaming performance acceptance or theoretical proximity.
- Remaining: direct bounded producer-to-Down SRAM forwarding, cross-stripe transport credits/backpressure and preserving Gate/Up A across Down interruptions. Current prototype still uses SwiGLU HBM output; no claim of removing intermediate HBM roundtrips. Field 33 is internal software scheduling metadata, not a new hardware instruction.

# Hybrid shared LTCM bandwidth (2026-11-13)

- User selected 256 B/cycle per local GM read/write port in `experiment/real_config.py`, replacing 64. Keep 1R/1W, base service 2 cycles/request and 2 MiB; TE private C SRAM remains 64 B/cycle. This is a hardware assumption change, not a software-only optimization or proof of upstream GM timing equivalence.
- Same frozen `build_ffn_fine_20261112` and identical program/oracle comparison: Prefill 12,884,637 → 12,106,840 cycles (6.04%); full request 19,057,537 → 18,073,187; native TU utilization 7.549% → 8.034%. Both 21,727 tensors bitwise/KV exact/audit PASS.
- Evidence/report/figure: `experiment/ltcm_bandwidth_20261113/`; run `experiment/ffn_ltcmbw256_20261113`. Recorded source snapshot matches launch provenance. Current-traffic Prefill compute/HBM/NoC floors 972,712 /2,135,123 /6,695,478 cycles. Measured /max =1.808; partial resource floor, not complete causal critical-path or algorithm-minimum proof. HBM column-slot upper bound remains 1280 B/cycle (two pseudo-channels permit alternating slots), NoC cut 400 B/cycle per direction.

# Historical low-bandwidth control (2026-11-13; alignment claim corrected)

- Historical low-bandwidth configuration (NOT reference auto-loaded defaults): `HYBRID_NOC_BW=25GB/s`, `HYBRID_NOC_XBAR_BW=25GB/s`, `HYBRID_GM_LINK_BW=128GB/s`, `HYBRID_HBM_NIC_BW=100GB/s`. These were fallback values; reference auto-loaded configs/30_network.env sets link512/xbar1024/GM256/HBM NIC512 GB/s. Keep LTCM256 B/cycle. 72B flit, 128KB router buffers and hybrid topology remain; not full architecture equivalence.
- Merlin negotiates min(endpoint, router) rate: four HBM endpoints now have total 100 B/cycle per direction, despite NIC100 GB/s configuration. HBM backend optimistic upper bound stays1280 B/cycle. Recompute old NoC floors; do not use400 B/cycle for this configuration.
- Same frozen fine library/program/oracle: Prefill42,494,989 cycles, full65,998,914, native Prefill TU utilization2.289%; 21,727 tensors bitwise/KV exact/audit PASS. Prefill compute/HBM/NoC current-traffic floors972,712/2,135,162/26,782,400; measured/max1.587. This is a bandwidth assumption change, not a scheduling regression. Prior100 GB/s result remains historical control.
- Evidence/report/figure/config: `experiment/network_aligned_20261113/`. Host wall time744.396s total,721.843s SST simulation, entire Prefill+2Decode; excludes pre-run oracle generation and post-run analysis. Do not call this Prefill-only wall time or convert hardware cycles to host seconds.
- Historical reproduction requires explicit old bandwidth overrides now that defaults changed. Latest selected config/reproduce file captures current environment; old source snapshots and results are preserved.

# Actual reference network preset (2026-11-13; supersedes fallback-bandwidth claims)

- Reference launcher auto-sources configs/default.env →30_network.env BEFORE fallback assignments. Correct default bandwidth alignment is mesh512 GB/s, xbar1024 GB/s, GM NIC256 GB/s, HBM NIC512 GB/s. `experiment/real_config.py` now uses these defaults; LTCM remains256 B/cycle. Former25 GB/s experiment is only a historical low-bandwidth control, NOT reference alignment.
- Latest selected config/report: `experiment/network_reference512_20261113/selected_config.json`, `REPORT.md`. Archived reference preset and launched real_config hash are recorded. Bandwidth-only alignment: retain hybrid72 B flit,128KB router buffers,128KB GM buffers and hybrid4×6 topology. Reference flit128B/router32KB/GM32KB remain distinct. TE private C SRAM stays64 B/cycle.
- Same fine frozen library/program/oracle as historical100 GB/s LTCM256 control; all21,727 tensors bitwise/KV exact/audit PASS. Prefill5,889,203 cycles (−51.36%,2.056× speedup), full8,226,623; native Prefill TU occupancy16.517%; FFN spans1,269,167 /1,374,277, occupancy30.982%/28.613%.
- Prefill current-work/traffic compute/HBM/NoC floors972,712/2,135,123/1,307,711; HBM1280 B/cycle peak and4×512=2048 B/cycle per direction NoC cut. Measured/max2.758. Partial resource floors, not complete global critical-path or algorithm-minimum proof.
- Host wall time total867.062s, simulation845.369s, for fullPrefill+2Decode run_prepared only, excludes pre-run oracle/replay and post-run analysis. Other SST processes observed; no controlled host-throughput comparison or hardware-to-host-time conversion claim.

# Complete fixed-resource Prefill campaign (2026-11-13)

- Latest accepted S512 entrypoint: `experiment/prefill_optimized.py --out PATH`; selected config/report `experiment/prefill_complete_20261113/selected_config.json`, `REPORT.md`. Frozen library `experiment/build_prefill_complete_20261113`; pinned transport libraries in campaign/network_libs. This supersedes the bandwidth-only selection for this shape.
- Twenty formal candidates/controls all pass 21,727 bitwise tensors, exact KV and architecture audit. Rebuilt disabled control trace is byte-identical to the prior reference512 run. Same-build selected `final_share_scatter`: Prefill 5,137,315 versus 5,889,203 cycles (−12.77%); full Prefill+2Decode 7,516,277 versus 8,226,623 (−8.63%); native TU occupancy 18.934% versus 16.517%.
- Select independent Prefill Norm/RoPE distribution over existing 16 workers, existing N-parallel LM mapping, width-2 real weight sharing for tiled Gate/Up and Down, and B-once/two-A-wave scatter. Existing four 8KiB slots, ownership/ACK barriers and full K order retained; no extra hardware. Norm active rows4/gap1024 retained; math interleaving off; producer N512. Full SwiGLU→Down K-stream performance acceptance remains rejected, not completed by this campaign.
- Prefill read traffic 2,678,190,848→1,715,712,512 bytes (−35.94%). Selected compute/HBM/NoC partial floors 972,712/1,388,921/837,751 cycles; measured/max3.699. Reducing traffic lowers the traffic floor itself; do not call this theoretical optimality, complete saturation or a tight global lower bound.
- Prefill is selection objective. Alternative `final_all` has Prefill5,158,815/full7,499,432; `final_share` Prefill5,174,555/full7,508,498. Preserve this tradeoff; do not claim selected minimizes full request across all candidates. All other shapes unvalidated.
- Host wall time selected1031.339s total/1004.038s simulation, control1143.584s total/1116.429s simulation. Full request run_prepared boundary, excludes oracle generation and post-analysis; concurrent runs preclude controlled host speedup claims. Plots PDF/SVG/PNG visually reviewed for label overlap.
