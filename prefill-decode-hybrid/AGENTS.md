# Project reporting conventions

- Report all new accelerator latency measurements, targets, comparisons, tables, and progress updates in **cycles**. Do not convert them to ms or us.
- Simulator tick timestamps may be retained as raw evidence, but identify the tick-to-cycle conversion explicitly in analysis outputs.
- Host preparation, simulation wall time, and validation wall time are separate from accelerator latency; label these explicitly if reported.
- Preserve the original units in archived historical evidence. New reports must use cycles and state their measurement boundaries.
- Keep fixed hardware resources and numerical contracts when evaluating software scheduling/dataflow changes. Adopt candidates using same-build paired end-to-end evidence, not isolated stage improvements.

# SFU precision default

- All SFU computation entry points default to full FP16 arithmetic, including reductions, RMSNorm, and online softmax state. Keep architecture configuration, SFU component defaults, arithmetic helpers, and vector pipeline defaults consistent.
- Retain FP32 only as an explicit comparison mode (`GOLEM_SFU_INTERNAL_PRECISION=fp32`); never silently fall back to FP32.

# Current hybrid architecture (2026-11-09)

- Canonical entrypoint: `experiment/run.py`; shared hardware settings: `experiment/architecture.py`.
- Use TileEngineAPI/TileEngineLocal, slot `tile_engine`, parameter `tileEngineEnable`. Do not restore WorkerCommandProcessor.
- Each worker: 64 TU, 32 FP16 ALU lanes, 4 SFU special banks. TE owns the sole FP32-to-FP16 converter; SFU only requests conversion through its non-owning interface.
- Default converter: 32 lanes, latency 2 cycles, II 1 cycle, two in-flight beats, RNE with gradual underflow. These timings are architectural assumptions, not synthesis results.
- SFU v5 uses packed single-port PWL ROM for EXP/SiLU/SQRT/RCP, with RSQRT composed from SQRT then RCP.
- Preserve the hybrid tile-64 online attention FP16 boundaries and native TU projection/attention semantics. Do not substitute the upstream 8+8 attention graph silently.
- Migration snapshot: `experiment/architecture_20261109/REPORT.md`. Current Decode acceptance: `experiment/verify_decode.py`, report `experiment/decode_20261109/README.md`. Historical acceptance files do not validate current binaries.

# Decode naming and software mapping

- Decode-only GEMV entrypoint: `experiment/decode_gemv.py`; this initializes one input vector and weights, executes no Prefill and validates against an independent oracle.
- Current worker slots: `tile_engine`, `tile_unit`, `ltcm` (real), `ltcm_interface` (interface). Keep manager control endpoints distinct.
- LTCM is the naming umbrella for existing GM and private local SRAM regions. `experiment/architecture.py:LTCM_LAYOUT` records existing storage; `golem.LTCM` implements the GM region through the original DMA/NoC implementation. Naming does not unify address spaces or add capacity/ports.
- `experiment/decode_mapping.py:partition_n` maps N tiles to fixed workers, then to up to 64 TU IDs per worker. Preserve per-output K accumulation order; do not silently introduce split-K or different rounding.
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
- Evidence: `experiment/decode_pipeline_20261110/formal_stream_only/`; selected configuration: `experiment/decode_pipeline_20261110/selected_config.json`; report: `../docs/group_meeting_20261109/decode_pipeline_20261110/REPORT.md`. Do not generalize this adoption to all shapes or claim Prefill LM Head was improved.
