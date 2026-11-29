#!/usr/bin/env python3
"""Compare validated Hybrid LTCM runs and audit optional frame ownership traces."""
import argparse
from bisect import bisect_right
from collections import defaultdict
import csv
import json
import re
import sys
import struct
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / "experiment"))
from metrics import summarize_tu_utilization
from sst_log import open_sst_log

PAGE = 4096
FRAMES = 512
CAPACITY = PAGE * FRAMES
ROLE_NAMES = ("activation", "weight", "accumulator", "score", "kv", "dma", "output", "cohort")


def json_file(path):
    return json.loads(path.read_text())


def audit_ownership(path, windows):
    owner = [None] * FRAMES
    live = 0
    last_cycle = 0
    claimed = dict.fromkeys(windows, 0)
    shortest_run = dict.fromkeys(windows, FRAMES)
    role_transitions = 0
    grants = {}
    prior_role = [None] * FRAMES
    with path.open() as log:
        for event in csv.DictReader(log):
            cycle, handle, role, first, count = (
                int(event[key]) for key in ("cycle", "handle", "use", "physical_first_frame", "frames")
            )
            if cycle < last_cycle or not 0 <= first < first + count <= FRAMES:
                raise ValueError(f"Invalid frame interval in {path}")
            if cycle != last_cycle:
                for phase, (start, end) in windows.items():
                    elapsed = min(end, cycle) - max(start, last_cycle)
                    if elapsed > 0:
                        claimed[phase] += elapsed * live
                        shortest_run[phase] = min(shortest_run[phase], max_free_run(owner))
            if event["event"] in ("reserve", "extend"):
                if int(event["grant_cycle"]) < cycle:
                    raise ValueError(f"Early frame grant in {path}")
                if event["event"] == "extend" and handle not in owner:
                    raise ValueError(f"Extension of a stale generation in {path}")
                for frame in range(first, first + count):
                    if owner[frame] is not None:
                        raise ValueError(f"Double allocation of frame {frame} in {path}")
                    owner[frame] = handle
                    role_transitions += prior_role[frame] not in (None, role)
                    prior_role[frame] = role
                if event["event"] == "reserve":
                    grants[handle] = int(event["grant_cycle"]) - cycle
                live += count
            elif event["event"] == "free":
                for frame in range(first, first + count):
                    if owner[frame] != handle:
                        raise ValueError(f"Free by stale generation in {path}")
                    owner[frame] = None
                live -= count
            else:
                raise ValueError(f"Unknown ownership event in {path}")
            last_cycle = cycle
    if live or any(entry is not None for entry in owner):
        raise ValueError(f"Leaked LTCM frames in {path}")
    delays = sorted(grants.values())
    return dict(
        source=path.name,
        allocated_generations=len(grants),
        cross_role_reuses=role_transitions,
        grant_cycles_p95=delays[(95 * len(delays) + 99) // 100 - 1] if delays else 0,
        min_largest_free_run_frames=shortest_run,
        mean_claimed_percent_by_phase={
            phase: 100 * claimed[phase] / ((end - start) * FRAMES)
            for phase, (start, end) in windows.items() if end > start
        },
    )


def max_free_run(owner):
    longest = current = 0
    for entry in owner:
        current = current + 1 if entry is None else 0
        longest = max(longest, current)
    return longest


def resident_publications(path, checks):
    """Count acknowledged producer output bytes by the oracle tensor they cover."""
    evidence = path / "resident_observed.bin"
    if not evidence.exists():
        return {}, {}
    tensors = sorted((check["address"], check["name"]) for check in checks)
    addresses = [address for address, _ in tensors]
    by_role = defaultdict(int)
    prefill_by_role = defaultdict(int)
    with evidence.open("rb") as stream:
        while header := stream.read(48):
            address, rows, columns, _, _, element_bytes = struct.unpack("<6Q", header)
            index = bisect_right(addresses, address) - 1
            if index < 0:
                raise ValueError(f"Unknown publication address {address} in {path}")
            name = tensors[index][1]
            role = name.rsplit(".", 1)[-1]
            count = rows * columns * element_bytes
            if role in ("gate", "up", "swiglu", "score", "p", "scale"):
                by_role[role] += count
                if name.startswith("prefill."):
                    prefill_by_role[role] += count
            stream.seek(count, 1)
        if stream.tell() != evidence.stat().st_size:
            raise ValueError(f"Truncated resident publication stream in {path}")
    return dict(by_role), dict(prefill_by_role)


def summarize_run(path):
    metadata = json_file(path / "manifest.json")
    manifest = metadata["config"]
    perf = json_file(path / "performance.json")
    valid = json_file(path / "validation.json")
    provenance = json_file(path / "provenance.json")["sha256"]
    if not valid["passed"] or not valid["cache_exact"] or valid["architecture_audit"] != "PASS":
        raise ValueError(f"Unvalidated comparison input {path}")
    tu_path = path / "tu_utilization.json"
    tu = json_file(tu_path) if tu_path.exists() else summarize_tu_utilization(path)
    prefill_workers = {}
    with (path / "trace.csv").open() as stream:
        for task in csv.DictReader(stream):
            if task["mode"] == "0":
                worker, end = int(task["worker"]), int(task["end_cycle"])
                prefill_workers[worker] = max(prefill_workers.get(worker, 0), end)
    last_completions = sorted(prefill_workers.values())
    publications, prefill_publications = resident_publications(path, metadata["checks"])
    metrics = dict(
        run=str(path), prompt=manifest["prompt"], decode_steps=perf["decode_steps"],
        policy=manifest.get("ltcm_policy", "fixed"),
        ffn_admission=manifest.get("ltcm_ffn_admission", "off"),
        attention_admission=manifest.get("ltcm_attention_admission", "off"),
        te_partial_c_sram=manifest.get("ltcm", {}).get("te_partial_c_sram"),
        worker_release=manifest.get("ltcm_worker_release", False),
        deadline_prefetch=manifest.get("ltcm_deadline_prefetch", False),
        balance=manifest.get("ltcm_balance_vectors", False),
        ttft_cycles=perf["ttft_cycles"], total_cycles=perf["total_latency_cycles"],
        prefill_hbm_read_bytes=perf["prefill"]["hbm_read_bytes"],
        prefill_hbm_write_bytes=perf["prefill"]["hbm_write_bytes"],
        prefill_tu_utilization=tu["phases"]["prefill"]["compute_utilization_percent"],
        prefill_tu_busy_cycles=tu["phases"]["prefill"]["tu_busy_cycles"],
        bitwise_tensors=valid["bitwise_tensors"],
        resident_publication_bytes=publications,
        prefill_resident_publication_bytes=prefill_publications,
        prefill_active_workers=len(last_completions),
        prefill_last_worker_minus_median_cycles=(
            last_completions[-1] - last_completions[len(last_completions) // 2]
        ),
        libraries={Path(name).name: value for name, value in provenance.items() if name.endswith(".so")},
        program_sha256=provenance.get(str(path / "program.bin"), next(
            (value for name, value in provenance.items() if name.endswith("/program.bin")), None)),
    )
    allocator = path / "trace.csv.ltcm.csv"
    if allocator.exists():
        with allocator.open() as stream:
            rows = [{key: int(value) for key, value in row.items()} for row in csv.DictReader(stream)]
        if len(rows) != manifest["workers"] or any(row["claimed_frames_end"] for row in rows):
            raise ValueError(f"Incomplete allocator drain in {path}")
        for row in rows:
            assert row["peak_frames"] <= FRAMES
            assert row["allocations"] == row["closes"]
            assert row["requested_byte_cycles"] <= row["claimed_byte_cycles"]
            assert row["claimed_byte_cycles"] == sum(row[f"{role}_byte_cycles"] for role in ROLE_NAMES)
        denominator = sum(row["cycles"] * CAPACITY for row in rows)
        metrics.update(
            peak_frames=max(row["peak_frames"] for row in rows),
            mean_claimed_percent=100 * sum(row["claimed_byte_cycles"] for row in rows) / denominator,
            mean_requested_percent=100 * sum(row["requested_byte_cycles"] for row in rows) / denominator,
            by_role_byte_cycles={role: sum(row[f"{role}_byte_cycles"] for row in rows) for role in ROLE_NAMES},
        )
        for field in ("allocations", "contiguous_misses", "capacity_misses", "directory_misses",
                      "segment_misses", "allocator_busy_cycles", "translations",
                      "allocation_backpressure", "cache_hits", "multirun_objects"):
            metrics[field] = sum(row[field] for row in rows)
        if "peak_directory_entries" in rows[0]:
            metrics["peak_directory_entries"] = max(row["peak_directory_entries"] for row in rows)
        attention = path / "trace.csv.ltcm.csv.attention.csv"
        if attention.exists():
            with attention.open() as stream:
                handoffs = [{key: int(value) for key, value in row.items()} for row in csv.DictReader(stream)]
            if len(handoffs) != metadata["dataflow"]["ltcm_attention_continuations"]:
                raise ValueError(f"Incomplete Attention handoff profile in {path}")
            if any(row["local"] != (row["consumer_hbm_bytes"] == 0) for row in handoffs):
                raise ValueError(f"Inconsistent Attention handoff traffic in {path}")
            metrics["attention_continuations"] = {"outputs": len(handoffs)}
            for field in ("local", "directory_rejects", "page_rejects", "segment_rejects",
                          "busy_deferrals", "retries", "consumer_hbm_bytes"):
                metrics["attention_continuations"][field] = sum(row[field] for row in handoffs)
            for field in ("consumer_read_cycles", "denial_to_admission_cycles"):
                samples = sorted(row[field] for row in handoffs)
                metrics["attention_continuations"][field] = dict(
                    sum=sum(samples),
                    p50=samples[(len(samples) - 1) // 2] if samples else 0,
                    p95=samples[(95 * len(samples) - 1) // 100] if samples else 0,
                )
        with open_sst_log(path) as log:
            for line in log:
                if line.startswith(("[LTCM_DYNAMIC]", "[LTCM_FFN]")):
                    metrics.update({key: int(value) for key, value in re.findall(r"(\w+)=(\d+)", line)})
                if line.startswith("[LTCM_FFN]") or (
                    line.startswith("[LTCM_DYNAMIC]") and metrics["ffn_admission"] == "off"
                ):
                    break
        windows = {phase: (perf[phase]["start_cycle"], perf[phase]["end_cycle"])
                   for phase in ("prefill", "decode")}
        owned = sorted(path.glob("trace.csv.ltcm.w*.csv"))
        if owned:
            metrics["ownership"] = [audit_ownership(trace, windows) for trace in owned]
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    results = [summarize_run(path.resolve()) for path in args.runs]
    baselines = {(run["prompt"], run["decode_steps"]): run for run in results if run["policy"] == "fixed"}
    compared = []
    for run in results:
        fixed = baselines.get((run["prompt"], run["decode_steps"]))
        if fixed and run is not fixed:
            if any(run[key] != fixed[key] for key in ("libraries", "program_sha256", "te_partial_c_sram")):
                raise ValueError(f"Build, program or partial-C configuration mismatch in {run['run']}")
            run["ttft_delta_percent"] = (run["ttft_cycles"] / fixed["ttft_cycles"] - 1) * 100
            run["total_delta_percent"] = (run["total_cycles"] / fixed["total_cycles"] - 1) * 100
        compared.append(run)
    args.out.write_text(json.dumps(compared, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
