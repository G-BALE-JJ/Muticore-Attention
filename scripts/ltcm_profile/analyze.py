#!/usr/bin/env python3
"""Summarize existing passive RESOURCE_INTERVAL and SFU row logs.

This is an analysis-only tool. It does not change the simulator or infer
allocation/liveness that the current runtime does not emit yet.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "experiment"))
from sst_log import open_log

KV = re.compile(r"(\w+)=([^\s]+)")
RESOURCE = re.compile(r"\[RESOURCE_INTERVAL\]\s+(.*)")
SFU = re.compile(r"\[SFU_ROW_PIPELINE\]\s+(.*)")
MEMORY = re.compile(r"^(.*)$")


def fields(payload: str) -> dict[str, str]:
    return {k: v for k, v in KV.findall(payload)}


def union_ticks(intervals: list[tuple[int, int]]) -> int:
    total = 0
    start_of_union = end = None
    for start, stop in sorted(intervals):
        if stop <= start:
            continue
        if end is None:
            start_of_union, end = start, stop
            continue
        if start > end:
            total += end - start_of_union
            start_of_union = start
        end = max(end, stop)
    if end is not None:
        total += end - start_of_union
    return total


def summarize(path: Path, ticks_per_cycle: int, memory_path: Path | None = None) -> dict:
    groups = defaultdict(list)
    sfu_rows = []
    with open_log(path, errors="replace") as stream:
        for line in stream:
            match = RESOURCE.search(line)
            if match:
                f = fields(match.group(1))
                try:
                    row = {k: int(f[k]) for k in (
                        "core", "submit_tick", "start_tick", "done_tick",
                        "visible_tick", "bytes", "queue_depth")}
                    row.update(domain=f.get("domain", ""), resource=f.get("resource", ""),
                               client=int(f.get("client", "-1")), ok=int(f.get("ok", "1")))
                    groups[(row["domain"], row["resource"], row["core"])].append(row)
                except (KeyError, ValueError):
                    continue
                continue
            match = SFU.search(line)
            if match:
                f = fields(match.group(1))
                try:
                    sfu_rows.append({k: int(v) for k, v in f.items()
                                     if k in {"core", "row_buffer_bytes", "row_high_water",
                                              "staging_bytes", "staging_high_water",
                                              "request_high_water", "resource_backpressure",
                                              "admission_backpressure", "read_bytes", "write_bytes"}})
                except ValueError:
                    continue

    resources = []
    for (domain, resource, core), rows in sorted(groups.items()):
        intervals = [(r["start_tick"], r["done_tick"]) for r in rows]
        wait = [max(0, r["start_tick"] - r["submit_tick"]) for r in rows]
        service = [max(0, r["done_tick"] - r["start_tick"]) for r in rows]
        resources.append({
            "domain": domain, "resource": resource, "core": core,
            "requests": len(rows), "ok_requests": sum(r["ok"] != 0 for r in rows),
            "bytes": sum(r["bytes"] for r in rows),
            "busy_cycles_union": union_ticks(intervals) / ticks_per_cycle,
            "wait_cycles_total": sum(wait) / ticks_per_cycle,
            "wait_cycles_mean": (sum(wait) / len(wait) / ticks_per_cycle),
            "wait_cycles_max": max(wait, default=0) / ticks_per_cycle,
            "service_cycles_total": sum(service) / ticks_per_cycle,
            "service_cycles_mean": (sum(service) / len(service) / ticks_per_cycle),
            "queue_depth_max_observed": max((r["queue_depth"] for r in rows), default=0),
        })

    memory_events = []
    if memory_path and memory_path.exists():
        with memory_path.open(errors="replace") as stream:
            header = stream.readline().strip().split(",")
            for line in stream:
                values = line.rstrip("\n").split(",")
                if len(values) != len(header):
                    continue
                row = dict(zip(header, values))
                try:
                    for key in ("cycle", "worker", "task", "logical_address", "physical_address",
                                "bytes", "resident_bytes", "resident_count", "reclaimable_bytes", "free_bytes"):
                        row[key] = int(row[key])
                except (KeyError, ValueError):
                    continue
                memory_events.append(row)
    memory_summary = []
    by_worker = defaultdict(list)
    for row in memory_events:
        by_worker[row["worker"]].append(row)
    for worker, rows in sorted(by_worker.items()):
        memory_summary.append({
            "worker": worker,
            "events": len(rows),
            "event_counts": {name: sum(r["event"] == name for r in rows)
                             for name in sorted({r["event"] for r in rows})},
            "resident_bytes_high_water": max(r["resident_bytes"] for r in rows),
            "resident_count_high_water": max(r["resident_count"] for r in rows),
            "reclaimable_bytes_high_water": max(r["reclaimable_bytes"] for r in rows),
        })
    return {"source": str(path), "ticks_per_cycle": ticks_per_cycle,
            "resource_intervals": resources, "sfu_row_pipeline": sfu_rows,
            "memory_profile": {"source": str(memory_path) if memory_path else None,
                               "events": len(memory_events), "workers": memory_summary},
            "scope": "Passive interval/counter summary; current runtime reports resident occupancy and I/O events, but not block-level liveness yet."}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("logs", nargs="+", type=Path)
    parser.add_argument("--memory", nargs="*", type=Path,
                        help="Optional memory CSV per log, in the same order")
    parser.add_argument("--ticks-per-cycle", type=int, default=1000)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    memory = args.memory or []
    if memory and len(memory) != len(args.logs):
        parser.error("--memory must provide one CSV path per log")
    result = {"runs": [summarize(path, args.ticks_per_cycle,
                                  memory[i] if memory else None)
                        for i, path in enumerate(args.logs)]}
    encoded = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.out:
        args.out.write_text(encoded)
    else:
        print(encoded, end="")


if __name__ == "__main__":
    main()
