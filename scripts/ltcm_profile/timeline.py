#!/usr/bin/env python3
"""Validate and summarize the Hybrid task and allocator timelines."""
import argparse
from collections import Counter, defaultdict
import csv
from hashlib import sha256
import json
from pathlib import Path
import re
import struct

from evaluate import CAPACITY, ROLE_NAMES, json_file, summarize_run
from sst_log import open_sst_log
from role_attribution import tensor_for


def quantiles(values):
    values = sorted(values)
    if not values:
        return {}
    return {f"p{p}": values[(p * len(values) - 1) // 100] for p in (50, 95, 100)}


def resident_output_lifetime(path, tasks, closes, output_byte_cycles, workers):
    record = struct.Struct("<9Q")
    with (path / "residency.bin").open("rb") as stream:
        count, = struct.unpack("<Q", stream.read(8))
        sizes = {}
        for _ in range(count):
            producer, _, _, address, rows, cols, _, _, element = record.unpack(stream.read(record.size))
            key = (producer, address)
            if key in sizes:
                raise ValueError(f"Duplicate resident output {key} in {path}")
            sizes[key] = rows * cols * element
    performance = json_file(path / "performance.json")
    start = performance["request_start_cycle"]
    end = performance["request_end_cycle"]
    live_byte_cycles = 0
    for (producer, address), close in closes.items():
        # Worker completion follows the output's final write ACK.
        completion = tasks[producer]["worker_end_cycle"]
        if not start <= completion <= close <= end:
            raise ValueError(f"Invalid resident output lifetime {(producer, address)} in {path}")
        live_byte_cycles += sizes[producer, address] * (close - completion)
    if live_byte_cycles > output_byte_cycles:
        raise ValueError(f"Resident output lifetime exceeds output allocation area in {path}")
    capacity_time = workers * CAPACITY * (end - start)
    return dict(
        closed_objects=len(closes),
        post_producer_completion_byte_cycles=live_byte_cycles,
        post_producer_completion_percent=100 * live_byte_cycles / capacity_time,
        output_claimed_percent=100 * output_byte_cycles / capacity_time,
    )


def summarize(path):
    summary = summarize_run(path)
    manifest = json_file(path / "manifest.json")
    config = manifest["config"]
    attention_policy = summary["attention_admission"]
    summary["directory_headroom"] = (None if attention_policy in ("dma-credit", "consumer")
                                     else 24 if attention_policy == "off"
                                     else config["ltcm_attention_directory_headroom"])
    summary["retry_cycles"] = (config["ltcm_attention_retry_cycles"]
                               if summary["attention_admission"] == "retry" else 0)
    summary["ltcm_admission"] = config.get("ltcm_admission", "existing")
    summary["ltcm_logits_prefetch"] = config.get("ltcm_logits_prefetch", 0)
    tensors = sorted(manifest["checks"], key=lambda tensor: tensor["address"])
    addresses = [tensor["address"] for tensor in tensors]
    tasks = {}
    labels = {}
    attention = defaultdict(list)
    with (path / "trace.csv.tasks.csv").open() as stream, (path / "trace.csv").open() as trace:
        for task, raw in zip(csv.DictReader(stream), csv.DictReader(trace), strict=True):
            row = {key: int(value) for key, value in task.items()}
            task_id = row["task"]
            ready, grant, dispatch, start, read, ack, end, retire = (
                row[field] for field in ("ready_cycle", "grant_cycle", "dispatch_cycle",
                                         "worker_start_cycle", "first_matrix_read_cycle",
                                         "first_matrix_ack_cycle", "worker_end_cycle", "retire_cycle")
            )
            if (task_id in tasks or not 0 <= ready <= dispatch <= start <= end <= retire
                    or grant > dispatch or (read and not dispatch <= read <= ack <= end)
                    or any(row[new] != int(raw[old]) for new, old in (
                        ("worker", "worker"), ("mode", "mode"), ("kind", "kind"),
                        ("dispatch_cycle", "start_cycle"), ("worker_start_cycle", "worker_start_cycle"),
                        ("worker_end_cycle", "worker_end_cycle"), ("retire_cycle", "end_cycle")))):
                raise ValueError(f"Invalid task timeline in {path}: {row}")
            tasks[task_id] = row
            tensor = tensor_for(row["output_address"], tensors, addresses)
            name = tensor["name"] if tensor else ""
            labels[task_id] = name
            match = re.fullmatch(r"prefill\.l(\d+)\.head\d+\.q\d+\.k\d+\.(score|p|pv|old|out)", name)
            if row["mode"] == 0 and match:
                attention[int(match[1])].append(row)

    if len(tasks) != manifest["tasks"] - int(config["decode"] > 0):
        raise ValueError(f"Wrong task count in {path}")
    for row in tasks.values():
        if row["ready_cycle"] and tasks[row["last_dependency"]]["retire_cycle"] != row["ready_cycle"]:
            raise ValueError(f"Invalid last dependency in {path}: {row}")

    summary["attention_layers"] = {}
    for layer, rows in sorted(attention.items()):
        first = min(rows, key=lambda row: row["dispatch_cycle"])
        latest = max(rows, key=lambda row: row["retire_cycle"])
        chain = []
        current = first
        while current["ready_cycle"]:
            predecessor = tasks[current["last_dependency"]]
            if labels[predecessor["task"]] != labels[current["task"]]:
                chain.append(dict(task=predecessor["task"], name=labels[predecessor["task"]],
                                  retire_cycle=predecessor["retire_cycle"]))
            current = predecessor
        summary["attention_layers"][layer] = dict(
            first={**first, "name": labels[first["task"]]}, last=latest,
            predecessor_chain=chain[:12],
            ready_to_dispatch_cycles=quantiles(row["dispatch_cycle"] - row["ready_cycle"] for row in rows),
        )

    groups = defaultdict(Counter)
    rejected = defaultdict(list)
    denied_tasks = defaultdict(set)
    reader_closes = 0
    output_closes = {}
    measure_resident_outputs = summary["policy"] in ("contiguous", "segmented") and not config["decode"]
    workspace_rejects = Counter()
    workspace_first_denial = {}
    effective_headroom = Counter()
    projection_groups = Counter()
    projection_members = Counter()
    directory_limits = Counter()
    attention_pairs = Counter()
    continuations = set()
    detail = path / "trace.csv.ltcm.csv.attention.csv"
    if detail.is_file():
        with detail.open() as stream:
            continuations.update(int(row["producer"]) for row in csv.DictReader(stream))
    with (path / "trace.csv.admission.csv").open() as stream:
        for row in csv.DictReader(stream):
            if None in row or any(value is None for value in row.values()):
                raise ValueError(f"Malformed admission record in {path}: {row}")
            if row["event"] == "reader_close":
                reader_closes += 1
                if measure_resident_outputs:
                    key = (int(row["object_task"]), int(row["object_address"]))
                    if key in output_closes:
                        raise ValueError(f"Duplicate final reader close {key} in {path}")
                    output_closes[key] = int(row["cycle"])
                continue
            task_id = int(row["task"])
            task = tasks[task_id]
            if task["mode"]:
                continue
            if row["path"] == "projection_group":
                outcome = row["result"]
                projection_groups[outcome] += 1
                projection_members[outcome] += len(row["requests"].split("|"))
            if row["path"] == "attention_pair":
                attention_pairs[row["result"]] += 1
            if row["path"] in ("workspace", "projection_workspace") and row["result"] != "granted":
                workspace_rejects[row["result"]] += 1
                workspace_first_denial.setdefault(task_id, int(row["cycle"]))
            if row["path"] == "outputs" and task_id in continuations:
                effective_headroom[int(row["directory_headroom"])] += 1
            name = labels[task_id]
            layer = re.match(r"prefill\.l(\d+)\.", name)
            role = name.rsplit(".", 1)[-1] if name else f"kind_{task['kind']}"
            group = (int(layer[1]) if layer else -1, row["path"], role)
            groups[group][row["result"]] += 1
            if row["result"] == "directory":
                rejected[group].append(row)
                denied_tasks[group].add(task_id)
                if row.get("directory_limit"):
                    directory_limits[row["directory_limit"]] += 1

    summary["admission"] = []
    for (layer, route, role), counts in sorted(groups.items()):
        key = (layer, route, role)
        denied = rejected[key]
        summary["admission"].append(dict(
            layer=layer, route=route, role=role, counts=dict(counts),
            directory_rejected_tasks=len(denied_tasks[key]),
            max_occupied_frames=max((int(row["occupied_frames"]) for row in denied), default=0),
            reclaimable_at_directory_reject=sum(int(row["reclaimable_entries"]) > 0 for row in denied),
            entries_at_directory_reject={
                use: quantiles(int(row[f"{use}_entries"]) for row in denied)
                for use in ROLE_NAMES
            } if denied else {},
        ))
    summary["profiled_reader_closes"] = reader_closes
    if measure_resident_outputs:
        summary["resident_output_lifetime"] = resident_output_lifetime(
            path, tasks, output_closes, summary["by_role_byte_cycles"]["output"], config["workers"])
    summary["directory_limits"] = dict(directory_limits)
    summary["attention_pair_admission"] = dict(attention_pairs)
    if config.get("ltcm_projection_groups"):
        summary["projection_group_admission"] = dict(groups=dict(projection_groups),
                                                     members=dict(projection_members))
    summary["attention_effective_headroom_histogram"] = dict(sorted(effective_headroom.items()))
    summary["prefill_workspace_denials"] = dict(workspace_rejects)
    summary["prefill_workspace_denied_tasks"] = len(workspace_first_denial)
    summary["prefill_workspace_first_denial_to_grant_cycles"] = quantiles(
        tasks[task]["grant_cycle"] - first for task, first in workspace_first_denial.items()
    )
    dma_profile = path / "trace.csv.ltcm.csv.dma.csv"
    if dma_profile.is_file():
        with dma_profile.open() as stream:
            rows = [{key: int(value) for key, value in row.items()} for row in csv.DictReader(stream)]
        if {(row["worker"], row["mode"]) for row in rows} != {
            (worker, mode) for worker in range(config["workers"]) for mode in (0, 1)
        } or len(rows) != 2 * config["workers"]:
            raise ValueError(f"Invalid DMA landing wait profile in {path}")
        summary["dma_landing_wait_by_worker"] = rows
        summary["prefill_dma_landing_wait_core_cycles"] = {
            reason: sum(row[reason] for row in rows if row["mode"] == 0)
            for reason in ("busy_cycles", "directory_cycles", "page_cycles", "segment_cycles")
        }
    queue_profile = path / "trace.csv.ltcm.csv.dma_queue.csv"
    if queue_profile.is_file():
        waits = Counter()
        with queue_profile.open() as stream:
            for row in csv.DictReader(stream):
                waits[int(row["wait_cycles"])] += int(row["spans"])
        count = sum(waits.values())
        if count:
            prefix = 0
            for cycles, spans in sorted(waits.items()):
                prefix += spans
                if 100 * prefix >= 95 * count:
                    summary["demand_landing_stall_p95_cycles"] = cycles
                    break
        summary["demand_landing_stalled_spans"] = count
    window_path = path / "trace.csv.ltcm.csv.windows.csv"
    landing_path = path / "trace.csv.ltcm.csv.dma_landing.csv"
    if landing_path.is_file():
        with landing_path.open() as stream:
            landings = [{key: int(value) for key, value in row.items()} for row in csv.DictReader(stream)]
        if len(landings) != config["workers"] or any(row["allocations"] != row["releases"] for row in landings):
            raise ValueError(f"DMA landing allocation did not drain in {path}")
        summary["dma_landing"] = {
            key: sum(row[key] for row in landings)
            for key in ("allocations", "reuses", "releases", "idle_page_cycles")
        }
    if window_path.is_file():
        with window_path.open() as stream:
            windows = [
                {key: int(value) if value else None for key, value in row.items()}
                for row in csv.DictReader(stream)
            ]
        admitted = [row for row in windows if row["grant_cycle"]]
        for row in admitted:
            task = tasks[row["reader"]]
            if not (
                task["worker"] == row["worker"]
                and row["grant_cycle"] <= row["last_publish_cycle"] <= task["dispatch_cycle"]
                <= task["worker_end_cycle"] <= row["close_cycle"] <= row["free_cycle"]
            ):
                raise ValueError(f"Invalid consumer window lifetime in {path}: {row}")
        summary["consumer_windows"] = dict(
            planned=len(windows), admitted=len(admitted), hbm=len(windows) - len(admitted),
            admitted_input_bytes=sum(row["bytes"] for row in admitted),
            grant_to_last_publish_cycles=quantiles(
                row["last_publish_cycle"] - row["grant_cycle"] for row in admitted),
            close_to_free_cycles=quantiles(row["free_cycle"] - row["close_cycle"] for row in admitted),
        )
    if config.get("ltcm_segments"):
        with open_sst_log(path, binary=True) as stream:
            for line in stream:
                if not line.startswith(b"[LTCM_DYNAMIC]"):
                    continue
                fields = dict(token.split(b"=", 1) for token in line.split()[1:])
                prefetch = {
                    key: int(fields[f"kv_prefetch_{key}_bytes".encode()])
                    for key in ("timely", "late", "unused")
                }
                total = sum(prefetch.values())
                summary["kv_prefetch_bytes"] = prefetch
                summary["kv_prefetch_timely_percent"] = 100 * prefetch["timely"] / total if total else None
                break
    if summary["ltcm_logits_prefetch"]:
        prefetch = Counter()
        with open_sst_log(path, binary=True) as stream:
            for line in stream:
                if line.startswith(b"[HYBRID_LOGITS_LOOKAHEAD]"):
                    fields = dict(token.split(b"=", 1) for token in line.split()[3:])
                    prefetch.update({key.decode(): int(value) for key, value in fields.items()})
        if prefetch["issued"] != prefetch["timely"] + prefetch["late"]:
            raise ValueError(f"Unmatched LM head prefetch completion in {path}")
        summary["logits_prefetch"] = dict(prefetch)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    references = {}
    dynamic_metadata = {}
    summaries = []
    for path in args.runs:
        path = path.resolve()
        result = summarize(path)
        shape = (result["prompt"], result["decode_steps"])
        reference = (result["libraries"], result["program_sha256"], result["te_partial_c_sram"],
                     json_file(path / "resolved_network.json"))
        if reference != references.setdefault(shape, reference):
            raise ValueError(f"Build, program, partial-C or network mismatch in {path}")
        if result["policy"] == "segmented":
            metadata = tuple(sha256((path / name).read_bytes()).hexdigest() for name in (
                "schedule.bin", "residency.bin", "ltcm_objects.bin", "ltcm_ffn_groups.bin",
                "ltcm_attention_continuations.bin",
            ))
            if metadata != dynamic_metadata.setdefault(shape, metadata):
                raise ValueError(f"Dynamic dependency or object metadata mismatch in {path}")
        summaries.append(result)
    args.out.write_text(json.dumps(summaries, indent=2) + "\n")


if __name__ == "__main__":
    main()
