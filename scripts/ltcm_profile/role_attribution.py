#!/usr/bin/env python3
"""Attribute measured Hybrid task traffic and LTCM publication by logical role."""
import argparse
from bisect import bisect_right
from collections import defaultdict
import csv
import json
from pathlib import Path
import re
import struct

TASK_BYTES = 40 * 8


def tensor_for(address, checks, addresses):
    index = bisect_right(addresses, address) - 1
    if index < 0:
        return None
    tensor = checks[index]
    end = (tensor["address"] + (tensor["rows"] - 1) * tensor["rs"]
           + (tensor["cols"] - 1) * tensor["cs"] + tensor["elem"])
    if address >= end:
        return None
    return tensor


def logical_role(name, kind):
    name = name or ""
    tail = name.rsplit(".", 1)[-1]
    if tail == "score":
        return "attention_qk_score"
    if kind == 4 or tail in ("p", "scale"):
        return "attention_softmax"
    if tail == "pv":
        return "attention_pv"
    if tail == "old":
        return "attention_old_state"
    if tail == "out":
        return "attention_output_state"
    if ".attention" in name or name.endswith(".attention"):
        return "attention_join"
    if tail in ("K", "V") or ".h" in name and tail in ("K", "V"):
        return "kv_cache"
    if any(token in name for token in (".gate", ".up", ".swiglu", ".down")):
        if tail in ("gate", "up"):
            return "ffn_gate_up"
        if tail == "swiglu":
            return "ffn_swiglu"
        return "ffn_down"
    if any(token in name for token in (".q", ".k", ".v", ".o")):
        return "projection"
    if any(token in name for token in ("norm", "rope", "residual", "gamma")):
        return "norm_rope_residual"
    if name.startswith(("embedding", "prefill.embedding", "decode")):
        return "embedding_or_decode"
    return "other"


def task_image(path):
    with (path / "program.bin").open("rb") as stream:
        magic, workers, count, initial_bytes = struct.unpack("<4Q", stream.read(32))
        if magic != 0x4859425249443031:
            raise ValueError(f"Invalid program image in {path}")
        stream.seek(initial_bytes, 1)
        tasks = [struct.unpack("<40Q", stream.read(TASK_BYTES)) for _ in range(count)]
        if len(tasks) != count:
            raise ValueError(f"Truncated task image in {path}")
    return workers, tasks


def read_publications(path):
    publications = set()
    evidence = path / "resident_observed.bin"
    if not evidence.exists():
        return publications
    with evidence.open("rb") as stream:
        while header := stream.read(48):
            address, rows, columns, _, _, element_bytes = struct.unpack("<6Q", header)
            publications.add(address)
            stream.seek(rows * columns * element_bytes, 1)
    return publications


def analyze(path):
    path = path.resolve()
    manifest = json.loads((path / "manifest.json").read_text())
    checks = sorted(manifest["checks"], key=lambda item: item["address"])
    addresses = [item["address"] for item in checks]
    workers, tasks = task_image(path)
    task_indices = defaultdict(list)
    for index, task in enumerate(tasks):
        task_indices[tuple(task[field] for field in (0, 1, 2, 3, 23, 30))].append(index)
    totals = defaultdict(lambda: defaultdict(int))
    task_key = ("wave", "worker", "mode", "kind", "job", "step")
    with (path / "trace.csv").open() as stream:
        for row in csv.DictReader(stream):
            key = tuple(int(row[field]) for field in task_key)
            candidates = task_indices.get(key)
            if candidates is None:
                continue
            task = tasks[candidates[0]]
            output = tensor_for(task[6], checks, addresses)
            input_tensor = tensor_for(task[4], checks, addresses)
            kind = task[3]
            if output:
                role = logical_role(output["name"], kind)
            elif kind == 8:
                role = "kv_cache"
            elif input_tensor:
                role = logical_role(input_tensor["name"], kind)
            else:
                role = logical_role("", kind)
            if task[2] != 0:
                role = "decode"
            name = (output or input_tensor or {}).get("name", "")
            layer_match = re.search(r"(?:^|\.)l(\d+)(?:\.|$)", name)
            layer = int(layer_match.group(1)) if layer_match else -1
            for other_index in candidates[1:]:
                other = tasks[other_index]
                other_output = tensor_for(other[6], checks, addresses)
                other_input = tensor_for(other[4], checks, addresses)
                other_name = (other_output or other_input or {}).get("name", "")
                other_match = re.search(r"(?:^|\.)l(\d+)(?:\.|$)", other_name)
                other_layer = int(other_match.group(1)) if other_match else -1
                other_role = "decode" if other[2] != 0 else logical_role(other_name, other[3])
                if other_role != role or other_layer != layer:
                    raise ValueError(f"Ambiguous task trace key in {path}: {key}")
            target = totals[(int(row["mode"]), layer, int(row["worker"]), role)]
            target["tasks"] += 1
            target["hbm_read_bytes"] += int(row["hbm_read_bytes"])
            target["hbm_write_bytes"] += int(row["hbm_write_bytes"])
            target["service_cycles_sum"] += int(row["end_cycle"]) - int(row["start_cycle"])

    publications = read_publications(path)
    candidate_totals = defaultdict(lambda: defaultdict(int))
    residency = path / "residency.bin"
    if residency.exists():
        with residency.open("rb") as stream:
            (count,) = struct.unpack("<Q", stream.read(8))
            for _ in range(count):
                record = struct.unpack("<9Q", stream.read(72))
                producer, _, _, address, rows, columns, _, _, element_bytes = record
                task = tasks[producer]
                tensor = tensor_for(address, checks, addresses)
                role = logical_role(tensor["name"] if tensor else "", task[3])
                name = tensor["name"] if tensor else ""
                layer_match = re.search(r"(?:^|\.)l(\d+)(?:\.|$)", name)
                layer = int(layer_match.group(1)) if layer_match else -1
                target = candidate_totals[(task[2], layer, task[1], role)]
                size = rows * columns * element_bytes
                target["eligible_objects"] += 1
                target["eligible_bytes"] += size
                if address in publications:
                    target["published_objects"] += 1
                    target["published_bytes"] += size
                else:
                    target["fallback_objects"] += 1
                    target["fallback_bytes"] += size

    allocator = []
    allocator_path = path / "trace.csv.ltcm.csv"
    if allocator_path.exists():
        with allocator_path.open() as stream:
            for row in csv.DictReader(stream):
                allocator.append({
                    "worker": int(row["worker"]),
                    "peak_frames": int(row["peak_frames"]),
                    "peak_directory_entries": int(row.get("peak_directory_entries", 0)),
                    "directory_misses": int(row["directory_misses"]),
                    "capacity_misses": int(row["capacity_misses"]),
                    "role_byte_cycles": {
                        role: int(row[f"{role}_byte_cycles"])
                        for role in ("activation", "weight", "accumulator", "score",
                                     "kv", "dma", "output", "cohort")
                    },
                })
    return {
        "run": str(path),
        "prompt": manifest["config"]["prompt"],
        "policy": manifest["config"].get("ltcm_policy", "fixed"),
        "attention_admission": manifest["config"].get("ltcm_attention_admission", "off"),
        "workers": workers,
        "task_traffic_by_layer_worker_role": [
            {"mode": mode, "layer": layer, "worker": worker, "role": role, **values}
            for (mode, layer, worker, role), values in sorted(totals.items())
        ],
        "planned_residency_by_layer_worker_role": [
            {"mode": mode, "layer": layer, "worker": worker, "role": role, **values}
            for (mode, layer, worker, role), values in sorted(candidate_totals.items())
        ],
        "allocator_by_worker": allocator,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    result = [analyze(path) for path in args.runs]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
