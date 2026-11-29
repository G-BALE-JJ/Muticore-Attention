"""Validate and compare delayed and producer-driven Prefill exchanges."""
from collections import Counter, defaultdict
from bisect import bisect_right
import csv
from filecmp import cmp
import json
from pathlib import Path
import re
from runpy import run_path
import sys

CAMPAIGN = Path(__file__).resolve().parent
sys.path.insert(0, str(CAMPAIGN.parents[2] / "scripts" / "ltcm_profile"))
from role_attribution import tensor_for
from timeline import quantiles, summarize
read_replicas = run_path(str(CAMPAIGN.with_name("ltcm_prefill_commitments_20261128") / "compare.py"))["read_replicas"]


def rows(path):
    with path.open() as stream:
        yield from csv.DictReader(stream)


def analyze(path):
    summary = summarize(path)
    manifest = json.loads((path / "manifest.json").read_text())
    checks = sorted(manifest["checks"], key=lambda check: check["address"])
    addresses = [check["address"] for check in checks]
    role_by_task = {}
    timings = {}
    traffic = defaultdict(Counter)
    for task, trace in zip(rows(path / "trace.csv.tasks.csv"), rows(path / "trace.csv"), strict=True):
        assert task["worker"] == trace["worker"] and task["retire_cycle"] == trace["end_cycle"]
        tensor = tensor_for(int(task["output_address"]), checks, addresses)
        role = re.sub(r"^prefill\.l\d+\.", "", tensor["name"]) if tensor else "other"
        if re.fullmatch(r"head\d+\.q\d+\..+", role):
            role = "attention_" + role.rsplit(".", 1)[1]
        task_id = int(task["task"])
        role_by_task[task_id] = role
        timings[task_id] = task
        for name in ("hbm_read_bytes", "hbm_write_bytes"):
            traffic[role][name] += int(trace[name])

    peer = list(rows(path / "trace.csv.ltcm.csv.peer.csv"))
    exchanges = list(rows(path / "trace.csv.ltcm.csv.exchanges.csv"))
    assert len(exchanges) == manifest["dataflow"]["ltcm_prefill_exchanges"]
    exchange_counts = Counter(row["state"] for row in exchanges)
    exchange_counts["direct_payload_bytes"] = sum(int(row["payload_bytes"]) for row in exchanges)
    direct = {int(row["producer"]): (int(row["grant_cycle"]), int(row["publish_cycle"]))
              for row in exchanges if row["state"] == "ltcm"}
    direct_by_role = defaultdict(Counter)
    direct_replicas = list(read_replicas(path, timings, role_by_task, direct))
    for role, _, _, grant, publish, dispatch, retire in direct_replicas:
        direct_by_role[role].update(dict(
            replicas=1, grant_to_close_entry_cycles=retire - grant,
            publish_to_first_available_entry_cycles=dispatch - publish,
        ))

    chain = Counter()
    task = max(timings.values(), key=lambda item: int(item["retire_cycle"]))
    while True:
        task_id = int(task["task"])
        role = role_by_task[task_id]
        ready, dispatch, retire = (int(task[key]) for key in ("ready_cycle", "dispatch_cycle", "retire_cycle"))
        chain[role + "_ready_to_dispatch"] += dispatch - ready
        chain[role + "_dispatch_to_retire"] += retire - dispatch
        if not ready:
            break
        task = timings[int(task["last_dependency"])]
    expected_replicas = sum(int(row["destinations"]) for row in exchanges if row["state"] == "deferred")
    delayed_path = path / "trace.csv.ltcm.csv.deferred.csv"
    deferred = defaultdict(Counter)
    grants_to_publish = defaultdict(list)
    publish_to_available = defaultdict(list)
    deferred_replicas = []
    if delayed_path.is_file():
        data = list(rows(delayed_path))
        assert len(data) == expected_replicas
        for row in data:
            role = role_by_task[int(row.pop("producer"))]
            denial = row.pop("last_denial")
            item = {key: int(value) for key, value in row.items()}
            complete = deferred[role]
            complete["replicas"] += 1
            complete["readers"] += item["readers"]
            assert item["offer_cycle"] <= item["first_dispatch_cycle"]
            assert item["available"] <= item["readers"]
            if not item["grant_cycle"]:
                assert not item["publish_cycle"] and not item["available"]
                complete[denial or "expired_before_grant"] += 1
                continue
            assert item["offer_cycle"] <= item["grant_cycle"] <= item["publish_cycle"] <= item["close_cycle"]
            complete["fills"] += 1
            deferred_replicas.append((role, item))
            complete["fill_read_bytes"] += item["bytes"]
            if item["readers"] == 1:
                complete["single_reader_fills"] += 1
                complete["single_reader_fill_bytes"] += item["bytes"]
            complete["on_time_first_dispatch"] += item["publish_cycle"] <= item["first_dispatch_cycle"]
            complete["available_at_dispatch"] += item["available"]
            complete["fills_available_to_any_dispatch"] += bool(item["available"])
            complete["grant_to_close_entry_cycles"] += item["close_cycle"] - item["grant_cycle"]
            if item["first_available_cycle"]:
                assert item["first_available_cycle"] >= item["publish_cycle"]
                delay = item["first_available_cycle"] - item["publish_cycle"]
                complete["publish_to_first_available_entry_cycles"] += delay
                publish_to_available[role].append(delay)
            grants_to_publish[role].append(item["publish_cycle"] - item["grant_cycle"])
    else:
        assert not expected_replicas
    deferred_total = Counter()
    for counters in deferred.values():
        deferred_total.update(counters)

    workspace_denials = [row for row in rows(path / "trace.csv.admission.csv")
                         if row["path"] == "workspace" and row["result"] == "directory"]
    fill_grants = defaultdict(list)
    fill_closes = defaultdict(list)
    for _, item in deferred_replicas:
        worker = item["worker"]
        fill_grants[worker].append(item["grant_cycle"])
        fill_closes[worker].append(item["close_cycle"])
    for times in (*fill_grants.values(), *fill_closes.values()):
        times.sort()
    live_fills_at_denial = Counter()
    for row in workspace_denials:
        worker, cycle = int(row["worker"]), int(row["cycle"])
        live_fills_at_denial[bisect_right(fill_grants[worker], cycle)
                             - bisect_right(fill_closes[worker], cycle)] += 1
    first_workspace_denial = None
    if workspace_denials:
        first = workspace_denials[0]
        cycle, worker = int(first["cycle"]), int(first["worker"])
        direct_live = Counter(role for role, target, _, grant, _, _, close in direct_replicas
                              if target == worker and grant <= cycle < close)
        delayed_live = Counter(role for role, item in deferred_replicas
                               if item["worker"] == worker and item["grant_cycle"] <= cycle < item["close_cycle"])
        first_workspace_denial = dict(
            cycle=cycle, worker=worker, consumer_role=role_by_task[int(first["task"])],
            occupied_frames=int(first["occupied_frames"]), output_entries=int(first["output_entries"]),
            dma_entries=int(first["dma_entries"]), direct_replicas_by_role=direct_live,
            delayed_replicas_by_role=delayed_live,
        )

    fields = ("ttft_cycles", "decode_steps", "prefill_hbm_read_bytes", "prefill_hbm_write_bytes",
              "prefill_tu_utilization", "prefill_tu_busy_cycles", "bitwise_tensors", "libraries",
              "program_sha256", "mean_claimed_percent", "mean_requested_percent",
              "peak_frames", "peak_directory_entries", "prefill_workspace_denials",
              "prefill_dma_landing_wait_core_cycles", "attention_continuations")
    return dict(
        {key: summary[key] for key in fields},
        peer_groups=sum(row["state"] == "ltcm" for row in peer),
        exchange_counts=exchange_counts,
        deferred=deferred_total,
        deferred_by_role=deferred,
        direct_by_role=direct_by_role,
        fill_cycles_by_role={role: quantiles(values) for role, values in grants_to_publish.items()},
        fill_publish_to_first_available_cycles_by_role={
            role: quantiles(values) for role, values in publish_to_available.items()
        },
        hbm_by_role=traffic,
        last_dependency_chain_cycles=chain,
        first_directory_workspace_denial=first_workspace_denial,
        directory_workspace_denied_tasks=len({row["task"] for row in workspace_denials}),
        delayed_replica_entries_at_workspace_directory_denial=live_fills_at_denial,
    )


def compare(shape):
    paths = {policy: CAMPAIGN / f"s{shape}-{policy}" for policy in ("protected", "delayed")}
    metrics = {policy: analyze(path) for policy, path in paths.items() if (path / "host_timing.json").exists()}
    for policy, result in metrics.items():
        assert result["decode_steps"] == 0
        assert not list(paths[policy].glob("hbm_*node*.bin"))
    if len(metrics) == 2:
        control, candidate = metrics.values()
        for key in ("libraries", "program_sha256", "prefill_tu_busy_cycles", "bitwise_tensors"):
            assert control[key] == candidate[key], key
        for name in ("program.bin", "golden.bin"):
            assert (paths["protected"] / name).samefile(paths["delayed"] / name)
        for name in ("schedule.bin", "residency.bin", "ltcm_objects.bin", "ltcm_peer_activations.bin",
                     "ltcm_prefill_exchanges.bin", "resolved_network.json"):
            assert cmp(paths["protected"] / name, paths["delayed"] / name, shallow=False), name
    return metrics


if __name__ == "__main__":
    result = {length: compare(length) for length in (512, 1024)}
    (CAMPAIGN / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    for length, variants in result.items():
        for policy, metrics in variants.items():
            print(length, policy, metrics["ttft_cycles"], dict(metrics["exchange_counts"]),
                  dict(metrics["deferred"]))
