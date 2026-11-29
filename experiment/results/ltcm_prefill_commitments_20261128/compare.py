"""Recompute the paired pure-Prefill results from validated runs."""
from collections import Counter, defaultdict
import csv
from filecmp import cmp
import json
from pathlib import Path
import re
import struct
import sys

CAMPAIGN = Path(__file__).resolve().parent
sys.path.insert(0, str(CAMPAIGN.parents[2] / "scripts" / "ltcm_profile"))
from role_attribution import tensor_for
from timeline import quantiles, summarize

POLICIES = ("control", "global", "protected")
ATTENTION = {"score", "p", "pv", "old", "out", "scale"}


def rows(path):
    with path.open() as stream:
        yield from csv.DictReader(stream)


def read_replicas(path, timings, roles, exchanges):
    with (path / "ltcm_prefill_exchanges.bin").open("rb") as stream:
        def words(count):
            return struct.unpack(f"<{count}Q", stream.read(8 * count))

        version, count = words(2)
        assert version == 1
        for _ in range(count):
            producer, _, height, width, _, _, element, _, destinations = words(9)
            for _ in range(destinations):
                target, row0, row1, col0, col1, readers = words(6)
                consumers = words(readers)
                if producer not in exchanges:
                    continue
                cells = (height * width if int(timings[producer]["worker"]) == target
                         else (row1 - row0) * (col1 - col0))
                grant, publish = exchanges[producer]
                first_dispatch = min(int(timings[reader]["dispatch_cycle"]) for reader in consumers)
                last_retire = max(int(timings[reader]["retire_cycle"]) for reader in consumers)
                assert grant <= publish <= first_dispatch <= last_retire
                yield (roles[producer], target, (cells * element + 4095) // 4096,
                       grant, publish, first_dispatch, last_retire)


def replica_overlap(snapshot, replicas):
    pivot = int(snapshot["cycle"])
    worker = int(snapshot["worker"])
    active = defaultdict(Counter)
    for role, target, pages, grant, publish, dispatch, retire in replicas:
        if target == worker and grant <= pivot < retire:
            counters = active[role]
            counters["entries"] += 1
            counters["pages"] += pages
            counters["latest_reader_retire"] = max(counters["latest_reader_retire"], retire)
    return dict(snapshot=snapshot, active_replicas_by_role=active)


def replica_lifetimes(replicas):
    pre_dispatch = defaultdict(list)
    post_publish = defaultdict(list)
    life = Counter()
    for role, _, _, grant, publish, dispatch, retire in replicas:
        pre_dispatch[role].append(dispatch - grant)
        post_publish[role].append(dispatch - publish)
        life[role] += retire - grant
    return {
        role: dict(replicas=len(samples), grant_to_first_dispatch_entry_cycles=sum(samples),
                   grant_to_last_retire_entry_cycles=life[role],
                   publish_to_first_dispatch_cycles=quantiles(post_publish[role]))
        for role, samples in pre_dispatch.items()
    }


def analyze(path):
    summary = summarize(path)
    manifest = json.loads((path / "manifest.json").read_text())
    tensors = sorted(manifest["checks"], key=lambda item: item["address"])
    addresses = [item["address"] for item in tensors]
    timings = {}
    roles = {}
    traffic = defaultdict(Counter)
    for task, trace in zip(rows(path / "trace.csv.tasks.csv"), rows(path / "trace.csv"), strict=True):
        task_id = int(task["task"])
        timings[task_id] = task
        tensor = tensor_for(int(task["output_address"]), tensors, addresses)
        name = tensor["name"] if tensor else ""
        role = re.sub(r"^prefill\.l\d+\.", "", name)
        if re.fullmatch(r"head\d+", role):
            role = "attention_join"
        elif re.fullmatch(r"head\d+\.q\d+\..+", role):
            role = "attention_" + role.rsplit(".", 1)[-1]
        elif re.fullmatch(r"l\d+\.h\d+\.[KV]", role):
            role = "kv_" + role[-1].lower()
        roles[task_id] = role or "other"
        for key in ("hbm_read_bytes", "hbm_write_bytes"):
            traffic[roles[task_id]][key] += int(trace[key])

    exchange_summary = Counter()
    exchange_roles = defaultdict(Counter)
    admitted_exchanges = {}
    exchange_log = path / "trace.csv.ltcm.csv.exchanges.csv"
    if exchange_log.is_file():
        for row in rows(exchange_log):
            counts = exchange_roles[roles[int(row["producer"])]]
            outcome = row["reason"] or row["state"]
            exchange_summary[outcome] += 1
            counts[outcome] += 1
            exchange_summary["payload_bytes"] += int(row["payload_bytes"])
            if row["state"] == "ltcm":
                assert 0 < int(row["grant_cycle"]) <= int(row["publish_cycle"]) <= int(row["close_cycle"])
                admitted_exchanges[int(row["producer"])] = (
                    int(row["grant_cycle"]), int(row["publish_cycle"]))
            else:
                assert row["state"] == "hbm" and row["reason"] and not int(row["payload_bytes"])
            if "commitment" in outcome:
                assert row["protected_task"] and int(row["protected_task"]) in timings
        assert sum(count for key, count in exchange_summary.items() if key != "payload_bytes") == (
            manifest["dataflow"]["ltcm_prefill_exchanges"]
        )

    peer = list(rows(path / "trace.csv.ltcm.csv.peer.csv"))
    peer_denials = []
    first_score_denial = None
    for row in rows(path / "trace.csv.admission.csv"):
        if row["event"] != "reserve" or row["result"] == "granted":
            continue
        record = {key: row[key] for key in ("cycle", "worker", "task", "result", "occupied_frames",
                                          "requests", "progress_requests", "directory_limit", "output_entries")}
        if row["path"] == "peer_activation":
            peer_denials.append(record)
        if (first_score_denial is None and row["path"] == "outputs" and row["result"] == "directory"
                and roles[int(row["task"])] == "attention_score"):
            first_score_denial = record
    attention_output_denials = defaultdict(Counter)
    for row in summary["admission"]:
        if row["route"] in ("outputs", "attention_pair") and row["role"] in ATTENTION:
            attention_output_denials[row["role"]].update(row["counts"])

    chain = Counter()
    task = max(timings.values(), key=lambda item: int(item["retire_cycle"]))
    while True:
        role = roles[int(task["task"])]
        ready, dispatch, retire = (int(task[key]) for key in ("ready_cycle", "dispatch_cycle", "retire_cycle"))
        chain[role + "_ready_to_dispatch"] += dispatch - ready
        chain[role + "_dispatch_to_retire"] += retire - dispatch
        if not ready:
            break
        task = timings[int(task["last_dependency"])]

    fields = ("ttft_cycles", "prefill_hbm_read_bytes", "prefill_hbm_write_bytes",
              "prefill_tu_utilization", "prefill_tu_busy_cycles", "bitwise_tensors", "libraries",
              "program_sha256", "mean_claimed_percent", "mean_requested_percent", "peak_frames",
              "peak_directory_entries", "resident_output_lifetime", "prefill_workspace_denials",
              "prefill_dma_landing_wait_core_cycles", "attention_continuations")
    overlap = {}
    replicas = list(read_replicas(path, timings, roles, admitted_exchanges)) if admitted_exchanges else []
    for name, snapshot in (("peer", next(iter(peer_denials), None)), ("score", first_score_denial)):
        if snapshot:
            overlap[name] = replica_overlap(snapshot, replicas)
    return dict(
        {field: summary[field] for field in fields},
        decode_steps=summary["decode_steps"], exact_kv=True, audit="PASS",
        peer_groups=len(peer), peer_local=sum(row["state"] == "ltcm" for row in peer),
        peer_payload_bytes=sum(int(row["payload_bytes"]) for row in peer),
        peer_denials=peer_denials, exchanges=exchange_summary, exchanges_by_producer=exchange_roles,
        hbm_by_producer=traffic, attention_output_admission=attention_output_denials,
        last_dependency_chain_cycles=chain, first_denial_overlap=overlap,
        replica_lifetimes=replica_lifetimes(replicas),
    )


def compare(shape):
    paths = {policy: CAMPAIGN / f"s{shape}-{policy}" for policy in POLICIES}
    active = {key: path for key, path in paths.items() if (path / "host_timing.json").is_file()}
    metrics = {key: analyze(path) for key, path in active.items()}
    reference = next(iter(active.values()), None)
    for key, path in active.items():
        assert metrics[key]["decode_steps"] == 0
        assert not list(path.glob("hbm_*node*.bin"))
        assert (path / "program.bin").samefile(reference / "program.bin")
        assert (path / "golden.bin").samefile(reference / "golden.bin")
        for name in ("schedule.bin", "residency.bin", "ltcm_objects.bin", "ltcm_ffn_groups.bin",
                     "ltcm_attention_continuations.bin", "ltcm_peer_activations.bin", "resolved_network.json"):
            assert cmp(path / name, reference / name, shallow=False), name
    for field in ("libraries", "program_sha256", "prefill_tu_busy_cycles", "bitwise_tensors"):
        assert len({json.dumps(result[field], sort_keys=True) for result in metrics.values()}) <= 1, field
    if "global" in active and "protected" in active:
        name = "ltcm_prefill_exchanges.bin"
        assert cmp(active["global"] / name, active["protected"] / name, shallow=False), name
    return metrics


if __name__ == "__main__":
    shapes = [int(arg) for arg in sys.argv[1:]] or [512, 1024]
    results = {shape: compare(shape) for shape in shapes}
    (CAMPAIGN / "summary.json").write_text(json.dumps(results, indent=2) + "\n")
    for shape, variants in results.items():
        for policy, result in variants.items():
            print(shape, policy, result["ttft_cycles"], result["peer_local"], dict(result["exchanges"]))
