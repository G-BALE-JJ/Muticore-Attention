"""Compare Down local-read traffic and matched real Prefill runs."""

import argparse
from collections import Counter, defaultdict
import csv
import importlib.util
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
POLICIES = ('baseline', 'b-order', 'private-c', 'both')
DOWN_READ = '[PREFILL_DOWN_GM_READ] '
DOWN_OPERANDS = '[PREFILL_DOWN_OPERANDS] '
DOWN_C = '[PREFILL_DOWN_C] '
GEMM = '[HYBRID_GEMM_DIAGNOSTIC] '
FLOW = '[GEMM_WINDOW_FLOW] '

previous_spec = importlib.util.spec_from_file_location(
    'down_memory', HERE.parent / 'prefill_down_memory_20261206' / 'analyze.py')
down_memory = importlib.util.module_from_spec(previous_spec)
previous_spec.loader.exec_module(down_memory)


def fields(line, prefix):
    return dict(token.split('=', 1) for token in line[len(prefix):].split())


def merge(intervals):
    result = []
    for begin, end in sorted(intervals):
        if end <= begin:
            continue
        if result and begin <= result[-1][1]:
            result[-1] = (result[-1][0], max(result[-1][1], end))
        else:
            result.append((begin, end))
    return result


def intersection(left, right):
    left_index = right_index = 0
    while left_index < len(left) and right_index < len(right):
        left_begin, left_end = left[left_index]
        right_begin, right_end = right[right_index]
        begin, end = max(left_begin, right_begin), min(left_end, right_end)
        if begin < end:
            yield begin, end
        if left_end <= right_end:
            left_index += 1
        if right_end <= left_end:
            right_index += 1


def duration(intervals):
    return sum(end - begin for begin, end in intervals)


def ports(run, policy):
    b_queue, b_late, b_service, c_service, all_service = [defaultdict(list) for _ in range(5)]
    traffic = Counter()
    c_tasks, gemm, flows = {}, {}, {}
    b_request_wait = 0
    with (run / 'sst.log').open() as stream:
        for line in stream:
            if line.startswith(DOWN_READ):
                row = fields(line, DOWN_READ)
                worker, submit, start, done, size = (int(row[key]) for key in
                    ('worker', 'submit_tick', 'start_tick', 'done_tick', 'bytes'))
                assert submit <= start < done
                role = row['role']
                traffic[role] += size
                all_service[worker].append((start, done))
                if role == 'b':
                    b_queue[worker].append((submit, start))
                    b_service[worker].append((start, done))
                    b_request_wait += start - submit
                else:
                    assert role == 'c'
                    c_service[worker].append((start, done))
            elif line.startswith(DOWN_OPERANDS):
                row = fields(line, DOWN_OPERANDS)
                worker = int(row['worker'])
                earliest = max(int(row[key]) for key in ('demand', 'prev_mac_done', 'b_write'))
                b_late[worker].append((1000 * earliest, 1000 * int(row['b_read'])))
            elif line.startswith(DOWN_C):
                row = fields(line, DOWN_C)
                task = int(row['task'])
                assert task not in c_tasks
                c_tasks[task] = tuple(int(row[key]) for key in ('private_read', 'private_write'))
            elif line.startswith(GEMM):
                row = fields(line, GEMM)
                gemm[int(row['task'])] = tuple(int(row[key]) for key in
                                              ('c_read', 'c_write', 'local_read', 'local_write'))
            elif line.startswith(FLOW):
                row = fields(line, FLOW)
                flows[int(row['epoch'])] = row

    assert c_tasks.keys() <= gemm.keys() and traffic['b']
    c_private_read, c_private_write = (sum(row[index] for row in c_tasks.values()) for index in range(2))
    c_read, c_write, local_read, local_write = (
        sum(gemm[task][index] for task in c_tasks) for index in range(4))
    assert c_read == traffic['c'] + c_private_read
    assert bool(c_private_read) == bool(c_private_write) == (policy in {'private-c', 'both'})
    assert all(flows[task]['a_first'] == '0' and flows[task]['gm_lookahead'] == '4'
               and (flows[task]['demand_order'] == '1') == (policy in {'b-order', 'both'})
               for task in c_tasks)

    by_worker = []
    for worker, services in sorted(all_service.items()):
        ordered = sorted(services)
        assert all(a[1] <= b[0] for a, b in zip(ordered, ordered[1:])), worker
        c_busy = merge(c_service[worker])
        b_waiting = merge(b_queue[worker])
        late = merge(b_late[worker])
        active = list(intersection(c_busy, b_waiting))
        by_worker.append(dict(
            worker=worker,
            c_read_port_cycles=duration(c_busy) / 1000,
            b_any_queued_cycles=duration(b_waiting) / 1000,
            b_post_landing_late_union_cycles=duration(late) / 1000,
            b_port_while_b_queued_cycles=duration(intersection(merge(b_service[worker]), b_waiting)) / 1000,
            c_port_while_b_queued_cycles=duration(active) / 1000,
            c_port_while_b_queued_and_late_cycles=duration(intersection(active, late)) / 1000,
        ))

    totals = {key: sum(row[key] for row in by_worker) for key in by_worker[0] if key != 'worker'}
    totals.update(
        b_request_queue_cycles=b_request_wait / 1000,
        b_read_bytes=traffic['b'], c_total_read_bytes=c_read, c_total_write_bytes=c_write,
        c_shared_read_bytes=traffic['c'], c_shared_write_bytes=c_write - c_private_write,
        c_private_read_bytes=c_private_read, c_private_write_bytes=c_private_write,
        all_local_read_bytes=local_read, all_local_write_bytes=local_write,
        private_c_tasks=sum(bool(row[0]) for row in c_tasks.values()),
        b_head_bypass_admissions=sum(int(flows[task]['b_head_bypass_admissions']) for task in c_tasks),
    )
    return totals, by_worker


def write_csv(path, rows):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workspace', type=Path, default=HERE / 'runs')
    parser.add_argument('--shape', choices=('512', '1024'), action='append')
    args = parser.parse_args()

    for size in args.shape or ('512', '1024'):
        reference = None
        summary, operator_rows, port_rows = {}, [], []
        for policy in POLICIES:
            run = args.workspace / f's{size}-{policy}'
            config = json.loads((run / 'manifest.json').read_text())['config']
            assert config.pop('ltcm_down_b_read_order') == (policy in {'b-order', 'both'})
            assert config.pop('ltcm_down_private_c') == (policy in {'private-c', 'both'})
            if policy == 'baseline':
                baseline_config = config
            assert config == baseline_config
            timing, _, input_hashes, operators = down_memory.summarize(run)
            port_timing, worker_ports = ports(run, policy)
            timing.update(port_timing)
            if reference is None:
                reference, reference_operators = input_hashes, operators
            baseline = summary.get('baseline', timing)
            assert reference == input_hashes
            for key in ('bitwise_tensors', 'b_read_bytes', 'c_total_read_bytes', 'c_total_write_bytes',
                        'tu_busy_cycles'):
                assert baseline[key] == timing[key], (size, policy, key)
            timing['ttft_delta_cycles'] = timing['ttft_cycles'] - baseline['ttft_cycles']
            timing['ttft_delta_percent'] = 100 * timing['ttft_delta_cycles'] / baseline['ttft_cycles']
            timing['tu_delta_pp'] = timing['tu_percent'] - baseline['tu_percent']
            timing['c_port_queue_share_percent'] = (
                100 * timing['c_port_while_b_queued_cycles'] / timing['b_any_queued_cycles']
                if timing['b_any_queued_cycles'] else 0
            )
            timing['c_port_late_share_percent'] = (
                100 * timing['c_port_while_b_queued_and_late_cycles'] /
                timing['b_post_landing_late_union_cycles']
                if timing['b_post_landing_late_union_cycles'] else 0
            )
            summary[policy] = timing
            for label, row in operators.items():
                operator_rows.append(dict(policy=policy, operator=label, **row,
                    last_retire_delta_cycles=row['last_retire'] - reference_operators[label]['last_retire']))
            port_rows.extend(dict(policy=policy, **row) for row in worker_ports)
            print(size, policy, timing['ttft_cycles'], timing['ttft_delta_cycles'], flush=True)
        write_csv(HERE / f's{size}_operators.csv', operator_rows)
        write_csv(HERE / f's{size}_read_ports.csv', port_rows)
        (HERE / f's{size}_summary.json').write_text(json.dumps(summary, indent=2) + '\n')


if __name__ == '__main__':
    main()
