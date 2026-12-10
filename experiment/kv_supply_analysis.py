"""Join Prefill K/V consumers to DMA activity and measure requested operand waits."""

import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import struct


def read_rows(run, suffix, partial):
    with (run / ('trace.csv.' + suffix)).open(newline='') as stream:
        lines = (line for line in stream if not partial or line.endswith('\n'))
        return [{key: value if key == 'event' else int(value) for key, value in row.items()}
                for row in csv.DictReader(lines)]


def interval_stats(values):
    if not values:
        return {}
    ordered = sorted(values)
    return {
        'count': len(values), 'sum_cycles': sum(values), 'max_cycles': ordered[-1],
        'p50_cycles': ordered[(len(values) - 1) // 2],
        'p95_cycles': ordered[(95 * len(values) - 1) // 100],
    }


def operand_stages(first, last, path, options, fill):
    def elapsed(begin, end):
        return max(0, min(last, end) - max(first, begin))

    measured = {}
    observed_until = first
    if options:
        _, stages = max(options, key=lambda item: item[1][-1][-1])
        for stage, begin, end in stages:
            measured[stage] = elapsed(begin, end)
        observed_until = max(first, stages[-1][-1])

    matrix = fill.get('matrix_ready')
    replica = fill.get('replica_ready')
    if matrix and replica:
        measured['replica_write'] = elapsed(max(observed_until, matrix['cycle']), replica['cycle'])
        observed_until = max(observed_until, replica['cycle'])
    if path == 'cache_ready' or replica:
        measured['replica_read_to_ack'] = elapsed(observed_until, last)
    measured['other_operand_wait'] = max(0, last - first - sum(measured.values()))
    return measured


def v_source_waits(run, accesses, fills, fragments, local_transport, ticks_per_cycle, partial):
    by_fill = defaultdict(list)
    for row in read_rows(run, 'kv_local_reads.csv', partial):
        key = row['worker'], row['fragment']
        interval = local_transport.pop(key, None)
        if interval is None:
            if partial:
                continue
            raise ValueError(f'missing V source port timing for {key}')
        by_fill[row['fill']].append((row, interval))
    if not partial and local_transport:
        raise ValueError(f'{len(local_transport)} V source reads have no completed acknowledgement')

    request_counts, request_sizes = Counter(), Counter()
    all_local_fills_by_bytes = defaultdict(list)
    for fill_id, reads in by_fill.items():
        fill = fills.get(fill_id, {})
        submit = fill.get('prefetch_submit') or fill.get('demand_submit')
        matrix = fill.get('matrix_ready')
        if not submit or not matrix or fragments[fill_id]:
            continue
        source_bytes = sum(row['bytes'] for row, _ in reads)
        if source_bytes >= submit['bytes']:
            all_local_fills_by_bytes[source_bytes].append(matrix['cycle'] - submit['cycle'])
    wait = defaultdict(list)
    serialized = 0
    adjacent = 0
    for events in accesses.values():
        demand = events.get('cache_pending')
        if not demand or demand['operation'] != 2 or 'consumer_ack' not in events:
            continue
        fill_id = demand['fill']
        if fragments[fill_id]:
            continue
        matrix = fills.get(fill_id, {}).get('matrix_ready')
        reads = sorted(by_fill[fill_id], key=lambda item: item[0]['fragment'])
        if not matrix or sum(row['bytes'] for row, _ in reads) < demand['bytes']:
            if partial:
                continue
            raise ValueError(f'incomplete local V source fill {fill_id}')
        request_counts[len(reads)] += 1
        request_sizes.update(row['bytes'] for row, _ in reads)
        if any(a['ack_cycle'] > b['queued_cycle'] for (a, _), (b, _) in zip(reads, reads[1:])):
            continue
        serialized += 1
        adjacent += sum(a['address'] + a['bytes'] == b['address']
                        for (a, _), (b, _) in zip(reads, reads[1:]))
        first = demand['cycle']
        last = matrix['cycle']
        measured = Counter()
        previous_done = first
        for row, interval in reads:
            submit, start, done = (tick / ticks_per_cycle for tick in interval)
            queued = max(previous_done, min(row['queued_cycle'], submit))
            for stage, begin, end in (
                ('between_requests', previous_done, queued),
                ('before_gm_acceptance', queued, submit),
                ('waiting_for_read_port', submit, start),
                ('port_service', start, done),
            ):
                measured[stage] += max(0, min(last, end) - max(first, begin))
            previous_done = max(previous_done, done)
        measured['remaining'] = max(0, last - first - sum(measured.values()))
        measured['operand_request_to_matrix_ready'] = last - first
        for stage, value in measured.items():
            wait[stage].append(value)

    return {
        'requests_per_pending_local_fill': dict(request_counts),
        'request_bytes_for_pending_local_fills': dict(request_sizes),
        'serialized_fills': serialized,
        'adjacent_request_pairs_in_serialized_fills': adjacent,
        'all_local_source_fill_intervals_by_physical_bytes': {
            n: interval_stats(waits) for n, waits in sorted(all_local_fills_by_bytes.items())
        },
        'exposed_intervals_in_serialized_fills': {stage: interval_stats(values) for stage, values in wait.items()},
    }


def analyzer(run, partial=False):
    operations = {}
    with (run / 'program.bin').open('rb') as program:
        _, _, count, initial_bytes = struct.unpack('<4Q', program.read(32))
        program.seek(32 + initial_bytes)
        for task in range(count):
            fields = struct.unpack('<40Q', program.read(320))
            if fields[3] == 1 and fields[16] in (1, 2):
                operations[task] = fields[16]

    transport = {}
    local_transport = {}
    gemm_wait = {}
    hbm = {}
    with (run / 'sst.log').open() as stream:
        for line in stream:
            if line.startswith('[GEMM_WINDOW_FLOW] '):
                fields = dict(item.split('=', 1) for item in line.split()[1:] if '=' in item)
                if {'epoch', 'wait_b_dma', 'wait_b_gm', 'wait_a'} <= fields.keys():
                    gemm_wait[int(fields['epoch'])] = tuple(int(fields[name]) for name in
                                                           ('wait_b_dma', 'wait_b_gm', 'wait_a'))
            if line.startswith('RAMULATOR2_BACKEND_SUMMARY '):
                fields = dict(item.split('=', 1) for item in line.split()[1:] if '=' in item)
                hbm[int(fields['node'])] = {name: int(fields[name]) for name in ('read_bytes', 'write_bytes')}
            if line.startswith('[PREFILL_V_SOURCE_READ] ') and (not partial or line.endswith('\n')):
                worker, request, submit, start, done = map(int, line.split(' ', 1)[1].split(','))
                key = worker, request
                if key in local_transport or not submit <= start <= done:
                    raise ValueError(f'invalid V source port interval {line.strip()}')
                local_transport[key] = (submit, start, done)
            if not line.startswith('[PREFILL_KV_DMA] ') or (partial and not line.endswith('\n')):
                continue
            worker, fragment, submit, send, receive, land = map(int, line.split(' ', 1)[1].split(','))
            key = worker, fragment
            if key in transport or not (submit <= send <= receive <= land):
                raise ValueError(f'invalid DMA transport interval {line.strip()}')
            transport[key] = (submit, send, receive, land)

    ticks_per_cycle = 1000  # Standard 1 ps SST timebase and 1 GHz accelerator clock.
    performance = None
    if not partial:
        performance = json.loads((run / 'performance.json').read_text())
        ticks_per_cycle = performance['ticks_per_cycle']

    fragments = defaultdict(list)
    short_landing = defaultdict(Counter)
    for row in read_rows(run, 'kv_fragments.csv', partial):
        key = row['worker'], row['fragment']
        if key not in transport:
            if partial:
                continue
            raise ValueError(f'missing DMA transport for {key}')
        submit, send, receive, land = (value / ticks_per_cycle for value in transport.pop(key))
        if not (row['queued_cycle'] <= row['selected_cycle'] <= row['submitted_cycle'] <= submit):
            raise ValueError(f'invalid DMA issue order for {key}')
        stages = [
            ('dma_queue', row['queued_cycle'], row['selected_cycle']),
            ('landing_grant', row['selected_cycle'], row['submitted_cycle']),
            ('translation_and_issue', row['submitted_cycle'], send),
            ('noc_hbm_round_trip', send, receive),
            ('landing_write', receive, land),
            ('landing_extract', land, max(land, row['extracted_cycle'])),
        ]
        fragments[row['fill']].append((row, stages))
        if row['bytes'] < 4096:
            occupancy = short_landing[row['worker']]
            occupancy[row['selected_cycle']] += 1
            occupancy[row['extracted_cycle']] -= 1
    if not partial and transport:
        raise ValueError(f'{len(transport)} DMA fragments have no completed extraction')

    fills = defaultdict(dict)
    accesses = defaultdict(dict)
    reserves = Counter()
    for row in read_rows(run, 'kv_events.csv', partial):
        if row['access']:
            accesses[row['access']][row['event']] = row
        elif row['fill']:
            fills[row['fill']][row['event']] = row
        else:
            reserves[row['operation'], row['event'], row['detail']] += 1

    with (run / 'trace.csv.admission.csv').open(newline='') as stream:
        admissions = list(csv.DictReader(line for line in stream if not partial or line.endswith('\n')))
    overlap = dict.fromkeys(('peak_short_kv_landings_per_worker', 'workspace_space_denial_attempts',
                             'workspace_denials_with_short_kv_landing'), 0)
    kv_denials = Counter()
    kv_tasks = defaultdict(set)
    active_by_worker = {}
    for worker, events in short_landing.items():
        occupancy = 0
        counts = []
        cycles = sorted(events)
        for cycle in cycles:
            occupancy += events[cycle]
            counts.append(occupancy)
        active_by_worker[worker] = cycles, counts
        overlap['peak_short_kv_landings_per_worker'] = max(overlap['peak_short_kv_landings_per_worker'], max(counts))
    for row in admissions:
        if row['event'] != 'reserve' or row['result'] == 'granted':
            continue
        if row['path'] == 'kv':
            reason = row['directory_limit'] or row['result']
            kv_denials[reason] += 1
            kv_tasks[reason].add(row['task'])
        if row['path'] not in ('workspace', 'peer_window_c', 'ffn_joint') or row['result'] == 'busy':
            continue
        overlap['workspace_space_denial_attempts'] += 1
        cycles, counts = active_by_worker.get(int(row['worker']), ([], []))
        index = bisect_right(cycles, int(row['cycle'])) - 1
        if index >= 0 and counts[index]:
            overlap['workspace_denials_with_short_kv_landing'] += 1

    per_op = {}
    for operation in (1, 2):
        by_path = Counter()
        stage_wait = defaultdict(list)
        stage_wait_by_path = defaultdict(lambda: defaultdict(list))
        wait_for_source_by_path = defaultdict(list)
        wait_for_source_without_dma_by_path = defaultdict(list)
        wait_by_task = defaultdict(list)
        ready_reads = []
        spans = Counter()
        span_cycles = span_byte_cycles = 0
        operand_bytes = Counter()
        source_has_dma_by_path = Counter()
        active_fills = {fill for fill, rows in fills.items()
                        if next(iter(rows.values()))['operation'] == operation}
        for events in accesses.values():
            ack = events.get('consumer_ack')
            if ack is None:
                if partial:
                    continue
                raise ValueError('K/V access has no consumer acknowledgement')
            if ack['operation'] != operation:
                continue
            path, demand = next((key, value) for key, value in events.items() if key != 'consumer_ack')
            active_fills.add(demand['fill'])
            by_path[path] += 1
            operand_bytes[path] += demand['bytes']
            first, last = demand['cycle'], ack['cycle']
            stage_wait['operand_request_to_ack'].append(last - first)
            stage_wait_by_path[path]['operand_request_to_ack'].append(last - first)
            wait_by_task[demand['task']].append(last - first)
            if path == 'cache_ready':
                ready_reads.append(last - first)
            fill = fills.get(demand['fill'], {})
            dma_spans = fragments[demand['fill']]
            if dma_spans:
                source_has_dma_by_path[path] += 1
            if matrix := fill.get('matrix_ready'):
                wait = max(0, min(last, matrix['cycle']) - first)
                wait_for_source_by_path[path].append(wait)
                if not dma_spans:
                    wait_for_source_without_dma_by_path[path].append(wait)
            for stage, value in operand_stages(first, last, path, dma_spans, fill).items():
                stage_wait[stage].append(value)
                stage_wait_by_path[path][stage].append(value)

        for fill in active_fills:
            for fragment, _ in fragments[fill]:
                spans[fragment['bytes']] += 1
                duration = fragment['extracted_cycle'] - fragment['selected_cycle']
                span_cycles += duration
                span_byte_cycles += duration * fragment['bytes']
        per_op['QK' if operation == 1 else 'PV'] = {
            'access_paths': dict(by_path),
            'operand_bytes_by_path': dict(operand_bytes),
            'accesses_linked_to_dma_by_path': dict(source_has_dma_by_path),
            'traced_tasks': len(wait_by_task),
            'scheduled_tasks': sum(op == operation for op in operations.values()),
            'already_resident_request_to_ack': interval_stats(ready_reads),
            'gemm_wait': {
                label: interval_stats([waits[index] for task, waits in gemm_wait.items()
                                       if operations.get(task) == operation])
                for index, label in enumerate(('b_fetch', 'b_local', 'a'))
            },
            'largest_task_operand_intervals': [
                {'task': task, 'sum_cycles': sum(waits), 'accesses': len(waits)}
                for task, waits in sorted(wait_by_task.items(), key=lambda item: sum(item[1]), reverse=True)[:10]
            ],
            'exposed_operand_intervals': {stage: interval_stats(values) for stage, values in stage_wait.items()},
            'exposed_intervals_by_path': {
                path: {stage: interval_stats(values) for stage, values in waits.items()}
                for path, waits in stage_wait_by_path.items()
            },
            'operand_request_to_matrix_ready_by_path': {
                path: interval_stats(waits) for path, waits in wait_for_source_by_path.items()
            },
            'operand_request_to_matrix_ready_without_traced_dma_by_path': {
                path: interval_stats(waits) for path, waits in wait_for_source_without_dma_by_path.items()
            },
            'span_sizes': dict(sorted(spans.items())),
            'active_landing_page_cycles': span_cycles,
            'active_landing_fill_fraction': span_byte_cycles / (4096 * span_cycles) if span_cycles else None,
            'reserve_attempts': {f'{event}:{status}': count for (op, event, status), count in reserves.items()
                                 if op == operation},
        }
    per_op['admission'] = {
        'kv_denial_attempts': dict(kv_denials),
        'kv_denied_tasks': {reason: len(tasks) for reason, tasks in kv_tasks.items()},
        'overlap': dict(overlap),
    }
    if performance is not None:
        cycles = performance['prefill']['latency_cycles']
        per_op['hbm_backend'] = {
            'nodes': hbm,
            'mean_payload_bytes_per_cycle': sum(sum(node.values()) for node in hbm.values()) / cycles,
        }
    if (run / 'trace.csv.kv_local_reads.csv').exists():
        per_op['PV']['local_source_reads'] = v_source_waits(
            run, accesses, fills, fragments, local_transport, ticks_per_cycle, partial)
    return per_op


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('--partial', action='store_true')
    args = parser.parse_args()
    print(json.dumps(analyzer(args.run, args.partial), indent=2))


if __name__ == '__main__':
    main()
