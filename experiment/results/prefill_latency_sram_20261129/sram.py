"""Integrate all physical LTCM page events and render the Prefill SRAM curves."""
from collections import Counter
import csv
import filecmp
import json
from math import ceil

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, MaxNLocator, PercentFormatter
import numpy as np

from latency import ARCHIVE, HERE, load, csv_out
from sst_log import open_log

PAGE_BYTES = 4096
PAGES = 512
SLOTS = 64
ROLES = ('activation', 'weight', 'accumulator', 'score', 'kv', 'dma', 'output', 'cohort')
COLORS = ('#247ba0', '#f2b134', '#8065b0', '#c86690', '#3ca494', '#aebdd1', '#2d4870', '#e58d57')


def worker_history(path, stop):
    owners = [0] * PAGES
    handles = Counter()
    counters = [0] * len(ROLES)
    times = [0]
    states = [[*counters, 0]]
    span = 0
    with open_log(path) as stream:
        assert stream.readline().strip() == 'cycle,event,handle,use,physical_first_frame,frames,requested_bytes,grant_cycle'
        for line in stream:
            t, event, handle, role, offset, frames, _, grant = line.rstrip().split(',')
            t, handle, role, offset, frames, grant = map(int, (t, handle, role, offset, frames, grant))
            assert times[-1] <= t <= stop and 0 <= offset < offset + frames <= PAGES
            if t != times[-1]:
                states[-1] = [*counters, len(handles)]
                times.append(t)
                states.append(None)
            if event == 'free':
                for page in range(offset, offset + frames):
                    assert owners[page] == handle
                    owners[page] = 0
                assert handles[handle] >= frames
                handles[handle] -= frames
                if not handles[handle]:
                    del handles[handle]
                counters[role] -= frames
            else:
                assert event in ('reserve', 'extend') and grant >= t
                if event == 'extend':
                    assert handle in handles
                for page in range(offset, offset + frames):
                    assert not owners[page]
                    owners[page] = handle
                handles[handle] += frames
                counters[role] += frames
            span += 1
    states[-1] = [*counters, len(handles)]
    assert span and not handles and not any(counters) and not any(owners)
    return np.array(times, dtype=np.int64), np.array(states, dtype=np.int64), span


def integral(times, values, boundaries):
    """Integrate step values over arbitrary monotonically ordered boundaries."""
    width = np.diff(times)[:, None]
    prefix = np.concatenate((np.zeros((1, values.shape[1]), dtype=np.int64),
                             np.cumsum(values[:-1] * width, axis=0)))
    ix = np.searchsorted(times, boundaries, side='right') - 1
    totals = prefix[ix] + values[ix] * (boundaries - times[ix])[:, None]
    return np.diff(totals, axis=0)


def summarize(shape):
    name = f's{shape}-reused'
    path = HERE / name
    archive = ARCHIVE / name
    for name_to_compare in ('performance.json', 'trace.csv.tasks.csv', 'trace.csv.ltcm.csv',
                            'trace.csv.admission.csv', 'schedule.bin', 'manifest.json', 'resolved_network.json'):
        assert filecmp.cmp(path / name_to_compare, archive / name_to_compare, shallow=False), name_to_compare
    replay_libraries = {name: value for name, value in load(path / 'provenance.json')['sha256'].items()
                        if name.endswith('.so')}
    archive_libraries = {name: value for name, value in load(archive / 'provenance.json')['sha256'].items()
                         if name.endswith('.so')}
    assert replay_libraries and replay_libraries == archive_libraries
    assert (path / 'program.bin').samefile(archive / 'program.bin')
    assert (path / 'golden.bin').samefile(archive / 'golden.bin')
    replay_validation = load(path / 'validation.json')
    archive_validation = load(archive / 'validation.json')
    for key in ('passed', 'bitwise_tensors', 'cache_exact', 'architecture_audit'):
        assert archive_validation[key] == replay_validation[key]
    assert replay_validation['passed'] and replay_validation['cache_exact'] and replay_validation['architecture_audit'] == 'PASS'

    perf = load(path / 'performance.json')
    start = perf['request_start_cycle']
    token, = perf['token_ready_cycles']
    stop = perf['request_end_cycle']
    edges = np.linspace(start, token, 1001, dtype=np.int64)
    durations = np.diff(edges)
    with (path / 'trace.csv.ltcm.csv').open() as stream:
        reported = list(csv.DictReader(stream))
    worker_bins = []
    worker_summaries = []
    global_deltas = np.zeros(stop + 1, dtype=np.int32)
    for worker in range(16):
        times, states, spans = worker_history(path / f'trace.csv.ltcm.w{worker}.csv', stop)
        pages = states[:, :-1].sum(axis=1)
        full_dir = states[:, -1] >= SLOTS
        full_with_pages = full_dir & (PAGES - pages >= 128)
        values = np.column_stack((states, full_dir, full_with_pages))
        claimed = integral(times, values, np.array([0, stop]))[0]
        row = reported[worker]
        assert int(row['worker']) == worker and int(row['cycles']) == stop
        assert int(sum(claimed[:len(ROLES)]) * PAGE_BYTES) == int(row['claimed_byte_cycles'])
        for i, role in enumerate(ROLES):
            assert int(claimed[i] * PAGE_BYTES) == int(row[f'{role}_byte_cycles']), (worker, role)
        assert max(pages) <= int(row['peak_frames']) and int(row['claimed_frames_end']) == 0
        assert int(row['allocations']) == int(row['closes'])
        assert max(states[:, -1]) <= int(row['peak_directory_entries']) <= SLOTS
        worker_bins.append(integral(times, values, edges) / durations[:, None])
        global_deltas[times] += np.diff(np.r_[0, pages]).astype(np.int32)
        on_path = integral(times, values, np.array([start, token]))[0]
        worker_summaries.append(dict(worker=worker, times_of_page_events=spans,
                                     mean_pages=float(sum(on_path[:len(ROLES)]) / (token - start)),
                                     summary_peak_pages=int(row['peak_frames']),
                                     full_directory_cycles=int(on_path[-2]),
                                     full_directory_free_128_cycles=int(on_path[-1])))

    worker_bins = np.stack(worker_bins)
    roles = worker_bins[:, :, :len(ROLES)]
    worker_page_mean = 100 * roles.sum(axis=2) / PAGES
    role_mean = 100 * roles.mean(axis=0) / PAGES
    page_mean = worker_page_mean.mean(axis=0)
    full = worker_bins[:, :, -2].mean(axis=0) * 100
    full_with_pages = worker_bins[:, :, -1].mean(axis=0) * 100
    cumulative = np.cumsum(global_deltas, dtype=np.int32)
    assert not cumulative[-1] and min(cumulative) >= 0
    total_pages = cumulative[start:token]
    peak_index = int(np.argmax(total_pages)) + start
    capacity = len(reported) * PAGES
    with (HERE / f'{name}_critical_tasks.csv').open() as stream:
        chain = list(csv.DictReader(stream))
    layer_ends = [max(int(row['retire_cycle']) for row in chain if row['stage'].startswith(f'l{layer}.')) - start
                  for layer in range(2)]
    summaries = dict(
        name=name, ttft_cycles=token - start, first_cycle=start, token_cycle=token, allocator_end_cycle=stop,
        mean_allocated_percent=float(np.average(page_mean, weights=durations)),
        mean_requested_percent=100 * sum(int(row['requested_byte_cycles']) for row in reported)
            / (stop * PAGES * PAGE_BYTES * len(reported)),
        peak_global_percent=100 * int(cumulative[peak_index]) / capacity,
        time_global_occupancy_below_25_percent=100 * np.count_nonzero(total_pages * 4 < capacity) / (token - start),
        time_global_occupancy_at_least_75_percent=100 * np.count_nonzero(total_pages * 4 >= 3 * capacity) / (token - start),
        time_global_occupancy_at_least_90_percent=100 * np.count_nonzero(total_pages * 10 >= 9 * capacity) / (token - start),
        peak_global_cycle=peak_index - start, critical_layer_end_cycles=layer_ends,
        bin_max_full_directory_worker_time_percent=float(max(full)),
        time_weighted_role_percent=dict(zip(ROLES, np.average(role_mean, axis=0, weights=durations).tolist())),
        full_directory_worker_time_percent=float(np.average(full, weights=durations)),
        full_with_128_free_worker_time_percent=float(np.average(full_with_pages, weights=durations)),
        workers=worker_summaries,
    )
    data = dict(
        edges=edges - start, page_mean=page_mean, worker_page_mean=worker_page_mean,
        role_mean=role_mean, full=full, full_with_pages=full_with_pages,
    )
    print(name, summaries['mean_allocated_percent'], summaries['peak_global_percent'], flush=True)
    return summaries, data


def render(runs):
    fig, axes = plt.subplots(3, len(runs), figsize=(13.6, 8.8), sharex='col', sharey='row',
                             gridspec_kw={'height_ratios': [1, 1, 0.78]})
    fig.subplots_adjust(top=.86, bottom=.164, left=.09, right=.955, hspace=.28, wspace=.12)
    ink = '#14283d'
    directory_ceiling = max(5, 5 * ceil(max(float(data['full'].max()) for _, data in runs) / 5))
    for col, (summary, data) in enumerate(runs):
        top, middle, bottom = axes[:, col]
        x = data['edges']
        workers = data['worker_page_mean']
        band = top.fill_between(x, np.r_[workers.min(axis=0), workers.min(axis=0)[-1]],
                                np.r_[workers.max(axis=0), workers.max(axis=0)[-1]],
                                step='post', color='#8db7d7', alpha=.52, label='Min–max across 16 workers')
        mean = top.stairs(data['page_mean'], x, color='#163d61', linewidth=1.5, label='Mean across 16 workers')
        avg = summary['mean_allocated_percent']
        top.axhline(avg, color='#647d95', linestyle='--', linewidth=.8)
        shape = summary['name'].split('-')[0].upper()
        top.set_title(f'{shape}   |   Mean {avg:.2f}%   |   TTFT {summary["ttft_cycles"]:,} cycles',
                      color=ink, loc='left', weight='bold', y=1.10)
        filled = middle.stackplot(x, *np.vstack((data['role_mean'], data['role_mean'][-1])).T,
                                 colors=COLORS, step='post', linewidth=0, labels=ROLES)
        full_line = bottom.stairs(data['full'], x, color='#8a4666', linewidth=1.1,
                                  label='Directory full')
        spare_line = bottom.stairs(data['full_with_pages'], x, color='#186d77', linewidth=1.2, linestyle='--',
                                   label='Directory full, ≥128 pages free')
        bottom.set_xlabel('Cycles since request start')
        layer_ends = summary['critical_layer_end_cycles']
        boundaries = [0, *layer_ends, x[-1]]
        for left, right, label in zip(boundaries, boundaries[1:], ('Layer 0', 'Layer 1', 'Final norm + head')):
            top.text((left + right) / 2, 104, label, fontsize=8, ha='center', va='bottom',
                     color='#526a7d', clip_on=False)
        for ax in (top, middle, bottom):
            ax.set_xlim(0, x[-1])
            ax.set_ylim(0, directory_ceiling if ax is bottom else 102)
            for boundary in layer_ends:
                ax.axvline(boundary, color='#647d95', linewidth=.8, linestyle=':', zorder=4)
            ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
            ax.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
            ax.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
            ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f'{int(value):,}'))
            ax.grid(axis='y', color='#d7dfe8', linewidth=.6)
            ax.set_axisbelow(True)
            for side in ('right', 'top'):
                ax.spines[side].set_visible(False)
            for side in ('left', 'bottom'):
                ax.spines[side].set_color('#9eafc0')
            ax.tick_params(length=3, colors=ink)
        if col == 0:
            top.set_ylabel('Allocated LTCM pages')
            middle.set_ylabel('Mean occupancy by role')
            bottom.set_ylabel('Worker-time in bin')
    fig.suptitle('Prefill SRAM occupancy and directory pressure', x=.09, y=.975, ha='left',
                 fontsize=20, weight='bold', color=ink)
    fig.text(.09, .927, 'Physical LTCM allocation events · 2 MiB per worker · 1,000 duration-weighted bins per run',
             fontsize=10, color='#455d73')
    fig.legend([mean, band, full_line, spare_line], [h.get_label() for h in (mean, band, full_line, spare_line)],
               loc='lower center', bbox_to_anchor=(.53, .056), ncol=4, frameon=False, fontsize=9)
    fig.legend(filled, ROLES, loc='lower center', bbox_to_anchor=(.53, .021), ncol=8, frameon=False, fontsize=9)
    fig.savefig(HERE / 'sram_utilization.png', dpi=170, facecolor='white')
    plt.close(fig)


def main():
    runs = [summarize(shape) for shape in (512, 1024)]
    render(runs)
    rows = []
    for summary, data in runs:
        for i, mean in enumerate(data['page_mean']):
            row = dict(run=summary['name'], start_cycle=int(data['edges'][i]), end_cycle=int(data['edges'][i+1]),
                       global_mean_percent=round(float(mean), 5),
                       full_directory_worker_time_percent=round(float(data['full'][i]), 5),
                       full_directory_with_128_free_worker_time_percent=round(float(data['full_with_pages'][i]), 5))
            row.update({f'worker_{w}_percent': round(float(series[i]), 5)
                        for w, series in enumerate(data['worker_page_mean'])})
            row.update({f'{role}_percent': round(float(data['role_mean'][i, r]), 5)
                        for r, role in enumerate(ROLES)})
            rows.append(row)
    csv_out(HERE / 'sram_curve.csv', rows)
    (HERE / 'sram_summary.json').write_text(json.dumps([summary for summary, _ in runs], indent=2) + '\n')


if __name__ == '__main__':
    main()
