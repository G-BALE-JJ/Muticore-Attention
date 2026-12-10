"""Summarize direct-weight-free Prefill stage timing and LTCM residency."""

import csv
import html
import json
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parent
CASES = ("standard", "protected", "attention")
POLICY_LABELS = {
    "standard": "Standard",
    "protected": "C protect",
    "attention": "Attn lookahead",
}
COLORS = {"standard": "#52677d", "protected": "#14866d", "attention": "#c66a2b"}
STAGES = (
    ("Embedding", 0, "prefill.embedding"),
    ("L0 Attn", "prefill.embedding", "prefill.l0.residual1"),
    ("L0 FFN", "prefill.l0.residual1", "prefill.l0.residual2"),
    ("L1 Attn", "prefill.l0.residual2", "prefill.l1.residual1"),
    ("L1 FFN", "prefill.l1.residual1", "prefill.l1.residual2"),
    ("Final", "prefill.l1.residual2", "ttft"),
)


def read_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def interval_bounds(milestones, ttft):
    values = {"ttft": ttft + 1, **milestones}
    result = []
    for name, start_key, stop_key in STAGES:
        start = 1 if start_key == 0 else values[start_key]
        stop = values[stop_key]
        result.append((name, start, stop))
    if sum(stop - start for _, start, stop in result) != ttft:
        raise ValueError("Stage intervals do not cover the Prefill request exactly")
    return result


def stage_residency(run, bounds):
    by_cycle = defaultdict(dict)
    for row in read_csv(run / "trace.csv.ltcm_samples.csv"):
        cycle = int(row["cycle"])
        by_cycle[cycle][row["worker"]] = (
            int(row["occupied_frames"]), int(row["published_resident_bytes"])
        )
    cycles = sorted(by_cycle)
    workers = len(by_cycle[cycles[0]])
    if not workers or any(len(by_cycle[cycle]) != workers for cycle in cycles):
        raise ValueError(f"Incomplete LTCM worker samples in {run}")

    totals = []
    for cycle in cycles:
        allocated = sum(value[0] for value in by_cycle[cycle].values())
        published = sum(value[1] for value in by_cycle[cycle].values())
        totals.append((cycle, allocated, published))

    metrics = {}
    for name, start, stop in bounds:
        allocated_page_cycles = 0
        published_byte_cycles = 0
        for index, (cycle, allocated, published) in enumerate(totals):
            next_cycle = totals[index + 1][0] if index + 1 < len(totals) else stop
            duration = max(0, min(stop, next_cycle) - max(start, cycle))
            allocated_page_cycles += allocated * duration
            published_byte_cycles += published * duration
        capacity = (stop - start) * workers * 512
        metrics[name] = {
            "allocated_sram_percent": 100 * allocated_page_cycles / capacity,
            "published_residency_percent": 100 * published_byte_cycles / (capacity * 4096),
        }
    return workers, metrics


def stage_counters(run, bounds):
    result = {name: {"page_rejections": 0, "directory_rejections": 0,
                     "hbm_read_bytes": 0, "hbm_write_bytes": 0}
              for name, _, _ in bounds}
    for row in read_csv(run / "trace.csv.admission.csv"):
        if row["event"] != "reserve":
            continue
        cycle = int(row["cycle"])
        for name, start, stop in bounds:
            if start <= cycle < stop:
                if row["result"] == "pages":
                    result[name]["page_rejections"] += 1
                elif row["result"] == "directory":
                    result[name]["directory_rejections"] += 1
                break

    for row in read_csv(run / "trace.csv"):
        cycle = int(row["end_cycle"])
        for name, start, stop in bounds:
            if start <= cycle < stop or (name == "Final" and cycle == stop):
                result[name]["hbm_read_bytes"] += int(row["hbm_read_bytes"])
                result[name]["hbm_write_bytes"] += int(row["hbm_write_bytes"])
                break
    return result


def collect():
    summaries = {}
    all_stages = []
    for shape in ("s512", "s1024"):
        summary = json.loads((ROOT / f"{shape}-summary.json").read_text())
        for case in CASES:
            run = ROOT / f"{shape}-{case}"
            config = json.loads((run / "manifest.json").read_text())["config"]
            if config.get("ltcm_direct_packed_weights", False):
                raise ValueError(f"Refusing withdrawn weight-direct case {run}")
            metrics = summary[f"{shape}-{case}"]
            milestones = metrics["operator_last_retire_cycle"]
            bounds = interval_bounds(milestones, metrics["ttft_cycles"])
            workers, residency = stage_residency(run, bounds)
            counters = stage_counters(run, bounds)
            for name, start, stop in bounds:
                all_stages.append({
                    "shape": shape,
                    "policy": case,
                    "stage": name,
                    "start_cycle": start,
                    "stop_cycle": stop,
                    "elapsed_cycles": stop - start,
                    **residency[name],
                    **counters[name],
                })
            phase = read_csv(run / "phases.csv")[0]
            summaries[f"{shape}-{case}"] = {
                "ttft_cycles": metrics["ttft_cycles"],
                "logical_hbm_read_bytes": metrics["logical_hbm_read_bytes"],
                "logical_hbm_write_bytes": metrics["logical_hbm_write_bytes"],
                "allocated_ltcm_percent": metrics["allocated_ltcm_percent"],
                "published_ltcm_percent": metrics["published_ltcm_percent"],
                "backend_hbm_bytes_per_cycle": metrics["backend_hbm_bytes_per_cycle"],
                "workers": workers,
                "phase_hbm_matches_trace": (
                    sum(row["hbm_read_bytes"] for row in counters.values()) ==
                    int(phase["hbm_read_bytes"]) and
                    sum(row["hbm_write_bytes"] for row in counters.values()) ==
                    int(phase["hbm_write_bytes"])
                ),
            }
    return summaries, all_stages


def svg_text(x, y, text, size=14, anchor="middle", fill="#263746", weight="normal"):
    return (f'<text x="{x}" y="{y}" text-anchor="{anchor}" '
            f'font-family="sans-serif" font-size="{size}" font-weight="{weight}" '
            f'fill="{fill}">{html.escape(str(text))}</text>')


def draw_panel(x, y, width, height, shape, title, rows, metric, ylabel, maximum, formatter):
    left, top, right, bottom = x + 68, y + 43, x + width - 18, y + height - 66
    plot_w, plot_h = right - left, bottom - top
    shape_values = [row[metric] for row in rows if row["shape"] == shape]
    if maximum is None:
        maximum = max(shape_values) * 1.12
    out = [svg_text(x + 10, y + 22, f"{shape.upper()} · {title}", 17, "start", weight="bold")]
    for tick in range(5):
        value = maximum * tick / 4
        py = bottom - plot_h * tick / 4
        out.append(f'<line x1="{left}" y1="{py}" x2="{right}" y2="{py}" stroke="#dce3e8"/>')
        out.append(svg_text(left - 9, py + 5, formatter(value), 11, "end", "#566572"))
    out.append(f'<line x1="{left}" y1="{top}" x2="{left}" y2="{bottom}" stroke="#52616d"/>')
    out.append(f'<line x1="{left}" y1="{bottom}" x2="{right}" y2="{bottom}" stroke="#52616d"/>')
    out.append(f'<text transform="translate({x + 18},{top + plot_h / 2}) rotate(-90)" '
               'text-anchor="middle" font-family="sans-serif" font-size="12" fill="#263746">'
               f'{html.escape(ylabel)}</text>')

    labels = [row["stage"] for row in rows if row["shape"] == shape and row["policy"] == "standard"]
    xs = [left + plot_w * index / (len(labels) - 1) for index in range(len(labels))]
    for index, label in enumerate(labels):
        out.append(svg_text(xs[index], bottom + 21, label, 11, fill="#34495a"))

    legend_y = y + 22
    for case_index, case in enumerate(CASES):
        lx = x + width - 330 + case_index * 105
        out.append(f'<line x1="{lx}" y1="{legend_y - 5}" x2="{lx + 18}" y2="{legend_y - 5}" '
                   f'stroke="{COLORS[case]}" stroke-width="3"/>')
        out.append(svg_text(lx + 23, legend_y, POLICY_LABELS[case], 10, "start", "#34495a"))

    for case in CASES:
        selected = [row for row in rows if row["shape"] == shape and row["policy"] == case]
        points = []
        for index, row in enumerate(selected):
            px = xs[index]
            py = bottom - min(maximum, row[metric]) / maximum * plot_h
            points.append(f"{px:.1f},{py:.1f}")
            out.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="4" fill="{COLORS[case]}"/>')
        out.append(f'<polyline points="{" ".join(points)}" fill="none" stroke="{COLORS[case]}" '
                   'stroke-width="2.5" stroke-linejoin="round"/>')
    return "\n".join(out)


def make_chart(rows):
    width, height = 1760, 1190
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
           f'viewBox="0 0 {width} {height}">',
           '<rect width="100%" height="100%" fill="#fbfcfd"/>',
           svg_text(width / 2, 34, "Prefill stage timing and LTCM residency", 23, weight="bold"),
           svg_text(width / 2, 58, "Direct-weight and combined runs excluded · elapsed wall cycles between retirement milestones", 13, fill="#52616d")]
    panels = (
        ("elapsed_cycles", "Stage elapsed time", "cycles (millions)", None, lambda value: f"{value / 1e6:.1f}"),
        ("allocated_sram_percent", "Average allocated LTCM", "% of 2 MiB per worker", 75, lambda value: f"{value:.0f}%"),
        ("published_residency_percent", "Average published residency", "% of 2 MiB per worker", 35, lambda value: f"{value:.0f}%"),
    )
    for row_index, (metric, title, ylabel, maximum, formatter) in enumerate(panels):
        for col_index, shape in enumerate(("s512", "s1024")):
            x = 30 + col_index * 865
            y = 78 + row_index * 360
            out.append(draw_panel(x, y, 825, 335, shape, title, rows, metric, ylabel, maximum, formatter))
    out.append(svg_text(width / 2, height - 16,
                        "Stage intervals partition the request from cycle 1 through TTFT; occupancy is sample-integrated.",
                        12, fill="#52616d"))
    out.append("</svg>")
    return "\n".join(out)


def main():
    summaries, rows = collect()
    (ROOT / "stage-metrics.json").write_text(json.dumps(
        {"whole_request": summaries, "stages": rows}, indent=2) + "\n")
    with (ROOT / "stage-metrics.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    (ROOT / "stage-metrics.svg").write_text(make_chart(rows) + "\n")
    if not all(item["phase_hbm_matches_trace"] for item in summaries.values()):
        raise ValueError("Stage-attributed HBM byte totals do not match the Prefill phase totals")
    print(json.dumps({"whole_request": summaries, "stage_count": len(rows)}, indent=2))


if __name__ == "__main__":
    main()
