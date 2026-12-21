#!/usr/bin/env python3
"""Summarise a run_benchmarks.sh results folder as Markdown tables.

Usage: python3 analyse_results.py <results folder>

Writes analysis.md into the folder and prints it. Uses only the standard
library. Times are medians in microseconds unless marked ms.
"""

import csv
import re
import statistics
import sys
from datetime import datetime
from pathlib import Path


def read_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


def fmt(x, digits=1):
    return "–" if x != x else f"{x:,.{digits}f}"


def table(headers, rows):
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join("---:" for _ in headers) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def crossover_section(d):
    rows = []
    for p in sorted(d.glob("crossover-*.summary.csv")):
        rows += read_csv(p)
    if not rows:
        return None
    lines = ["## CPU-only against Metal-only NTT (crossover)", ""]
    body = []
    by_key = {}
    for r in rows:
        h, w, mode = int(r["log_height"]), int(r["width"]), r["gpu_mode"]
        cpu, metal, cb = num(r["full_cpu"]), num(r["full_metal"]), num(r["full_metal_cb"])
        by_key[(w, h, mode)] = (cpu, metal, cb)
    for (w, h, mode), (cpu, metal, cb) in sorted(by_key.items()):
        winner = "Metal" if metal < cpu else "CPU"
        body.append([f"2^{h} x {w}", mode, fmt(cpu), fmt(metal), fmt(cb), fmt(metal - cb),
                     winner, fmt(cpu / metal, 2)])
    lines.append(table(["Shape", "GPU mode", "CPU", "Metal call", "Metal GPU exec",
                        "Metal outside GPU", "Faster", "CPU / Metal"], body))
    lines += ["", "Smallest height at which Metal beats the CPU, per width:", ""]
    cross = []
    for w in sorted({k[0] for k in by_key}):
        row = [str(w)]
        for mode in ("bursty", "primed"):
            hs = sorted(h for (ww, h, m) in by_key if ww == w and m == mode)
            wins = [h for h in hs if by_key[(w, h, mode)][1] < by_key[(w, h, mode)][0]]
            if not hs:
                row.append("–")
            elif not wins:
                row.append(f"none up to 2^{hs[-1]}")
            else:
                first = wins[0]
                note = "" if all(h in wins for h in hs if h >= first) else " (not consistent above)"
                row.append(f"2^{first}{note}")
        cross.append(row)
    lines.append(table(["Width", "Bursty", "Primed"], cross))
    gpu_state = []
    for (w, h, mode), (_, _, cb) in sorted(by_key.items()):
        if mode == "bursty" and (w, h, "primed") in by_key:
            pcb = by_key[(w, h, "primed")][2]
            gpu_state.append([f"2^{h} x {w}", fmt(cb), fmt(pcb), fmt(cb / pcb, 2)])
    if gpu_state:
        lines += ["", "GPU execution time, bursty against primed (a ratio well above 1 suggests a lower GPU clock in bursty mode):", ""]
        lines.append(table(["Shape", "Bursty GPU exec", "Primed GPU exec", "Bursty / primed"], gpu_state))
    return "\n".join(lines)


def split_section(d):
    rows = []
    for p in sorted(d.glob("split-*.summary.csv")):
        rows += read_csv(p)
    rows = [r for r in rows if r["gpu_cols"]]
    if not rows:
        return None
    lines = ["## CPU/Metal column splits at WHIR shapes", "",
             "Headroom is the best single processor minus both prepacked halves at once "
             "(positive means the split wins before packing and merging). "
             "Net is headroom minus packing and merging.", ""]
    body = []
    for r in sorted(rows, key=lambda r: (int(r["width"]), int(r["log_height"]), r["gpu_mode"], int(r["gpu_cols"]))):
        best = min(num(r["full_cpu"]), num(r["full_metal"]))
        conc, head = num(r["concurrent"]), num(r["headroom_vs_best"])
        copies = num(r["pack"]) + num(r["merge"])
        body.append([
            f"2^{r['log_height']} x {r['width']}", r["gpu_mode"], f"{r['gpu_cols']}/{r['width']}",
            fmt(num(r["full_cpu"])), fmt(num(r["full_metal"])), fmt(num(r["ideal_max"])), fmt(conc),
            fmt(head), fmt(100 * head / best, 1) + "%", fmt(copies), fmt(head - copies),
            fmt(num(r["end_to_end"])), fmt(num(r["cpu_slowdown"]), 2), fmt(num(r["gpu_cb_slowdown"]), 2),
        ])
    lines.append(table(["Shape", "GPU mode", "GPU cols", "All-CPU", "All-Metal", "Ideal (solo max)",
                        "Concurrent", "Headroom", "Headroom %", "Pack + merge", "Net",
                        "Pack+run+merge", "CPU slowdown", "GPU slowdown"], body))
    wins = [r for r in body if r[7] != "–" and float(r[7].replace(",", "")) > 0]
    lines += ["", f"Splits with positive headroom: {len(wins)} of {len(body)}."]
    return "\n".join(lines)


def commit_section(d):
    rows = []
    for p in sorted(d.glob("commit-*.summary.csv")):
        rows += read_csv(p)
    if not rows:
        return None
    lines = ["## WHIR first commitment: CPU stages against Metal's fused path", "",
             "Times in ms. Shares are of the sum of the three CPU stages.", ""]
    body = []
    for r in sorted(rows, key=lambda r: (int(r["num_vars"]), r["gpu_mode"])):
        tp, dft, cm = num(r["cpu_transpose_pad"]), num(r["cpu_dft"]), num(r["cpu_commit"])
        s = tp + dft + cm
        body.append([r["num_vars"], f"2^{int(r['height']).bit_length() - 1} x {r['width']}", r["gpu_mode"],
                     fmt(tp / 1e3, 2), fmt(dft / 1e3, 2), fmt(cm / 1e3, 2),
                     f"{100 * tp / s:.0f}% / {100 * dft / s:.0f}% / {100 * cm / s:.0f}%",
                     fmt(num(r["cpu_total"]) / 1e3, 2), fmt(num(r["metal_fused"]) / 1e3, 2),
                     fmt(num(r["metal_speedup"]), 2) + "x"])
    lines.append(table(["num_vars", "NTT shape", "GPU mode", "Transpose+pad", "NTT", "Merkle commit",
                        "Shares (T / NTT / Merkle)", "CPU total", "Metal fused", "Metal speedup"], body))
    return "\n".join(lines)


SAMPLE_RE = re.compile(r"\*\*\* Sampled system activity \((.+?)\) \(([\d.]+)ms elapsed\)")
FREQ_RE = re.compile(r"GPU HW active frequency:\s+([\d.]+)\s*MHz")
RES_RE = re.compile(r"GPU HW active residency:\s+([\d.]+)%")


def powermetrics_section(d):
    pm, phases_path = d / "powermetrics.txt", d / "phases.csv"
    if not pm.exists() or not phases_path.exists():
        return None
    samples = []  # (epoch, freq MHz, residency %)
    cur = None
    for line in pm.read_text(errors="replace").splitlines():
        m = SAMPLE_RE.search(line)
        if m:
            try:
                cur = {"t": datetime.strptime(m.group(1), "%a %b %d %H:%M:%S %Y %z").timestamp()}
            except ValueError:
                cur = None
            continue
        if cur is None:
            continue
        if (m := FREQ_RE.search(line)):
            cur["f"] = float(m.group(1))
        elif (m := RES_RE.search(line)):
            cur["r"] = float(m.group(1))
            if "f" in cur:
                samples.append((cur["t"], cur["f"], cur["r"]))
            cur = None
    if not samples:
        return "## GPU frequency\n\npowermetrics.txt has no parsable GPU samples."
    lines = ["## GPU frequency during each run (powermetrics, 100 ms samples)", "",
             "Only samples with GPU activity are counted. Timestamps have one-second resolution, "
             "so samples at the edges of a run may belong to its neighbour.", ""]
    body = []
    for ph in read_csv(phases_path):
        t0, t1 = num(ph["start_epoch"]), num(ph["end_epoch"])
        active = [(f, r) for (t, f, r) in samples if t0 + 1 <= t <= t1 and r > 0]
        if not active:
            body.append([ph["name"], "0", "–", "–", "–"])
            continue
        fs = sorted(f for f, _ in active)
        body.append([ph["name"], str(len(active)), fmt(statistics.median(fs), 0),
                     f"{fmt(fs[len(fs) // 10], 0)}–{fmt(fs[(9 * len(fs)) // 10], 0)}",
                     fmt(statistics.median(r for _, r in active), 1) + "%"])
    lines.append(table(["Run", "Active samples", "Median MHz", "10th–90th pct MHz", "Median active residency"], body))
    return "\n".join(lines)


def merkle_section(d):
    rows = []
    for p in sorted(d.glob("merkle-*.summary.csv")):
        rows += read_csv(p)
    rows = [r for r in rows if r["cpu_share"]]
    if not rows:
        return None
    lines = ["## CPU/Metal row splits of one Merkle tree", "",
             "The CPU hashes the first rows (its share), Metal the rest, from the same buffer. "
             "Headroom is the best single processor minus both sides at once, before joining "
             "their layers. Net is the best single processor minus the whole split, join included "
             "(positive means the split wins). Slowdowns are each side's time while both run "
             "divided by its time alone.", ""]
    body = []
    key = lambda r: (int(r["width"]), int(r["log_height"]), r["gpu_mode"], int(r["threads"]),
                     int(r["cpu_share"].split("/")[1]))
    for r in sorted(rows, key=key):
        best = min(num(r["full_cpu"]), num(r["full_metal"]))
        head, net = num(r["headroom_vs_best"]), num(r["net_vs_best"])
        ms = lambda x: fmt(num(x) / 1000, 2)
        body.append([
            f"2^{r['log_height']} x {r['width']}", r["gpu_mode"], r["threads"], r["cpu_share"],
            ms(r["full_cpu"]), ms(r["full_metal"]), ms(r["ideal_max"]), ms(r["concurrent"]),
            ms(r["merge"]), ms(r["end_to_end"]), fmt(head / 1000, 2), fmt(100 * head / best, 1) + "%",
            fmt(net / 1000, 2), fmt(100 * net / best, 1) + "%",
            fmt(num(r["cpu_slowdown"]), 2), fmt(num(r["gpu_slowdown"]), 2),
        ])
    lines.append(table(["Shape", "GPU mode", "Threads", "CPU share", "All-CPU ms", "All-Metal ms",
                        "Ideal ms", "Concurrent ms", "Join ms", "Split total ms", "Headroom ms",
                        "Headroom %", "Net ms", "Net %", "CPU slowdown", "GPU slowdown"], body))
    heads = sum(1 for r in rows if num(r["headroom_vs_best"]) > 0)
    nets = sum(1 for r in rows if num(r["net_vs_best"]) > 0)
    lines += ["", f"Splits with positive headroom: {heads} of {len(rows)}; "
                  f"faster than the best single processor including the join: {nets} of {len(rows)}."]
    return "\n".join(lines)


def main():
    if len(sys.argv) != 2:
        print(__doc__)
        sys.exit(1)
    d = Path(sys.argv[1]).resolve()
    parts = [f"# Benchmark analysis: {d.name}", ""]
    meta = d / "meta.txt"
    if meta.exists():
        head = meta.read_text().split("top processes")[0].strip()
        parts += ["```", head, "```", ""]
    for section in (crossover_section, split_section, commit_section, merkle_section, powermetrics_section):
        s = section(d)
        if s:
            parts += [s, ""]
    text = "\n".join(parts)
    (d / "analysis.md").write_text(text)
    print(text)
    print(f"\n(written to {d / 'analysis.md'})")


if __name__ == "__main__":
    main()
