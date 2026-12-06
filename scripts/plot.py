"""Figures and tables from results/eval.csv and runs/*/train_log.csv.

  python scripts/plot.py

Produces in results/:
  return_vs_p.png      main result: team return vs p, one panel per k
  progress_vs_p.png    fraction of the distance to the goal closed vs p
  drop_vs_p.png        drop rate vs p
  freeze_metrics.png   recovery time, compensation and tilt at p = 0.05, k = 10
  ablations.png        Q3: full method vs each one-component ablation at p = 0.2, k = 20
  training_curves.png  training return vs frames
  summary.md           tables, incl. the success criterion and the ablation test

Aggregation across seeds: interquartile mean (IQM) with a 95% percentile
bootstrap CI over seeds (as in rliable / marl-eval). With 3 to 5 seeds the
IQM is close to the mean, but it is less sensitive to one bad seed.
"""

import argparse
import csv
import glob
import os
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ORDER = ["B0", "B1", "FULL", "ORACLE", "no_C1", "no_C2", "no_C3", "no_C4"]
COLORS = {"ORACLE": "#000000", "B0": "#7f7f7f", "B1": "#1f77b4", "FULL": "#d62728", "no_C1": "#2ca02c", "no_C2": "#9467bd", "no_C3": "#ff7f0e", "no_C4": "#8c564b"}
LABELS = {"ORACLE": "Oracle (told who is frozen)", "B0": "B0 (no freeze training)", "B1": "B1 (freeze training)", "FULL": "Ours (C1-C4)", "no_C1": "Ours - C1 curriculum", "no_C2": "Ours - C2 teammate set", "no_C3": "Ours - C3 memory", "no_C4": "Ours - C4 freeze-aware critic/loss"}
RNG = np.random.default_rng(0)


def iqm(x):
    x = np.sort(np.asarray(x, dtype=float))
    x = x[~np.isnan(x)]
    if len(x) == 0:
        return float("nan")
    if len(x) < 4:
        return float(x.mean())
    lo, hi = int(np.floor(0.25 * len(x))), int(np.ceil(0.75 * len(x)))
    return float(x[lo:hi].mean())


def boot_ci(x, n=2000):
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    if len(x) < 2:
        return (float("nan"), float("nan"))
    stats = [iqm(RNG.choice(x, len(x))) for _ in range(n)]
    return tuple(np.percentile(stats, [2.5, 97.5]))


def load(path):
    rows = list(csv.DictReader(open(path)))
    data = defaultdict(list)  # (method, p, k) -> list of row dicts over seeds
    for r in rows:
        for key in r:
            if key != "method":
                r[key] = float(r[key])
        data[(r["method"], r["p"], int(r["k"]))].append(r)
    return data


def series(data, method, metric, k, ps):
    pts, lo, hi = [], [], []
    for p in ps:
        rows = data.get((method, p, 0 if p == 0 else k), [])
        vals = [r[metric] for r in rows]
        pts.append(iqm(vals))
        a, b = boot_ci(vals)
        lo.append(a)
        hi.append(b)
    return np.array(pts), np.array(lo), np.array(hi)


def line_plot(data, metric, ylabel, fname, out, methods, ks, ps):
    fig, axes = plt.subplots(1, len(ks), figsize=(4.6 * len(ks), 3.8), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, k in zip(axes, ks):
        for m in methods:
            y, lo, hi = series(data, m, metric, k, ps)
            if np.all(np.isnan(y)):
                continue
            ax.plot(ps, y, marker="o", color=COLORS.get(m), label=LABELS.get(m, m), lw=2 if m in ("B0", "B1", "FULL") else 1.2)
            ax.fill_between(ps, lo, hi, color=COLORS.get(m), alpha=0.15)
        ax.set_title(f"freeze length k = {k}")
        ax.set_xlabel("freeze probability p")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel(ylabel)
    axes[-1].legend(fontsize=8, loc="best")
    fig.tight_layout()
    fig.savefig(os.path.join(out, fname), dpi=160)
    plt.close(fig)


def freeze_bars(data, out, methods, p=0.05, k=10):
    metrics = [("recovery_steps", "steps to get back under the line"), ("comp_vel", "teammates' velocity towards gap"), ("tilt_freeze", "|line angle| during freezes (rad)")]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    for ax, (metric, title) in zip(axes, metrics):
        names, vals, errs = [], [], []
        for m in methods:
            rows = data.get((m, p, k), [])
            if not rows:
                continue
            v = [r[metric] for r in rows]
            c = iqm(v)
            lo, hi = boot_ci(v)
            names.append(m)
            vals.append(c)
            errs.append([[c - lo if not np.isnan(lo) else 0], [hi - c if not np.isnan(hi) else 0]])
        ax.bar(names, vals, color=[COLORS.get(m) for m in names], yerr=np.array(errs).reshape(len(names), 2).T if errs else None, capsize=3)
        ax.set_title(title, fontsize=10)
        ax.tick_params(axis="x", rotation=30)
        ax.grid(axis="y", alpha=0.3)
    fig.suptitle(f"Freeze behaviour at p = {p}, k = {k}")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "freeze_metrics.png"), dpi=160)
    plt.close(fig)


def ablation_bars(data, out, p=0.2, k=20):
    """One compact figure for Q3: the full method vs each one-component ablation, B1 as a reference line."""
    names = [m for m in ("FULL", "no_C1", "no_C2", "no_C3", "no_C4") if (m, p, k) in data]
    if len(names) < 2:
        return
    labels = {"FULL": "Ours (all)", "no_C1": "- C1\ncurriculum", "no_C2": "- C2\nteammates", "no_C3": "- C3\nmemory", "no_C4": "- C4\ncritic/loss"}
    metrics = [("return", "team return"), ("drop", "drop rate"), ("tilt_freeze", "|line angle| during freezes (rad)")]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    for ax, (metric, title) in zip(axes, metrics):
        vals, errs = [], []
        for m in names:
            v = [r[metric] for r in data[(m, p, k)]]
            c = iqm(v)
            lo, hi = boot_ci(v)
            vals.append(c)
            errs.append((0 if np.isnan(lo) else c - lo, 0 if np.isnan(hi) else hi - c))
        ax.bar([labels[m] for m in names], vals, color=[COLORS.get(m) for m in names], yerr=np.array(errs).T, capsize=3)
        if ("B1", p, k) in data:
            b1 = iqm([r[metric] for r in data[("B1", p, k)]])
            ax.axhline(b1, color=COLORS["B1"], ls="--", lw=1.2, label="B1")
            ax.legend(fontsize=8, loc="lower right" if metric == "return" else "upper right")
        if metric == "return":
            lo_v = min(vals + [iqm([r[metric] for r in data.get(("B1", p, k), [])]) or min(vals)])
            ax.set_ylim(lo_v - 2, max(vals) + 1.5)
        ax.set_title(title, fontsize=10)
        ax.tick_params(axis="x", labelsize=8)
        ax.grid(axis="y", alpha=0.3)
    fig.suptitle(f"Ablations: removing one component at a time (p = {p}, k = {k})")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "ablations.png"), dpi=160)
    plt.close(fig)


def training_curves(runs, out, methods):
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for m in methods:
        logs = sorted(glob.glob(os.path.join(runs, m, "seed*", "train_log.csv")))
        if not logs:
            continue
        curves = []
        for path in logs:
            rows = list(csv.DictReader(open(path)))
            curves.append([(float(r["frames"]), float(r["return"])) for r in rows])
        n = min(len(c) for c in curves)
        frames = np.array([curves[0][i][0] for i in range(n)])
        ys = np.array([[c[i][1] for i in range(n)] for c in curves])
        ax.plot(frames / 1e6, ys.mean(0), color=COLORS.get(m), label=LABELS.get(m, m))
        if len(ys) > 1:
            ax.fill_between(frames / 1e6, ys.min(0), ys.max(0), color=COLORS.get(m), alpha=0.12)
    ax.set_xlabel("environment frames (millions)")
    ax.set_ylabel("training return")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "training_curves.png"), dpi=160)
    plt.close(fig)


def summary_md(data, out, methods, ks, ps, metric="return", p_ref=0.05, k_ref=10):
    def cell(rows, key, fmt="{:.3f}"):
        v = [r[key] for r in rows]
        lo, hi = boot_ci(v)
        return f"{fmt.format(iqm(v))} [{fmt.format(lo)}, {fmt.format(hi)}]" if not np.isnan(lo) else fmt.format(iqm(v))

    lines = ["# Results summary", ""]
    lines.append(f"IQM over seeds, 95% bootstrap CI over seeds in brackets. Reference setting p = {p_ref}, k = {k_ref}. Headline metric: {metric}.")
    lines.append("")
    lines.append("| method | seeds | return p=0 | return ref | progress ref | drop p=0 | drop ref | recovery steps ref | comp vel ref |")
    lines.append("|---|---|---|---|---|---|---|---|---|")
    ref = {}
    for m in methods:
        r0 = data.get((m, 0.0, 0), [])
        rr = data.get((m, p_ref, k_ref), [])
        if not rr:
            continue
        ref[m] = iqm([r[metric] for r in rr])
        lines.append(
            f"| {m} | {len(rr)} | {cell(r0, 'return', '{:.1f}')} | {cell(rr, 'return', '{:.1f}')} | {cell(rr, 'progress')} | "
            f"{cell(r0, 'drop')} | {cell(rr, 'drop')} | {cell(rr, 'recovery_steps', '{:.1f}')} | {cell(rr, 'comp_vel')} |"
        )
    lines.append("")
    if all(m in ref for m in ("B0", "B1", "FULL")) and data.get(("B0", 0.0, 0)):
        lines.append("## Success criterion")
        lines.append("")
        lines.append("Proposal: the method should recover at least half of what B0 loses to freezes.")
        lines.append("")
        lines.append("| setting | B0 loses (return) | ours recovers (return) | vs B1 | B0 drops | ours drops | drops removed | share of recoverable gap (needs ORACLE) |")
        lines.append("|---|---|---|---|---|---|---|---|")
        clean = iqm([r["return"] for r in data[("B0", 0.0, 0)]])
        for p in [x for x in ps if x > 0]:
            for k in ks:
                g = {m: data.get((m, p, k), []) for m in ("B0", "B1", "FULL", "ORACLE")}
                if not (g["B0"] and g["B1"] and g["FULL"]):
                    continue
                R = {m: iqm([r["return"] for r in v]) for m, v in g.items() if v}
                D = {m: iqm([r["drop"] for r in v]) for m, v in g.items() if v}
                lost = clean - R["B0"]
                rec = (R["FULL"] - R["B0"]) / lost if lost > 1e-9 else float("nan")
                vs_b1 = R["FULL"] - R["B1"]
                drops_removed = (D["B0"] - D["FULL"]) / D["B0"] if D["B0"] > 1e-9 else float("nan")
                gap = ""
                if "ORACLE" in R and R["ORACLE"] - R["B0"] > 1e-9:
                    gap = f"{(R['FULL'] - R['B0']) / (R['ORACLE'] - R['B0']):.0%}"
                lines.append(
                    f"| p={p}, k={k} | {lost:.1f} | {rec:.0%} | {vs_b1:+.1f} | {D['B0']:.1%} | {D['FULL']:.1%} | {drops_removed:.0%} | {gap} |"
                )
        lines.append("")
        lines.append("Most of the return B0 loses is physical (fewer agents pushing), so no policy can win it back;")
        lines.append("the last column measures recovery against the ORACLE, which is told who is frozen.")
        lines.append("")
    abl = [m for m in methods if m.startswith("no_C")]
    if abl and ("FULL", p_ref, k_ref) in data:
        full = [r[metric] for r in data[("FULL", p_ref, k_ref)]]
        flo, fhi = boot_ci(full)
        lines.append("## Ablations (does removing a component change the result?)")
        lines.append("")
        lines.append("The effect counts as real if the CI without the component does not overlap the full method's CI.")
        lines.append("A higher value without the component means the component costs that metric.")
        lines.append("")
        lines.append(f"| removed | {metric} ref | CI | effect of removing it |")
        lines.append("|---|---|---|---|")
        for m in abl:
            v = [r[metric] for r in data.get((m, p_ref, k_ref), [])]
            if not v:
                continue
            lo, hi = boot_ci(v)
            if hi < flo:
                verdict = f"lower {metric} -> component helps"
            elif lo > fhi:
                verdict = f"higher {metric} -> component costs {metric}"
            else:
                verdict = "no clear change"
            lines.append(f"| {m[3:]} | {iqm(v):.3f} | [{lo:.3f}, {hi:.3f}] | {verdict} |")
        lines.append(f"| (none, full method) | {iqm(full):.3f} | [{flo:.3f}, {fhi:.3f}] | |")
        lines.append("")
    for met in (metric, "drop"):
        lines.append(f"## {met} over the whole grid (IQM over seeds)")
        lines.append("")
        lines.append("| method | k | " + " | ".join(f"p={p}" for p in ps) + " |")
        lines.append("|" + "---|" * (len(ps) + 2))
        for m in methods:
            for k in ks:
                y, _, _ = series(data, m, met, k, ps)
                if np.all(np.isnan(y)):
                    continue
                lines.append(f"| {m} | {k} | " + " | ".join(f"{v:.3f}" for v in y) + " |")
        lines.append("")
    open(os.path.join(out, "summary.md"), "w").write("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--runs", default="runs")
    args = ap.parse_args()
    data = load(os.path.join(args.results, "eval.csv"))
    methods = [m for m in ORDER if any(key[0] == m for key in data)]
    main_methods = [m for m in methods if not m.startswith("no_C")]  # keep the main plots readable
    ps = sorted({key[1] for key in data})
    ks = sorted({key[2] for key in data if key[2] > 0})
    line_plot(data, "return", "team return", "return_vs_p.png", args.results, main_methods, ks, ps)
    line_plot(data, "progress", "fraction of distance to goal closed", "progress_vs_p.png", args.results, main_methods, ks, ps)
    line_plot(data, "drop", "drop rate", "drop_vs_p.png", args.results, main_methods, ks, ps)
    ablation_bars(data, args.results)
    if any(key[1] == 0.05 and key[2] == 10 for key in data):
        freeze_bars(data, args.results, main_methods)
        summary_md(data, args.results, methods, ks, ps)
    training_curves(args.runs, args.results, main_methods)
    print(f"Figures and summary written to {args.results}/")


if __name__ == "__main__":
    main()
