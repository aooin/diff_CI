#!/usr/bin/env python3
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy.stats import gaussian_kde

VARS = [
    ("TDEF", r"$\theta_{def}$", "K"),
    ("BCLH", "BCL", "m"),
    ("SHDEF_M", r"SH$_{def}$", r"10$^{6}$ J m$^{-2}$"),
    ("LHDEF_M", r"LH$_{def}$", r"10$^{6}$ J m$^{-2}$"),
]
ORDER = [(1, "Developing"), (1, "Declining"), (2, "Developing"), (2, "Declining")]
LABELS = [f"P{ct}\n{name}" for ct, name in ORDER]
COLORS = ["#e34a3f", "#b92720", "#3182bd", "#1764a1"]
MEDIAN_COLOR = "#d62728"

def draw_violin(ax, x, v, color, half_w=0.385):

    lo, hi = np.percentile(v, [5, 95])
    if hi <= lo:
        return
    grid = np.linspace(lo, hi, 200)
    dens = gaussian_kde(v)(grid)
    dens = dens / dens.max() * half_w
    ax.fill_betweenx(grid, x - dens, x + dens, facecolor="white",
                     edgecolor=color, linewidth=3.4, zorder=3)

def draw_box(ax, x, v, color, box_w=0.40):

    p5, med, p95 = np.percentile(v, [5, 50, 95])
    q1, q3 = np.percentile(v, [25, 75])
    ax.add_patch(plt.Rectangle((x - box_w / 2, q1), box_w, max(q3 - q1, 1e-9),
                               facecolor="white", edgecolor=color,
                               linewidth=3.4, zorder=5))
    for y0, y1 in [(q3, p95), (p5, q1)]:
        ax.plot([x, x], [y0, y1], color=color, linewidth=3.0, zorder=4)
    for y in (p95, p5):
        ax.plot([x - 0.092, x + 0.092], [y, y], color=color, linewidth=3.6,
                solid_capstyle="butt", zorder=4)
    ax.plot([x - box_w / 2, x + box_w / 2], [med, med], color=MEDIAN_COLOR,
            linewidth=4.4, zorder=6)
    ax.plot([x - box_w / 2, x + box_w / 2], [np.mean(v), np.mean(v)],
            color="black", linewidth=3.0, linestyle="--", zorder=6)

def draw(ax, groups, ylabel, title):
    vals = [np.asarray(g, float) for g in groups]
    span = max(np.percentile(v, 95) for v in vals)
    fmt = "{:.0f}" if span >= 100 else "{:.2f}"
    for i, (v, color) in enumerate(zip(vals, COLORS)):
        x = i + 1
        draw_violin(ax, x, v, color)
        draw_box(ax, x, v, color)
        p5, med, p95 = np.percentile(v, [5, 50, 95])
        mean = float(np.mean(v))
        ax.text(x, p95 + .06 * span, fmt.format(p95), ha="center", va="bottom",
                fontsize=18, fontweight="normal", color=color, zorder=7)
        ax.text(x, mean + .02 * span, fmt.format(mean), ha="center", va="bottom",
                fontsize=18, fontweight="normal", color="black", zorder=7)
        ax.text(x, med - .015 * span, fmt.format(med), ha="center", va="top",
                fontsize=18, fontweight="normal", color=color, zorder=7)
        ax.text(x, p5 - .09 * span, fmt.format(p5), ha="center", va="top",
                fontsize=18, fontweight="normal", color=color, zorder=7)
    ax.set_xticks(np.arange(1, len(vals) + 1), LABELS, fontsize=19)
    ax.set_xlim(.45, len(vals) + .55)
    ax.set_ylim(-.20 * span, 1.17 * span)
    ax.set_ylabel(ylabel, fontsize=24)
    ax.set_title(title, fontsize=25, pad=8)
    ax.tick_params(axis="y", labelsize=21)
    ax.grid(axis="y", alpha=.25, linewidth=.6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(True)
    ax.text(-.075, 1.01, f"({chr(ord('a') + ax.get_subplotspec().num1)})",
            transform=ax.transAxes, ha="left", va="bottom", fontsize=23)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--out", default=str(Path(__file__).resolve().parents[1] / "images" / "fig08_hcf_ct_ci_violin_4groups.png"))
    args = ap.parse_args()

    d = pd.read_csv(args.csv, encoding="utf-8-sig")
    fig, axes = plt.subplots(2, 2, figsize=(18, 13))
    for ax, (var, sym, unit) in zip(axes.flat, VARS):
        groups = [d.loc[(d.type_ct == ct) & (d.type_name == name), var].dropna()
                  for ct, name in ORDER]
        print(var, [f"n={len(g)}, mean={g.mean():.2f}" for g in groups])
        draw(ax, groups, f"{sym} ({unit})", sym)
    fig.legend(handles=[
        Line2D([0], [0], color="black", linewidth=3.0, linestyle="--",
               label="Mean"),
        Line2D([0], [0], color=MEDIAN_COLOR, linewidth=4.4, label="Median"),
    ], loc="lower center", bbox_to_anchor=(.5, .012), ncol=2, frameon=False,
        fontsize=22, handlelength=1.6, columnspacing=2.0)
    fig.subplots_adjust(left=.06, right=.985, top=.95, bottom=.14,
                        hspace=.32, wspace=.18)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=220)
    print(args.out)

if __name__ == "__main__":
    main()
