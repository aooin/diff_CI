#!/usr/bin/env python
import argparse
import os
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE_DIR = Path(os.environ.get("DIFFMFC_OUT", Path(__file__).resolve().parents[1]))
DATA_DIR = BASE_DIR / "data"
IMG_DIR = BASE_DIR / "images"
FONT_SCALE = 1.0
VAR_SETS = {
    "flux": [("shraw", "SH", r"10$^{6}$ J m$^{-2}$"), ("lhraw", "LH", r"10$^{6}$ J m$^{-2}$"), ("cape", "CAPE", r"J kg$^{-1}$")],
    "hcf": [("shdef", r"SH$_{def}$", r"10$^{6}$ J m$^{-2}$"), ("lhdef", r"LH$_{def}$", r"10$^{6}$ J m$^{-2}$"), ("cape", "CAPE", r"J kg$^{-1}$")],
    "pbl_lcl": [("pbl", "PBL", "m"), ("lcl", "LCL", "m")],
    "pbl_lcl_cape": [("pbl", "PBL", "m"), ("lcl", "LCL", "m"),
                      ("cape", "CAPE", r"J kg$^{-1}$")],
    "pbl_lcl_cape_pw": [("pbl", "PBL", "m"), ("lcl", "LCL", "m"),
                         ("cape", "CAPE", r"J kg$^{-1}$"),
                         ("pw", "PW", "mm")],
    "pbl_lcl_cape_k_shear": [
        ("pbl", "PBL", "m"),
        ("lcl", "LCL", "m"),
        ("cape", "CAPE", r"J kg$^{-1}$"),
        ("kindex", "K-index", "K"),
        ("shear850_500", "Shear850–500", r"m s$^{-1}$"),
    ],
    "shdef_lhdef_sh_lh": [
        ("shdef", r"SH$_{def}$", r"10$^{6}$ J m$^{-2}$"),
        ("lhdef", r"LH$_{def}$", r"10$^{6}$ J m$^{-2}$"),
        ("shraw", "SH", r"10$^{6}$ J m$^{-2}$"),
        ("lhraw", "LH", r"10$^{6}$ J m$^{-2}$"),
    ],
    "pbl_lcl_cape_pw_shdef_lhdef_sh_lh": [
        ("shdef", r"SH$_{def}$", r"10$^{6}$ J m$^{-2}$"),
        ("lhdef", r"LH$_{def}$", r"10$^{6}$ J m$^{-2}$"),
        ("shraw", "SH", r"10$^{6}$ J m$^{-2}$"),
        ("lhraw", "LH", r"10$^{6}$ J m$^{-2}$"),
        ("pbl", "PBL", "m"), ("lcl", "LCL", "m"),
        ("cape", "CAPE", r"J kg$^{-1}$"), ("pw", "PW", "mm"),
    ],
}

def cdf_panel(ax, df, name, unit, show_legend=False):

    for ct, color in [(1, "#b2182b"), (2, "#2166ac")]:
        for stage, label, ls in [("dev", "Developing CI", "-"),
                                 ("dec", "Declining CI", "--")]:
            x = df[f"ct{ct}_{stage}"].to_numpy(float)
            ax.plot(x, df.p, color=color, ls=ls, lw=2.5,
                    label=f"P{ct} {label}")
    vals = [df[c].to_numpy(float) for c in df.columns if c != "p"]
    vals = np.concatenate(vals)
    lo, hi = np.percentile(vals, [.2, 99.8])
    span = hi - lo
    pad = span * .04 if span > 0 else max(abs(lo) * .04, .01)
    ax.set_xlim(lo-pad, hi+pad)
    ax.set_xlabel(f"{name} ({unit})", fontsize=25 * FONT_SCALE)
    ax.set_ylabel("CDF (%)", fontsize=25 * FONT_SCALE)
    ax.set_ylim(0, 100)
    if show_legend:
        ax.legend(fontsize=15 * FONT_SCALE, frameon=False, loc="lower right")
    ax.grid(alpha=.28); ax.tick_params(labelsize=20 * FONT_SCALE)

def diff_panel(ax, df, name, unit, show_legend=False):

    for ct, color in [(1, "#b2182b"), (2, "#2166ac")]:
        col = f"ct{ct}"
        x = df[col].to_numpy(float)
        low = df[f"{col}_low"].to_numpy(float)
        high = df[f"{col}_high"].to_numpy(float)
        ax.plot(x, df.p, color=color, lw=2.8, ls="-", label=f"P{ct}")
        ax.fill_betweenx(df.p, low, high, color=color, alpha=.14, linewidth=0)
    ax.axvline(0, color="#b0b0b0", lw=1.0, ls="--", zorder=2)

    values = np.concatenate([
        df["ct1"].to_numpy(float), df["ct2"].to_numpy(float),
        df["ct1_low"].to_numpy(float), df["ct1_high"].to_numpy(float),
        df["ct2_low"].to_numpy(float), df["ct2_high"].to_numpy(float),
    ])
    values = values[np.isfinite(values)]
    lo, hi = np.min(values), np.max(values)
    span = hi - lo
    if span == 0:
        pad = max(abs(lo) * .08, 1e-3)
    else:
        pad = span * .08
    ax.set_xlim(lo - pad, hi + pad)

    ax.set_xlabel(rf"$\Delta${name}", fontsize=25 * FONT_SCALE)
    ax.set_ylabel("")
    ax.grid(alpha=.28); ax.tick_params(labelsize=20 * FONT_SCALE)
    if show_legend:
        ax.legend(fontsize=15 * FONT_SCALE, frameon=False, loc="lower left")

def main():
    global FONT_SCALE
    ap = argparse.ArgumentParser()
    ap.add_argument("--suffix", default="lst12_18")
    ap.add_argument("--var-set", choices=sorted(VAR_SETS), default="hcf")
    ap.add_argument("--time-label", default="LST 12-18 (afternoon)", help="Local time period labelled for this panel set")
    ap.add_argument("--out-png", default=None)
    args = ap.parse_args()
    out = Path(args.out_png) if args.out_png else IMG_DIR / f"fig10_ci_stage_cdf_qdiff_{args.var_set}_{args.suffix}.png"
    variables = VAR_SETS[args.var_set]
    ncol = len(variables)
    if args.var_set == "pbl_lcl_cape":

        fig = plt.figure(figsize=(15.0, 9.5))
        axes = np.empty((1, 2 * ncol), dtype=object)
        group_positions = [(0.055, 0.56), (0.535, 0.56), (0.295, 0.05)]
        group_width = 0.40
        main_fraction = 4.0 / 5.35
        for c, (left, bottom) in enumerate(group_positions):
            main_width = group_width * main_fraction
            side_width = group_width - main_width
            axes[0, 2 * c] = fig.add_axes([left, bottom, main_width, 0.36])
            axes[0, 2 * c + 1] = fig.add_axes(
                [left + main_width, bottom, side_width, 0.36],
                sharey=axes[0, 2 * c],
            )
    elif args.var_set == "pbl_lcl_cape_k_shear":
        fig = plt.figure(figsize=(16.5, 10.5))
        outer = fig.add_gridspec(2, 3, wspace=0.26, hspace=0.48)
        axes = np.empty((1, 2 * ncol), dtype=object)
        for c in range(ncol):
            inner = outer[c // 3, c % 3].subgridspec(
                1, 2, width_ratios=[4.0, 1.35], wspace=0.0
            )
            axes[0, 2 * c] = fig.add_subplot(inner[0, 0])
            axes[0, 2 * c + 1] = fig.add_subplot(
                inner[0, 1], sharey=axes[0, 2 * c]
            )
    elif args.var_set in ("shdef_lhdef_sh_lh", "pbl_lcl_cape_pw",
                          "pbl_lcl_cape_pw_shdef_lhdef_sh_lh"):
        combined_8 = args.var_set == "pbl_lcl_cape_pw_shdef_lhdef_sh_lh"

        FONT_SCALE = 1.25 if combined_8 else 1.0
        fig = plt.figure(figsize=(27.0, 13.5) if combined_8 else (15.0, 10.5))
        grid_cols = 4 if combined_8 else 2
        grid_rows = 2
        outer = fig.add_gridspec(grid_rows, grid_cols, wspace=0.24, hspace=0.48)
        axes = np.empty((1, 2 * ncol), dtype=object)
        for c in range(ncol):
            inner = outer[c // grid_cols, c % grid_cols].subgridspec(
                1, 2, width_ratios=[4.0, 1.35], wspace=0.0
            )
            axes[0, 2 * c] = fig.add_subplot(inner[0, 0])
            axes[0, 2 * c + 1] = fig.add_subplot(
                inner[0, 1], sharey=axes[0, 2 * c]
            )
    else:
        fig = plt.figure(figsize=(10.5 * ncol, 5.8))
        outer = fig.add_gridspec(1, ncol, wspace=0.22)
        axes = np.empty((1, 2 * ncol), dtype=object)
        for c in range(ncol):
            inner = outer[c].subgridspec(
                1, 2,
                width_ratios=[4.0, 1.35],
                wspace=0.0,
                hspace=0.0,
            )
            axes[0, 2 * c] = fig.add_subplot(inner[0, 0])
            axes[0, 2 * c + 1] = fig.add_subplot(
                inner[0, 1], sharey=axes[0, 2 * c]
            )
    for c, (prefix, name, unit) in enumerate(variables):
        cdf = pd.read_csv(DATA_DIR / f"{prefix}_stage_cdf_{args.suffix}.csv", encoding="utf-8-sig")
        qdf = pd.read_csv(DATA_DIR / f"{prefix}_stage_quantile_diff_{args.suffix}.csv", encoding="utf-8-sig")
        if prefix in ("shraw", "lhraw"):

            cdf.loc[:, cdf.columns != "p"] *= 1e-6
            qdf.loc[:, qdf.columns != "p"] *= 1e-6
        cdf_panel(axes[0, 2 * c], cdf, name, unit, show_legend=(c == 0))
        diff_panel(axes[0, 2 * c + 1], qdf, name, unit, show_legend=False)
        axes[0, 2 * c + 1].xaxis.set_label_position("top")
        axes[0, 2 * c + 1].tick_params(
            axis="x", top=True, labeltop=True, bottom=False, labelbottom=False,
            pad=2, labelsize=15 * FONT_SCALE,
        )
        axes[0, 2 * c + 1].tick_params(axis="y", labelleft=False)
        axes[0, 2 * c + 1].xaxis.labelpad = 4

    if args.var_set in ("pbl_lcl_cape", "pbl_lcl_cape_pw"):
        axes[0, 1].set_xticks([0, 200])
        axes[0, 3].set_xticks([-500, 0])
        axes[0, 5].set_xticks([0, 500])
        if args.var_set == "pbl_lcl_cape_pw":
            axes[0, 7].set_xticks([-5, 0, 5])
    elif args.var_set == "pbl_lcl_cape_pw_shdef_lhdef_sh_lh":
        limits = [(-20, 25), (-10, 2), (-0.2, 0.2), (-0.2, 0.2)]
        ticks = [(-15, 0, 15), (-5, 0), (0, 0.2), (0, 0.2)]
        for c in range(4):
            axes[0, 2 * c + 1].set_xlim(*limits[c])
            axes[0, 2 * c + 1].set_xticks(ticks[c])
        axes[0, 9].set_xticks([0, 200])
        axes[0, 11].set_xticks([-500, 0])
        axes[0, 13].set_xticks([0, 500])
        axes[0, 15].set_xticks([-5, 0, 5])
    elif args.var_set == "shdef_lhdef_sh_lh":
        limits = [(-20, 25), (-10, 2), (-0.2, 0.2), (-0.2, 0.2)]
        ticks = [(-15, 0, 15), (-5, 0), (0, 0.2), (0, 0.2)]
        for c in range(ncol):
            axes[0, 2 * c + 1].set_xlim(*limits[c])
            axes[0, 2 * c + 1].set_xticks(ticks[c])
    for c in range(ncol):
        axes[0, 2 * c].text(
            -.015, 1.035, f"({chr(97 + c)})",
            transform=axes[0, 2 * c].transAxes,
            va="bottom",
            fontsize=19 * FONT_SCALE,
        )
    if args.var_set not in ("pbl_lcl_cape", "shdef_lhdef_sh_lh"):
        fig.subplots_adjust(left=0.065, right=0.985, bottom=0.16, top=0.94,
                            wspace=0.22)
    IMG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=600, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print("Panel figure:", out)

if __name__ == "__main__":
    main()
