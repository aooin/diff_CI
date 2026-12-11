#!/usr/bin/env python

import os
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
from scipy.stats import linregress

plt.rcParams["font.weight"] = "normal"
plt.rcParams["axes.titleweight"] = "normal"
plt.rcParams["axes.labelweight"] = "normal"

CI_CSV = Path(os.environ.get(
    "DIFFMFC_CI_CSV",
    "/path/to/radar_data/csv_files/ci_attributes_2018_2023.csv",
))
BASE_DIR = Path(os.environ.get(
    "DIFFMFC_OUT", Path(__file__).resolve().parents[1]))
DATA_DIR = BASE_DIR / "data"
IMG_DIR = BASE_DIR / "images"
ENV_DAILY = DATA_DIR / "env_daily_by_circulation.csv"
OUT_CSV = DATA_DIR / "env_ci_scatter_by_day.csv"
OUT_PNG = IMG_DIR / "fig05_env_ci_scatter.png"
SHEAR_CSV = DATA_DIR / "env_daily_shear.csv"
SHEAR_PNG = IMG_DIR / "fig05_shear_ci_scatter.png"
SUBSET_PNG = IMG_DIR / "fig05_env_ci_scatter_subset.png"

AREA_MAX = float(os.environ.get("DIFFMFC_AREA_MAX", "1000"))

YEARS = range(2018, 2024)
JJA_MONTHS = [6, 7, 8]
LON_MIN, LON_MAX = 110.0, 120.0
LAT_MIN, LAT_MAX = 30.0, 40.0

ENV_VARS = [
    ("CAPE", "CAPE (J kg\u207b\u00b9)"),
    ("K-index", "K-index (K)"),
    ("CIN", "CIN (J kg\u207b\u00b9)"),
    ("PW", "PW (mm)"),
    ("PBL", "PBL (m)"),
    ("LCL", "LCL (m)"),
]

ENV_VARS_SUBSET = [
    ("CAPE", "CAPE (J kg\u207b\u00b9)"),
    ("CIN", "CIN (J kg\u207b\u00b9)"),
    ("PW", "PW (mm)"),
    ("K-index", "K-index (K)"),
    ("Shear850-500", "Shear 850-500 hPa (m s\u207b\u00b9)"),
    ("LCLd", "LCLd (m)"),
]

COLOR_DEV = "#d95f02"
COLOR_DEC = "#1f78b4"
COLOR_RATIO = "#808080"

FIT_DARK = {"CI_Developing": "#8c2d04", "CI_Declining": "#08306b"}

def count_ci_daily():

    if not CI_CSV.exists():
        raise FileNotFoundError(f"CI CSV not found: {CI_CSV}")
    ci = pd.read_csv(
        CI_CSV, encoding="utf-8-sig", dtype={"time": str},
        usecols=["time", "type", "center_lon", "center_lat", "area"],
    )
    ci["datetime_bjt"] = pd.to_datetime(
        ci["time"].str.strip().str[:12], format="%Y%m%d%H%M",
        errors="coerce")
    ci = ci.dropna(
        subset=["datetime_bjt", "type", "center_lon", "center_lat", "area"]
    ).copy()
    ci["type"] = pd.to_numeric(ci["type"], errors="coerce")
    ci = ci.dropna(subset=["type"])
    ci["type"] = ci["type"].astype(int)

    ci = ci[
        ci["datetime_bjt"].dt.year.isin(YEARS)
        & ci["datetime_bjt"].dt.month.isin(JJA_MONTHS)
        & ci["type"].isin([0, 1])
        & ci["center_lon"].between(LON_MIN, LON_MAX, inclusive="both")
        & ci["center_lat"].between(LAT_MIN, LAT_MAX, inclusive="both")
    ].copy()
    ci = ci[ci["datetime_bjt"].dt.minute == 0]
    ci = ci[(ci["area"] > 0) & (ci["area"] <= AREA_MAX)]
    ci["date"] = (ci["datetime_bjt"] - pd.Timedelta(hours=8)).dt.normalize()

    cnt = ci.groupby(["date", "type"]).size().unstack(fill_value=0)
    cnt = cnt.rename(columns={1: "CI_Developing", 0: "CI_Declining"})
    cnt.index = pd.to_datetime(cnt.index).normalize()
    return cnt.reset_index()

def build_plot_data():

    if not ENV_DAILY.exists():
        raise FileNotFoundError(
            f"Daily-mean environmental variables not found: {ENV_DAILY}\nrun script 08 first")
    env = pd.read_csv(ENV_DAILY, encoding="utf-8-sig")
    env["date"] = pd.to_datetime(env["date"]).dt.normalize()
    env = env.set_index("date")
    cols = [v[0] for v in ENV_VARS]

    ci = count_ci_daily().set_index("date")
    df = env[cols].join(ci, how="left")
    df["CI_Developing"] = df["CI_Developing"].fillna(0).astype(int)
    df["CI_Declining"] = df["CI_Declining"].fillna(0).astype(int)
    return df.reset_index()

def build_plot_data_subset():
    if not ENV_DAILY.exists() or not OUT_CSV.exists():
        raise FileNotFoundError(
            f"Missing {ENV_DAILY} or {OUT_CSV}, run script 08/09 first")
    env = pd.read_csv(ENV_DAILY, encoding="utf-8-sig")
    env["date"] = pd.to_datetime(env["date"]).dt.normalize()
    env["LCLd"] = (pd.to_numeric(env["PBL"], errors="coerce")
                   - pd.to_numeric(env["LCL"], errors="coerce"))
    ci = pd.read_csv(OUT_CSV, encoding="utf-8-sig",
                     usecols=["date", "CI_Developing", "CI_Declining"])
    ci["date"] = pd.to_datetime(ci["date"]).dt.normalize()
    cols = ["date"] + [v[0] for v in ENV_VARS_SUBSET]
    return env[cols].merge(ci, on="date", how="inner",
                           validate="one_to_one")

def plot_scatter(df, env_vars=ENV_VARS, out_png=OUT_PNG,
                 point_alpha=0.55, legend_fontsize=16, legend_ncol=5,
                 legend_rect_bottom=0.04, bold_fit=False, ylim_max=None):

    halo = ([pe.Stroke(linewidth=5.2, foreground="white"), pe.Normal()]
            if bold_fit else None)
    fit_lw, fit_ms, fit_mew = (3.2, 9, 1.5) if bold_fit else (2.2, 6, 0)

    ratio_s = fit_ms ** 2 if bold_fit else 26
    fig, axes = plt.subplots(2, 3, figsize=(19, 9.5))
    for idx, (var, label) in enumerate(env_vars):
        ax = axes.flat[idx]
        for ci_col, color in [("CI_Developing", COLOR_DEV),
                              ("CI_Declining", COLOR_DEC)]:
            ax.scatter(df[var], df[ci_col], s=20, alpha=point_alpha,
                       color=color, edgecolors="none")
            xx = df[var].to_numpy(dtype=float)
            yy = df[ci_col].to_numpy(dtype=float)
            ok = np.isfinite(xx) & np.isfinite(yy)
            q = pd.qcut(xx[ok], 10, duplicates="drop")
            g = pd.DataFrame({"x": xx[ok], "y": yy[ok]}).groupby(
                q, observed=False)
            fit_color = FIT_DARK[ci_col] if bold_fit else color
            ax.plot(g["x"].mean().to_numpy(), g["y"].mean().to_numpy(),
                    color=fit_color, linewidth=fit_lw, marker="o",
                    markersize=fit_ms, markerfacecolor=fit_color,
                    markeredgecolor="white" if bold_fit else "none",
                    markeredgewidth=fit_mew, path_effects=halo, zorder=5)

        xx = df[var].to_numpy(dtype=float)
        dev = df["CI_Developing"].to_numpy(dtype=float)
        dec = df["CI_Declining"].to_numpy(dtype=float)
        ok = np.isfinite(xx)
        q = pd.qcut(xx[ok], 10, duplicates="drop")
        g = pd.DataFrame({"x": xx[ok], "dev": dev[ok], "dec": dec[ok]}).groupby(
            q, observed=False)
        xb = g["x"].mean().to_numpy()
        dev_sum = g["dev"].sum().to_numpy()
        dec_sum = g["dec"].sum().to_numpy()
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = np.where(dev_sum + dec_sum > 0,
                             dev_sum / (dev_sum + dec_sum), np.nan)
        okb = np.isfinite(ratio)
        ax2 = ax.twinx()
        if okb.sum() >= 2:
            res = linregress(xb[okb], ratio[okb])
            xs = np.linspace(xb[okb].min(), xb[okb].max(), 50)
            ax2.plot(xs, (res.slope * xs + res.intercept) * 100,
                     color=COLOR_RATIO, linewidth=2.4, zorder=6)
            ax2.scatter(xb[okb], ratio[okb] * 100, color=COLOR_RATIO,
                        s=ratio_s, marker="s", edgecolors="none", zorder=7)
            star = "*" if res.pvalue < 0.05 else ""
            ax.text(0.97, 0.97, f"r = {res.rvalue:.2f}{star}",
                    transform=ax.transAxes, ha="right", va="top",
                    fontsize=15, color=COLOR_RATIO)
        ax2.set_ylim(0, 100)
        ax2.set_ylabel("Developing ratio (%)", fontsize=21, color=COLOR_RATIO)
        ax2.tick_params(axis="y", labelsize=17, colors=COLOR_RATIO)

        ax.set_xlabel(label, fontsize=21)
        ax.set_ylabel("CI count", fontsize=21)
        ax.text(0.0, 1.05, f"({chr(97 + idx)})", transform=ax.transAxes,
                va="bottom", ha="left", fontsize=20, fontweight="normal")
        ax.tick_params(axis="both", labelsize=17)
        if ylim_max is not None:
            ax.set_ylim(0, ylim_max)
        ax.grid(True, alpha=0.3, linewidth=0.5)

    dev_fit = FIT_DARK["CI_Developing"] if bold_fit else COLOR_DEV
    dec_fit = FIT_DARK["CI_Declining"] if bold_fit else COLOR_DEC
    fit_ms_leg = 8 if bold_fit else 6
    fit_mec = "white" if bold_fit else "none"
    legend_handles = [
        plt.Line2D([0], [0], marker="o", color="none", markersize=9,
                   markerfacecolor=COLOR_DEV, markeredgecolor="none",
                   markeredgewidth=0, label="Developing"),
        plt.Line2D([0], [0], marker="o", color="none", markersize=9,
                   markerfacecolor=COLOR_DEC, markeredgecolor="none",
                   markeredgewidth=0, label="Declining"),
        plt.Line2D([0], [0], color=dev_fit, linewidth=2.2, marker="o",
                   markersize=fit_ms_leg, markerfacecolor=dev_fit,
                   markeredgecolor=fit_mec, markeredgewidth=1.2,
                   label="Developing (10-bin mean)"),
        plt.Line2D([0], [0], color=dec_fit, linewidth=2.2, marker="o",
                   markersize=fit_ms_leg, markerfacecolor=dec_fit,
                   markeredgecolor=fit_mec, markeredgewidth=1.2,
                   label="Declining (10-bin mean)"),
        plt.Line2D([0], [0], color=COLOR_RATIO, linewidth=2.2, marker="s",
                   markersize=fit_ms_leg, label="Developing ratio (10-bin fit)"),
    ]
    fig.legend(handles=legend_handles, loc="lower center", ncol=legend_ncol,
               frameon=False, fontsize=legend_fontsize)
    fig.tight_layout(rect=[0, legend_rect_bottom, 1, 1])
    fig.savefig(out_png, dpi=200)
    plt.close(fig)

def plot_shear():

    if not SHEAR_CSV.exists() or not OUT_CSV.exists():
        raise FileNotFoundError("Missing env_daily_shear.csv or env_ci_scatter_by_day.csv")
    shear = pd.read_csv(SHEAR_CSV, encoding="utf-8-sig",
                        usecols=["date", "Shear850-500"])
    ci = pd.read_csv(OUT_CSV, encoding="utf-8-sig",
                     usecols=["date", "CI_Developing", "CI_Declining"])
    df = shear.merge(ci, on="date", how="inner", validate="one_to_one")

    fig, ax = plt.subplots(figsize=(8.5, 6.5))
    x = df["Shear850-500"].to_numpy(dtype=float)
    for ci_col, color in [("CI_Developing", COLOR_DEV),
                          ("CI_Declining", COLOR_DEC)]:
        y = df[ci_col].to_numpy(dtype=float)
        ok = np.isfinite(x) & np.isfinite(y)
        ax.scatter(x[ok], y[ok], s=20, alpha=0.55, color=color,
                   edgecolors="none")
        q = pd.qcut(x[ok], 10, duplicates="drop")
        g = pd.DataFrame({"x": x[ok], "y": y[ok]}).groupby(
            q, observed=False)
        ax.plot(g["x"].mean().to_numpy(), g["y"].mean().to_numpy(),
                color=color, linewidth=2.2, marker="o", markersize=6,
                markerfacecolor=color, markeredgecolor="none", zorder=5)

    dev = df["CI_Developing"].to_numpy(dtype=float)
    dec = df["CI_Declining"].to_numpy(dtype=float)
    ok = np.isfinite(x)
    q = pd.qcut(x[ok], 10, duplicates="drop")
    g = pd.DataFrame({"x": x[ok], "dev": dev[ok], "dec": dec[ok]}).groupby(
        q, observed=False)
    xb = g["x"].mean().to_numpy()
    dev_sum = g["dev"].sum().to_numpy()
    dec_sum = g["dec"].sum().to_numpy()
    ratio = np.where(dev_sum + dec_sum > 0,
                     dev_sum / (dev_sum + dec_sum), np.nan)
    okb = np.isfinite(ratio)
    ax2 = ax.twinx()
    res = linregress(xb[okb], ratio[okb])
    xs = np.linspace(xb[okb].min(), xb[okb].max(), 50)
    ax2.plot(xs, (res.slope * xs + res.intercept) * 100,
             color=COLOR_RATIO, linewidth=2.4, zorder=6)
    ax2.scatter(xb[okb], ratio[okb] * 100, color=COLOR_RATIO,
                s=26, marker="s", edgecolors="none", zorder=7)
    ptext = "p < 0.05" if res.pvalue < 0.05 else f"p = {res.pvalue:.3f}"
    ax.text(0.97, 0.97, f"r = {res.rvalue:.2f}, {ptext}",
            transform=ax.transAxes, ha="right", va="top",
            fontsize=15, color=COLOR_RATIO)

    ax.set_xlabel(r"850-500 hPa wind shear (m s$^{-1}$)", fontsize=18)
    ax.set_ylabel("CI count", fontsize=18)
    ax2.set_ylim(0, 100)
    ax2.set_ylabel("Developing ratio (%)", fontsize=18, color=COLOR_RATIO)
    ax.tick_params(axis="both", labelsize=14)
    ax2.tick_params(axis="y", labelsize=14, colors=COLOR_RATIO)
    ax.grid(True, alpha=0.3, linewidth=0.5)

    handles = [
        plt.Line2D([0], [0], marker="o", color="none", markersize=8,
                   markerfacecolor=COLOR_DEV, label="Developing"),
        plt.Line2D([0], [0], marker="o", color="none", markersize=8,
                   markerfacecolor=COLOR_DEC, label="Declining"),
        plt.Line2D([0], [0], color=COLOR_DEV, linewidth=2.2, marker="o",
                   markersize=5, label="Developing (10-bin mean)"),
        plt.Line2D([0], [0], color=COLOR_DEC, linewidth=2.2, marker="o",
                   markersize=5, label="Declining (10-bin mean)"),
        plt.Line2D([0], [0], color=COLOR_RATIO, linewidth=2.2, marker="s",
                   markersize=5, label="Developing ratio (10-bin fit)"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=2,
               frameon=False, fontsize=11)
    fig.tight_layout(rect=[0, 0.13, 1, 1])
    fig.savefig(SHEAR_PNG, dpi=200)
    plt.close(fig)
    return len(df), res.rvalue, res.pvalue

def main():
    import argparse
    parser = argparse.ArgumentParser(description="09 Environmental variables vs daily counts of two CI types (scatter)")
    parser.add_argument("--force", action="store_true",
                        help="Ignore saved plot data and recount CI events")
    parser.add_argument("--shear", action="store_true",
                        help="Plot the 850-500 hPa wind-shear result only")
    parser.add_argument("--subset", action="store_true",
                        help="Draw subset figure: drop PBL/LCL, add LCLd and wind shear")
    args = parser.parse_args()

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    IMG_DIR.mkdir(parents=True, exist_ok=True)
    if args.shear:
        n, r, p = plot_shear()
        print(f"Shear figure: {SHEAR_PNG} ({n} days, r={r:.3f}, p={p:.4g})")
        return
    if args.subset:
        df = build_plot_data_subset()
        plot_scatter(df, ENV_VARS_SUBSET, SUBSET_PNG,
                     point_alpha=1.0, legend_fontsize=20, legend_ncol=3,
                     legend_rect_bottom=0.11, bold_fit=True, ylim_max=500)
        print(f"Subset figure: {SUBSET_PNG} ({len(df)} days, "
              f"variables={[v[0] for v in ENV_VARS_SUBSET]})")
        return

    print("=" * 80)
    print("09. Grid-mean environmental variables vs daily counts of two CI types (scatter)")
    print("Domain: JJA 2018-2023, 110-120E/30-40N, hourly CI, area<=1000 km2")
    print("=" * 80)

    if not args.force and OUT_CSV.exists():
        df = pd.read_csv(OUT_CSV, encoding="utf-8-sig")
        df["date"] = pd.to_datetime(df["date"]).dt.normalize()
        print(f"Reusing saved plot data: {OUT_CSV} ({len(df)} days)")
    else:
        df = build_plot_data()
        df.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")
        print(f"Plot data saved: {OUT_CSV} ({len(df)} days)")

    print(f"Days: {len(df)}, "
          f"Developing total={int(df['CI_Developing'].sum()):,}, "
          f"Declining total={int(df['CI_Declining'].sum()):,}")

    plot_scatter(df)
    print(f"Figure: {OUT_PNG}")

ENV_DAILY = DATA_DIR / "env_ci_scatter_by_ct.csv"
ENV_VARS_SUBSET = [
    ("CAPE", "CAPE (J kg⁻¹)"), ("CIN", "CIN (J kg⁻¹)"),
    ("PW", "PW (mm)"), ("K-index", "K-index (K)"),
    ("Shear1000-500", r"Shear$_{1000-500}$ hPa (m s$^{-1}$)"),
    ("LCLd", "LCLd (m)"),
]
SUBSET_PNG = IMG_DIR / "fig05_env_ci_scatter_subset_shear1000_500.png"

def main():
    df = build_plot_data_subset()
    plot_scatter(df, ENV_VARS_SUBSET, SUBSET_PNG, point_alpha=1.0,
                 legend_fontsize=20, legend_ncol=3,
                 legend_rect_bottom=0.11, bold_fit=True, ylim_max=500)
    print(f"Subset figure: {SUBSET_PNG} ({len(df)} days, variables={[v[0] for v in ENV_VARS_SUBSET]})")

if __name__ == "__main__":
    main()
