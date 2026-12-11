#!/usr/bin/env python

import os
import sys
from pathlib import Path
from itertools import product
from collections import defaultdict

import numpy as np
import pandas as pd
import xarray as xr

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.weight"] = "normal"
plt.rcParams["axes.titleweight"] = "normal"
plt.rcParams["axes.labelweight"] = "normal"

BASE_DIR = Path(os.environ.get(
    "DIFFMFC_OUT", Path(__file__).resolve().parents[1]))
DATA_DIR = BASE_DIR / "data"
IMG_DIR = BASE_DIR / "images"
CT_CSV = DATA_DIR / "circulation_types_jja_2018_2023.csv"
OUT_DAILY = DATA_DIR / "env_daily_by_circulation.csv"
OUT_STATS = DATA_DIR / "env_box_stats.csv"
OUT_PNG = IMG_DIR / "fig02_env_box_by_circulation.png"
SUBSET_PNG = IMG_DIR / "fig02_env_box_by_circulation_subset.png"
PDF_PNG = IMG_DIR / "fig02_env_pdf_by_circulation.png"
PDF_SUBSET_PNG = IMG_DIR / "fig02_env_pdf_by_circulation_subset.png"
SHEAR1000_DAILY = DATA_DIR / "env_daily_shear_1000_500.csv"

CAPE_DIR = Path("/path/to/era5/cape_uv_2d")
PW_DIR = Path("/path/to/era5/precipitable_water")
PBL_DIR = Path("/path/to/era5/PBL")
LCL_DIR = Path("/path/to/era5/LCL")
LAND_MASK_PATH = Path("/path/to/static_data/land_mask.nc")

YEARS = range(2018, 2024)
JJA_MONTHS = [6, 7, 8]
LON_MIN, LON_MAX = 110.0, 120.0
LAT_MIN, LAT_MAX = 30.0, 40.0

MIN_DAILY_COVERAGE = 0.80

SOURCES = [
    (CAPE_DIR, "era5_{y}_{m:02d}.nc", "cape", "CAPE", "J kg⁻¹"),
    (CAPE_DIR, "era5_{y}_{m:02d}.nc", "kx",   "K-index", "K"),
    (CAPE_DIR, "era5_{y}_{m:02d}.nc", "cin",  "CIN", "J kg⁻¹"),
    (PW_DIR,   "era5_{y}_{m:02d}.nc", "tcwv", "PW", "mm"),
    (PBL_DIR,  "{y}_5-9.nc",          "blh",  "PBL", "m"),
    (LCL_DIR,  "{y}_5-9.nc",          "cbh",  "LCL", "m"),
]

COLOR_1 = "#fe817d"
COLOR_2 = "#81b8df"

SUBSET_VARS = [
    ("CAPE", "J kg\u207b\u00b9"),
    ("K-index", "K"),
    ("PW", "mm"),
    ("CIN", "J kg\u207b\u00b9"),
    ("Shear1000-500", "m s\u207b\u00b9"),
    ("LCLd", "m"),
]

def display_name(name):

    if name == "Shear1000-500":
        return r"Shear$_{1000\mathrm{-}500}$"
    return name

_LAND_CACHE = {}

def _nearest_idx(coord_asc, vals):

    i = np.searchsorted(coord_asc, vals)
    i = np.clip(i, 1, len(coord_asc) - 1)
    lo, hi = i - 1, i
    return np.where(np.abs(coord_asc[hi] - vals) < np.abs(vals - coord_asc[lo]),
                    hi, lo)

def land_area_weights(ds, latd, lond, lat_idx, lon_idx):

    if not _LAND_CACHE:
        mds = xr.open_dataset(LAND_MASK_PATH)
        mlat = np.asarray(mds["latitude"].values, dtype=np.float64)[::-1]
        mlon = np.asarray(mds["longitude"].values, dtype=np.float64)
        raw = np.asarray(mds["lsm"].values, dtype=np.float64)[0]
        scale = float(mds["lsm"].attrs.get("scale_factor", 1.0))
        offset = float(mds["lsm"].attrs.get("add_offset", 0.0))
        fill = float(mds["lsm"].attrs.get("_FillValue", np.nan))
        mds.close()
        land = raw * scale + offset
        land[raw == fill] = np.nan
        _LAND_CACHE["w"] = (mlat, mlon, np.clip(land, 0.0, 1.0)[::-1, :])
    mlat, mlon, mland = _LAND_CACHE["w"]

    lat_arr = np.asarray(ds[latd].values, dtype=np.float64)[lat_idx]
    lon_arr = np.asarray(ds[lond].values, dtype=np.float64)[lon_idx]
    mi = _nearest_idx(mlat, lat_arr)
    mj = _nearest_idx(mlon, lon_arr)
    land = mland[mi[:, None], mj[None, :]]
    w_area = np.cos(np.deg2rad(lat_arr))[:, None]
    return land * w_area, land

def load_daily_per_var(src_dir, fname, var):
    frames = []
    seen = set()
    for y, m in product(YEARS, JJA_MONTHS):
        f = src_dir / fname.format(y=y, m=m)
        if not f.exists():
            print(f"  [skip] missing file: {f}")
            continue
        if f in seen:
            continue
        seen.add(f)
        ds = xr.open_dataset(f)
        tdim = "valid_time" if "valid_time" in ds.dims else "time"
        latd, lond = "latitude", "longitude"
        lat = np.asarray(ds[latd].values, dtype=np.float64)
        lon = np.asarray(ds[lond].values, dtype=np.float64)
        lat_idx = np.where((lat >= LAT_MIN) & (lat <= LAT_MAX))[0]
        lon_idx = np.where((lon >= LON_MIN) & (lon <= LON_MAX))[0]
        w, _ = land_area_weights(ds, latd, lond, lat_idx, lon_idx)

        times = pd.to_datetime(ds[tdim].values)
        per_day = defaultdict(list)
        for ti in range(len(times)):
            arr = ds[var].isel({tdim: ti}).isel(
                {latd: lat_idx, lond: lon_idx}).values
            arr = np.asarray(arr, dtype=np.float64)
            valid = np.isfinite(arr) & (w > 0)
            if valid.any():
                per_day[pd.Timestamp(times[ti]).normalize()].append(
                    float(np.sum(arr[valid] * w[valid]) / np.sum(w[valid])))
        ds.close()

        ref_daily = float(np.median([len(v) for v in per_day.values()])) \
            if per_day else 0.0
        min_hours = int(np.ceil(ref_daily * MIN_DAILY_COVERAGE))
        for d, vals in per_day.items():
            if pd.Timestamp(d).month not in JJA_MONTHS:
                continue
            if len(vals) >= min_hours:
                frames.append({"date": d, var: float(np.mean(vals))})
    out = pd.DataFrame(frames).set_index("date")
    return out

def plot_box(df, panel_vars, out_png):

    fig, axes = plt.subplots(2, 3, figsize=(19, 9.5))
    for idx, (name, unit) in enumerate(panel_vars):
        ax = axes.flat[idx]
        boxes = []
        for circulation_type in [1, 2]:
            v = df.loc[df["type"] == circulation_type, name].dropna()
            boxes.append(v.values)
        bp = ax.boxplot(boxes, positions=[1, 2], widths=0.55,
                        patch_artist=True, showmeans=True,
                        medianprops={"color": "black", "linewidth": 1.2},
                        meanprops={"marker": "^", "markerfacecolor": "black",
                                   "markeredgecolor": "none",
                                   "markersize": 7})
        for i, patch in enumerate(bp["boxes"]):
            patch.set_facecolor([COLOR_1, COLOR_2][i])
            patch.set_alpha(0.70)
            patch.set_edgecolor("black")
            patch.set_linewidth(0.8)
        ax.set_xticks([1, 2])
        ax.set_xticklabels(["P1", "P2"], fontsize=17)
        ax.set_ylabel(f"{display_name(name)} ({unit})", fontsize=21)

        ax.text(0.0, 1.05, f"({chr(97 + idx)})", transform=ax.transAxes,
                va="bottom", ha="left", fontsize=20, fontweight="normal")
        ax.tick_params(axis="y", labelsize=17)
    fig.tight_layout()
    fig.savefig(out_png, dpi=200)
    plt.close(fig)

def _fmt_mean(x):

    a = abs(x)
    if a >= 100:
        return f"{x:.0f}"
    if a >= 10:
        return f"{x:.1f}"
    return f"{x:.2f}"

def plot_pdf(df, panel_vars, out_png, legend_bottom=False, show_mean=False,
             curve_linewidth=2.0):
    from scipy.stats import gaussian_kde
    fig, axes = plt.subplots(2, 3, figsize=(19, 9.5))
    for idx, (name, unit) in enumerate(panel_vars):
        ax = axes.flat[idx]
        series = []
        means = []
        for circulation_type in (1, 2):
            v = pd.to_numeric(
                df.loc[df["type"] == circulation_type, name],
                errors="coerce").dropna().to_numpy(dtype=float)
            series.append(v)
            means.append(float(np.mean(v)))

        lo = float(np.percentile(np.concatenate(series), 0.5))
        hi = float(np.percentile(np.concatenate(series), 99.5))
        grid = np.linspace(lo, hi, 300)
        curves = []
        for i, v in enumerate(series):
            v = v[(v >= lo) & (v <= hi)]
            if v.size < 5 or np.ptp(v) == 0:
                curves.append(None)
                continue
            density = gaussian_kde(v)(grid)
            curves.append(density)
            ax.fill_between(grid, density, color=[COLOR_1, COLOR_2][i],
                            alpha=0.35, linewidth=0)
            ax.plot(grid, density, color=[COLOR_1, COLOR_2][i],
                    linewidth=curve_linewidth)
        if show_mean:

            for i, m in enumerate(means):
                if lo <= m <= hi:
                    ax.axvline(m, color=[COLOR_1, COLOR_2][i],
                               linestyle="--", linewidth=1.4, alpha=0.9)

            span = hi - lo
            dens = [c for c in curves if c is not None]
            excl = lambda msk: (np.nanmax([np.max(c[msk]) for c in dens])
                                if dens and msk.any() else 0.0)
            left = excl(grid <= lo + 0.4 * span)
            right = excl(grid >= hi - 0.4 * span)
            if left <= right:
                xpos, ha = 0.035, "left"
            else:
                xpos, ha = 0.965, "right"
            for k, m in enumerate(means):
                ax.text(xpos, 0.97 - k * 0.13,
                        f"P{k + 1} mean = {_fmt_mean(m)}",
                        transform=ax.transAxes, ha=ha, va="top",
                        fontsize=15, color=[COLOR_1, COLOR_2][k],
                        fontweight="normal",
                        bbox=dict(boxstyle="round,pad=0.25", fc="white",
                                  ec="none", alpha=0.8))
        ax.set_xlabel(f"{display_name(name)} ({unit})", fontsize=19)
        ax.set_ylabel("PDF", fontsize=15)
        ax.tick_params(axis="both", labelsize=15)
        ax.text(0.0, 1.05, f"({chr(97 + idx)})", transform=ax.transAxes,
                va="bottom", ha="left", fontsize=20, fontweight="normal")
    handles = [plt.Line2D([0], [0], color=COLOR_1, lw=2.5, label="P1"),
               plt.Line2D([0], [0], color=COLOR_2, lw=2.5, label="P2")]
    if legend_bottom:

        fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False,
                   fontsize=18, bbox_to_anchor=(0.5, 0.0))
        fig.tight_layout(rect=[0, 0.045, 1, 1])
    else:
        fig.legend(handles=handles, loc="upper center", ncol=2, frameon=False,
                   fontsize=18, bbox_to_anchor=(0.5, 1.0))
        fig.tight_layout(rect=[0, 0, 1, 0.955])
    fig.savefig(out_png, dpi=400)
    plt.close(fig)

def main():
    import argparse
    parser = argparse.ArgumentParser(description="08 Daily-mean environmental variables (box plot)")
    parser.add_argument("--force", action="store_true",
                        help="Ignore saved plot data and recompute daily means")
    parser.add_argument("--subset", action="store_true",
                        help="Draw subset figure: drop PBL/LCL, add LCLd and wind shear")
    parser.add_argument("--pdf", action="store_true",
                        help="Draw probability density (PDF) curves with the same variables as the box plot")
    parser.add_argument("--pdf-subset", action="store_true",
                        help="Draw probability density (PDF) curves with subset variables and a bottom legend")
    args = parser.parse_args()

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    IMG_DIR.mkdir(parents=True, exist_ok=True)

    if args.pdf_subset:
        if not OUT_DAILY.exists():
            raise FileNotFoundError(
                f"Missing {OUT_DAILY}\nrun script 08 or 20 first")
        if not SHEAR1000_DAILY.exists():
            raise FileNotFoundError(
                f"Missing {SHEAR1000_DAILY}\nrun script 20b first")
        df = pd.read_csv(OUT_DAILY, encoding="utf-8-sig")
        shear = pd.read_csv(SHEAR1000_DAILY, encoding="utf-8-sig")
        df["date"] = pd.to_datetime(df["date"]).dt.normalize()
        shear["date"] = pd.to_datetime(shear["date"]).dt.normalize()
        df = df.merge(shear[["date", "Shear1000-500"]], on="date", how="left",
                      validate="one_to_one")
        df["LCLd"] = (pd.to_numeric(df["PBL"], errors="coerce")
                      - pd.to_numeric(df["LCL"], errors="coerce"))
        print(f"Reusing saved plot data: {OUT_DAILY} ({len(df)} days, "
              f"P1={int((df.type == 1).sum())}, "
              f"P2={int((df.type == 2).sum())})")
        plot_pdf(df, SUBSET_VARS, PDF_SUBSET_PNG, legend_bottom=True,
                 show_mean=True, curve_linewidth=4.2)
        print(f"Subset PDF density figure: {PDF_SUBSET_PNG} "
              f"(variables={[n for n, _ in SUBSET_VARS]})")
        return

    if args.pdf:
        if not OUT_DAILY.exists():
            raise FileNotFoundError(
                f"Missing {OUT_DAILY}\nrun script 08 or 20 first")
        df = pd.read_csv(OUT_DAILY, encoding="utf-8-sig")
        panel_vars = [(n, u) for _, _, _, n, u in SOURCES]
        print(f"Reusing saved plot data: {OUT_DAILY} ({len(df)} days, "
              f"P1={int((df.type == 1).sum())}, "
              f"P2={int((df.type == 2).sum())})")
        plot_pdf(df, panel_vars, PDF_PNG)
        print(f"PDF density figure: {PDF_PNG} "
              f"(variables={[n for n, _ in panel_vars]})")
        return

    if args.subset:
        if not OUT_DAILY.exists():
            raise FileNotFoundError(
                f"Missing {OUT_DAILY}\nrun script 08 or 20 first")
        df = pd.read_csv(OUT_DAILY, encoding="utf-8-sig")
        df["LCLd"] = (pd.to_numeric(df["PBL"], errors="coerce")
                      - pd.to_numeric(df["LCL"], errors="coerce"))
        print(f"Reusing saved plot data: {OUT_DAILY} ({len(df)} days, "
              f"P1={int((df.type == 1).sum())}, "
              f"P2={int((df.type == 2).sum())})")
        plot_box(df, SUBSET_VARS, SUBSET_PNG)
        print(f"Subset figure: {SUBSET_PNG} "
              f"(variables={[n for n, _ in SUBSET_VARS]})")
        return

    print("=" * 80)
    print("08. Daily-mean environmental variables under two circulation types (box plot)")
    print("Basis: regional (110-120E/30-40N) land area-weighted -> UTC daily mean; JJA 2018-2023")
    print("=" * 80)

    vars_plot = [name for _, _, _, name, _ in SOURCES]
    if (not args.force and OUT_DAILY.exists()):
        cached = pd.read_csv(OUT_DAILY, encoding="utf-8-sig")
        if set(vars_plot).issubset(cached.columns) and "type" in cached.columns:
            df = cached
            print(f"Reusing saved plot data: {OUT_DAILY} ({len(df)} days)")
        else:
            df = None
            print("Cached variables incomplete, recomputing")
    else:
        df = None

    if df is None:

        daily = None
        for src_dir, fname, var, name, unit in SOURCES:
            print(f"Reading {name} ({var}) ...")
            s = load_daily_per_var(src_dir, fname, var)
            s = s.rename(columns={var: name})
            daily = s if daily is None else daily.join(s)

        ct = pd.read_csv(CT_CSV, encoding="utf-8-sig")
        ct["date"] = pd.to_datetime(ct["date"], errors="coerce").dt.normalize()
        ct["circulation_type"] = pd.to_numeric(
            ct["circulation_type"], errors="coerce").astype("Int64")
        ct = ct.dropna(subset=["date", "circulation_type"]).drop_duplicates(
            "date")
        ct = ct.set_index("date")["circulation_type"]

        df = daily.join(ct, how="inner")
        df = df.reset_index().rename(columns={"circulation_type": "type"})
        df["type"] = df["type"].astype(int)
        print(f"Matched days: {len(df)} (P1={int((df.type==1).sum())}, "
              f"P2={int((df.type==2).sum())})")

        df.to_csv(OUT_DAILY, index=False, encoding="utf-8-sig")
        print(f"Plot data saved: {OUT_DAILY}")

    stats_rows = []
    for name in vars_plot:
        for circulation_type in [1, 2]:
            v = df.loc[df["type"] == circulation_type, name].dropna()
            stats_rows.append({
                "variable": name, "circulation_type": int(circulation_type),
                "n": len(v), "mean": float(v.mean()),
                "median": float(v.median()), "std": float(v.std()),
                "q25": float(v.quantile(0.25)), "q75": float(v.quantile(0.75)),
                "min": float(v.min()), "max": float(v.max()),
            })
    stats = pd.DataFrame(stats_rows)
    stats.to_csv(OUT_STATS, index=False, encoding="utf-8-sig")

    plot_box(df, [(n, u) for _, _, _, n, u in SOURCES], OUT_PNG)

    print("\nBox statistics:")
    print(stats.to_string(index=False))
    print(f"\nDaily means: {OUT_DAILY}")
    print(f"Statistics: {OUT_STATS}")
    print(f"Figure: {OUT_PNG}")

if __name__ == "__main__":
    main()
