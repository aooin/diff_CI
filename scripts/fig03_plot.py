#!/usr/bin/env python

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

CI_CSV = Path(os.environ.get(
    "DIFFMFC_CI_CSV",
    "/path/to/radar_data/csv_files/ci_attributes_2018_2023.csv",
))
BASE_DIR = Path(os.environ.get(
    "DIFFMFC_OUT", Path(__file__).resolve().parents[1]))
DATA_DIR = BASE_DIR / "data"
IMG_DIR = BASE_DIR / "images"
CT_CSV = DATA_DIR / "circulation_types_jja_2018_2023.csv"

YEARS = range(2018, 2024)
JJA_MONTHS = [6, 7, 8]
LON_MIN, LON_MAX = 110.0, 120.0
LAT_MIN, LAT_MAX = 30.0, 40.0
TYPE_INFO = {
    1: ("Developing", "#d95f02"),
    0: ("Declining", "#1f78b4"),
}

LST_EDGES = np.arange(0.0, 25.0, 1.0)
LAT_EDGES = np.arange(LAT_MIN, LAT_MAX + 1e-9, 0.5)
LST_CENTERS = np.round((LST_EDGES[:-1] + LST_EDGES[1:]) / 2.0, 4)
LAT_CENTERS = np.round((LAT_EDGES[:-1] + LAT_EDGES[1:]) / 2.0, 4)

def load_and_match():
    if not CI_CSV.exists():
        raise FileNotFoundError(f"CI CSV not found: {CI_CSV}")
    if not CT_CSV.exists():
        raise FileNotFoundError(f"Circulation-type CSV not found: {CT_CSV}")

    ci = pd.read_csv(CI_CSV, encoding="utf-8-sig", dtype={"time": str})
    required = {"time", "type", "center_lon", "center_lat"}
    missing = required.difference(ci.columns)
    if missing:
        raise ValueError(f"CI CSV missing fields: {sorted(missing)}")

    ci["datetime_bjt"] = pd.to_datetime(
        ci["time"].str.strip().str[:12], format="%Y%m%d%H%M", errors="coerce")
    ci = ci.dropna(
        subset=["datetime_bjt", "type", "center_lon", "center_lat"]).copy()
    ci["type"] = pd.to_numeric(ci["type"], errors="coerce")
    ci = ci.dropna(subset=["type"])
    ci["type"] = ci["type"].astype(int)

    ci = ci[
        ci["datetime_bjt"].dt.year.isin(YEARS)
        & ci["datetime_bjt"].dt.month.isin(JJA_MONTHS)
        & ci["type"].isin(TYPE_INFO)
        & ci["center_lon"].between(LON_MIN, LON_MAX, inclusive="both")
        & ci["center_lat"].between(LAT_MIN, LAT_MAX, inclusive="both")
    ].copy()
    n_before = len(ci)
    ci = ci[ci["datetime_bjt"].dt.minute == 0].copy()
    print(f"Hourly filter (minute=00): {n_before:,} -> {len(ci):,}")

    ci["hour"] = ci["datetime_bjt"].dt.hour.astype(float)
    ci["date"] = (ci["datetime_bjt"] - pd.Timedelta(hours=8)).dt.normalize()

    ct = pd.read_csv(CT_CSV, encoding="utf-8-sig")
    if not {"date", "circulation_type"}.issubset(ct.columns):
        raise ValueError("Circulation-type CSV must contain the date and circulation_type fields")
    ct["date"] = pd.to_datetime(ct["date"], errors="coerce").dt.normalize()
    ct["circulation_type"] = pd.to_numeric(
        ct["circulation_type"], errors="coerce")
    ct = ct.dropna(subset=["date", "circulation_type"]).copy()
    ct["circulation_type"] = ct["circulation_type"].astype(int)
    ct = ct[
        ct["date"].dt.year.isin(YEARS)
        & ct["date"].dt.month.isin(JJA_MONTHS)
    ].drop_duplicates("date")

    matched = ci.merge(ct, on="date", how="inner", validate="many_to_one")
    if matched.empty:
        raise ValueError("No records after matching CI and circulation-type dates")
    return matched, ct

def calculate_stats(matched, ct):
    ct_types = sorted(ct["circulation_type"].unique())
    n_days_by_ct = {
        circulation_type: int((ct["circulation_type"] == circulation_type).sum())
        for circulation_type in ct_types
    }

    rows = []
    for circulation_type in ct_types:
        for ci_type, (ci_label, _) in TYPE_INFO.items():
            sub = matched[
                (matched["circulation_type"] == circulation_type)
                & (matched["type"] == ci_type)
            ]
            hist, _, _ = np.histogram2d(
                sub["hour"].to_numpy(dtype=float),
                sub["center_lat"].to_numpy(dtype=float),
                bins=[LST_EDGES, LAT_EDGES],
            )
            n_days = n_days_by_ct[circulation_type]
            for i, hour_center in enumerate(LST_CENTERS):
                for j, lat_center in enumerate(LAT_CENTERS):
                    count = int(hist[i, j])
                    rows.append({
                        "circulation_type": circulation_type,
                        "ci_type": ci_type,
                        "ci_label": ci_label,
                        "hour": hour_center,
                        "lat": lat_center,
                        "count": count,
                        "ct_days": n_days,
                        "count_per_day": count / n_days,
                    })

    stats = pd.DataFrame(rows)
    total = stats.groupby(["ci_label", "circulation_type"])["count"].sum()
    print("CI totals per (CI type, circulation type) (sum over latitude x hour):")
    print(total.to_string())
    return stats

def _grid(d, value="count_per_day"):
    hour_col = "hour" if "hour" in d.columns else "lst_hour"
    return d.pivot(index="lat", columns=hour_col,
                   values=value).reindex(
        index=LAT_CENTERS, columns=LST_CENTERS).to_numpy(dtype=float)

def plot_stats(stats, out_png, hour_label="Time (LST)",
               diurnal_stats=None):

    ct_types = sorted(stats["circulation_type"].unique())
    if diurnal_stats is None:
        diurnal_path = DATA_DIR / "ci_diurnal_by_circulation_hourly.csv"
        diurnal_stats = pd.read_csv(diurnal_path, encoding="utf-8-sig")

    combined = stats.groupby(
        ["circulation_type", "hour", "lat", "ct_days"], as_index=False
    )["count"].sum()
    combined["count_per_day"] = combined["count"] / combined["ct_days"]
    vmax = max(float(combined["count_per_day"].max()), 1e-9)
    radial_max = float(diurnal_stats["count"].max()) * 1.15

    fig = plt.figure(figsize=(14.0, 10.2))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.05],
                          hspace=0.34, wspace=0.24)
    heat_axes = []
    pcm = None

    for col, circulation_type in enumerate(ct_types):
        d = combined[combined["circulation_type"] == circulation_type]
        n_days = int(d["ct_days"].iloc[0])
        grid = _grid(d)
        ax = fig.add_subplot(gs[0, col])
        heat_axes.append(ax)
        pcm = ax.pcolormesh(LST_EDGES, LAT_EDGES, grid, cmap="viridis",
                            vmin=0.0, vmax=vmax, shading="flat")

        tick_hours = np.arange(0, 24, 3)
        ax.set_xticks(tick_hours + 0.5)
        ax.set_xticklabels([f"{h:02d}" for h in tick_hours])
        ax.set_xlim(0, 24)
        ax.set_ylim(LAT_MIN, LAT_MAX)
        ax.set_yticks(range(30, 41, 2))
        ax.tick_params(axis="both", labelsize=13)
        ax.set_xlabel(hour_label, fontsize=15)
        if col == 0:
            ax.set_ylabel("Latitude (°N)", fontsize=15)
        else:
            ax.tick_params(labelleft=False)
        ax.set_title(f"P{circulation_type} ({n_days} days)",
                     fontsize=15, pad=10)
        ax.text(0.0, 1.02, f"({chr(97 + col)})", transform=ax.transAxes,
                va="bottom", ha="left", fontsize=17)

        polar = fig.add_subplot(gs[1, col], projection="polar")
        ct_diurnal = diurnal_stats[
            diurnal_stats["circulation_type"] == circulation_type]
        polar.set_theta_zero_location("N")
        polar.set_theta_direction(-1)
        polar.set_ylim(0, radial_max)
        for ci_type, (label, color) in TYPE_INFO.items():
            curve = ct_diurnal[ct_diurnal["ci_type"] == ci_type].sort_values(
                "hour_bjt")
            values = curve["count"].to_numpy(dtype=float)
            theta = np.deg2rad(np.arange(24) * 15.0)
            polar.plot(np.append(theta, theta[0]), np.append(values, values[0]),
                       color=color, linewidth=2.0, label=label)
            polar.fill(np.append(theta, theta[0]), np.append(values, values[0]),
                       color=color, alpha=0.10)
            peak = int(np.argmax(values))
            polar.plot([theta[peak], theta[peak]], [0, values[peak]],
                       color=color, linewidth=2.5, alpha=0.85)
            polar.scatter(theta[peak], values[peak], color=color, s=40,
                          zorder=5, edgecolors="black", linewidth=0.6)

        polar.set_xticks(np.deg2rad(tick_hours * 15.0))
        polar.set_xticklabels([f"{h:02d}" for h in tick_hours], fontsize=11)
        minor_hours = [h for h in range(24) if h % 3]
        polar.set_xticks(np.deg2rad(np.array(minor_hours) * 15.0), minor=True)
        polar.set_xticklabels([], minor=True)
        polar.grid(axis="x", which="major", color="black", linewidth=1.0)
        polar.grid(axis="x", which="minor", linestyle="--", color="lightgray",
                   linewidth=0.6, alpha=0.5)
        polar.grid(axis="y", color="lightgray", linewidth=0.8, alpha=0.8)
        polar.set_rlabel_position(45)
        polar.tick_params(axis="y", labelsize=10)
        polar.set_xlabel(hour_label, fontsize=12, labelpad=10)
        if col == 0:
            polar.set_ylabel("Frequency", fontsize=14, color="gray", labelpad=30)
        polar.text(0.02, 1.12, f"({chr(99 + col)})",
                   transform=polar.transAxes, va="top", ha="left", fontsize=17)

    cax = fig.add_axes([0.915, 0.585, 0.018, 0.35])
    cbar = fig.colorbar(pcm, cax=cax)
    cbar.set_label("Frequency (day$^{-1}$)", fontsize=15)
    cbar.ax.tick_params(labelsize=12)
    handles = [plt.Line2D([0], [0], color=TYPE_INFO[k][1], linewidth=2.2,
                          label=TYPE_INFO[k][0]) for k in (1, 0)]
    fig.legend(handles=handles, loc="lower center", ncol=2,
               frameon=False, fontsize=12)
    fig.subplots_adjust(bottom=0.09, top=0.94, left=0.08, right=0.88)
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)

def main():
    parser = argparse.ArgumentParser(
        description="22. Latitude-BJT diurnal cycle of hourly CI daily frequency")
    parser.add_argument("--plot-only", action="store_true",
                        help="Redraw from the statistics CSV without recomputing")
    args = parser.parse_args()

    out_csv = DATA_DIR / "ci_lat_bjt_diurnal_hourly.csv"
    out_png = IMG_DIR / "fig03_lat_bjt_diurnal_hourly.png"
    hour_label = "Time (LST)"
    print("Time axis: BJT from file name; samples: hourly only (minute=00)")

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    IMG_DIR.mkdir(parents=True, exist_ok=True)
    print("=" * 80)
    print("22. Latitude-BJT diurnal cycle of hourly CI daily frequency (by circulation type)")
    print("Domain: JJA 2018-2023, 110-120E / 30-40N")
    print("=" * 80)

    if args.plot_only:
        if not out_csv.exists():
            raise FileNotFoundError(f"Statistics CSV not found: {out_csv}")
        stats = pd.read_csv(out_csv, encoding="utf-8-sig")
        plot_stats(stats, out_png=out_png, hour_label=hour_label)
        print(f"Redrawn: {out_png}")
        return

    matched, ct = load_and_match()
    print(f"Matched CI count: {len(matched):,}")

    stats = calculate_stats(matched, ct)
    stats.to_csv(out_csv, index=False, encoding="utf-8-sig")
    plot_stats(stats, out_png=out_png, hour_label=hour_label)

    peak = stats.loc[stats.groupby(
        ["ci_label", "circulation_type"])["count_per_day"].idxmax()]
    print("\nPeak daily-frequency cell per (CI type, circulation type) (latitude, hour, day^-1):")
    for _, row in peak.iterrows():
        print(f"  {row['ci_label']:<10s} CT{int(row['circulation_type'])}: "
              f"lat={row['lat']:.2f}, hour={row['hour']:.1f}, "
              f"{row['count_per_day']:.2f}")
    print(f"\nStatistics: {out_csv}")
    print(f"Figure: {out_png}")

if __name__ == "__main__":
    main()
