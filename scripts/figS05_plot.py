#!/usr/bin/env python
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
from scipy.stats import pearsonr

COLORS = {1: "#b2182b", 2: "#2166ac"}

def coord_names(ds):
    t = next(name for name in ds.coords
             if np.issubdtype(ds[name].dtype, np.datetime64))
    lat = "latitude" if "latitude" in ds.coords else "lat"
    lon = "longitude" if "longitude" in ds.coords else "lon"
    return t, lat, lon

def sample_field(data, directory, var_name, value_name, factor, monthly=False):
    values = np.full(len(data), np.nan, dtype=float)
    periods = data.groupby([data["t_obs"].dt.year, data["t_obs"].dt.month]) if monthly else data.groupby(data["t_obs"].dt.year)
    for period, group in periods:
        if monthly:
            year, month = period
            path = Path(directory) / f"era5_{year}_{month:02d}.nc"
        else:
            year = period
            path = Path(directory) / f"{year}_5-9.nc"
        with xr.open_dataset(path) as ds:
            tdim, latdim, londim = coord_names(ds)
            times = pd.DatetimeIndex(pd.to_datetime(ds[tdim].values))
            time_index = {pd.Timestamp(t): i for i, t in enumerate(times)}
            lat = np.asarray(ds[latdim].values, float)
            lon = np.asarray(ds[londim].values, float)
            var = ds[var_name]
            field = np.asarray(var.values, dtype=float)
            grouped = group.groupby("t_obs", sort=True)
            for timestamp, rows in grouped:
                ti = time_index.get(pd.Timestamp(timestamp))
                if ti is None:
                    continue
                iy = np.abs(lat - rows.hcf_lat.to_numpy(float)[:, None]).argmin(axis=1)
                ix = np.abs(lon - rows.hcf_lon.to_numpy(float)[:, None]).argmin(axis=1)
                values[rows.row_id.to_numpy(int)] = field[ti, iy, ix] * factor
        print(f"{value_name} {year}: sampled {len(group):,} CI records", flush=True)
    data[value_name] = values

def load_samples(args):
    data = pd.read_csv(args.matched, encoding="utf-8-sig", parse_dates=["time_utc"])
    data["type_ct"] = pd.to_numeric(data["type_ct"], errors="coerce")
    data = data[data.type_ct.isin([1, 2])].copy()
    data["time_utc"] = pd.to_datetime(data.time_utc, utc=True).dt.tz_localize(None)
    data["t_obs"] = data.time_utc - pd.Timedelta(hours=1)
    data = data.dropna(subset=["hcf_lat", "hcf_lon"]).reset_index(drop=True)
    data["row_id"] = np.arange(len(data))

    paired = pd.read_csv(args.sh_pbl, encoding="utf-8-sig", parse_dates=["time_utc"])
    paired["time_utc"] = pd.to_datetime(paired.time_utc).dt.tz_localize(None)
    keys = ["time_utc", "type_ct", "type_name", "hcf_lon", "hcf_lat"]
    data = data.merge(paired[keys + ["SH", "PBL"]], on=keys, how="left")

    sample_field(data, args.lh_dir, "slhf", "LH", -1.0 / 3600.0)
    sample_field(data, args.lcl_dir, "cbh", "LCL", 1.0)
    data = data.dropna(subset=["SH", "PBL", "LH", "LCL"])
    sh_flux = data["SH"] * 1e6 / 3600.0
    upward = (sh_flux > 0) & (data["LH"] > 0)
    total_flux = sh_flux + data["LH"]
    data["EF"] = np.where(upward & (total_flux > 0), data["LH"] / total_flux, np.nan)
    return data

def plot(data, out_png):
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 10), constrained_layout=True)
    specifications = [("SH", "PBL", "SH (10$^{6}$ J m$^{-2}$)", "PBL (m)"),
                      ("LH", "LCL", "LH (W m$^{-2}$)", "LCL (m)")]
    stages = [("Developing", "Developing"), ("Declining", "Declining")]
    panel = 0
    for row, (stage, _) in enumerate(stages):
        for col, (xvar, yvar, xlabel, ylabel) in enumerate(specifications):
            ax = axes[row, col]
            stage_data = data[data.type_name == stage]
            for ct in (1, 2):
                sample = stage_data.loc[stage_data.type_ct == ct, [xvar, yvar]].dropna()
                ax.scatter(sample[xvar], sample[yvar], s=9, alpha=.18,
                           color=COLORS[ct], edgecolors="none", rasterized=True,
                           label=f"P{ct}")
                slope, intercept = np.polyfit(sample[xvar], sample[yvar], 1)
                x_fit = np.linspace(sample[xvar].min(), sample[xvar].max(), 200)
                ax.plot(x_fit, slope * x_fit + intercept, color=COLORS[ct],
                        linewidth=2.4, zorder=5)
            ax.set_xlabel(xlabel, fontsize=16)
            ax.set_ylabel(ylabel, fontsize=16)
            ax.tick_params(labelsize=13)
            ax.grid(alpha=.22)
            ax.legend(frameon=False, fontsize=13, loc="best")
            ax.text(.01, 1.02, f"({chr(97 + panel)}) {stage}", transform=ax.transAxes,
                    ha="left", va="bottom", fontsize=16)
            panel += 1
    out_png = Path(out_png)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=240, bbox_inches="tight")
    fig.savefig(out_png.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)

def plot_ef_lcl(data, out_png):
    data = data.dropna(subset=["EF", "LCL"])
    fig, ax = plt.subplots(figsize=(7.2, 5.8), constrained_layout=True)
    stats_text = []
    for ct in (1, 2):
        sample = data.loc[data.type_ct == ct, ["EF", "LCL"]].dropna()
        ax.scatter(sample.EF, sample.LCL, s=9, alpha=.18,
                   color=COLORS[ct], edgecolors="none", rasterized=True,
                   label=f"P{ct}")
        slope, intercept = np.polyfit(sample.EF, sample.LCL, 1)
        x_fit = np.linspace(sample.EF.min(), sample.EF.max(), 200)
        ax.plot(x_fit, slope * x_fit + intercept, color=COLORS[ct], linewidth=2.4)
        r, p = pearsonr(sample.EF, sample.LCL)
        p_text = "< 0.001" if p < .001 else f"= {p:.3f}"
        stats_text.append(f"P{ct}: r = {r:.2f}; p {p_text}; n = {len(sample):,}")
    ax.set_xlabel("Evaporative fraction (EF)", fontsize=16)
    ax.set_ylabel("LCL (m)", fontsize=16)
    ax.tick_params(labelsize=13)
    ax.grid(alpha=.22)
    ax.legend(frameon=False, fontsize=13, loc="lower right")
    ax.text(.03, .97, "\n".join(stats_text), transform=ax.transAxes,
            ha="left", va="top", fontsize=9,
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": .82})
    out_png = Path(out_png)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=240, bbox_inches="tight")
    fig.savefig(out_png.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)

def plot_combined_flux_ef(data, out_png, pw_dir):
    data = data.copy()
    if "PW" not in data.columns:
        data["time_utc"] = pd.to_datetime(data["time_utc"]).dt.tz_localize(None)
        data["t_obs"] = data["time_utc"] - pd.Timedelta(hours=1)
        data = data.reset_index(drop=True)
        data["row_id"] = np.arange(len(data))
        sample_field(data, pw_dir, "tcwv", "PW", 1.0, monthly=True)
    data["LH_MJ"] = data["LH"] * 3600.0 / 1e6
    upward = data.dropna(subset=["EF", "LCL"])
    upward["LH_MJ"] = upward["LH"] * 3600.0 / 1e6
    specifications = [
        ("SH", "PBL", "SH (10$^{6}$ J m$^{-2}$)", "PBL (m)", data),
        ("PW", "PBL", "PW (mm)", "PBL (m)", data),
        ("EF", "LCL", "EF", "LCL (m)", upward),
        ("LH_MJ", "LCL", "LH (10$^{6}$ J m$^{-2}$)", "LCL (m)", data),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(26.0, 6.0), constrained_layout=True)
    axes = axes.ravel()
    for panel, (ax, (xvar, yvar, xlabel, ylabel, source)) in enumerate(zip(axes, specifications)):
        stats = []
        for ct in (1, 2):
            sample = source.loc[source.type_ct == ct, [xvar, yvar]].dropna()
            ax.scatter(sample[xvar], sample[yvar], s=7, alpha=.14,
                       color=COLORS[ct], edgecolors="none", rasterized=True)
            if len(sample) < 2:
                stats.append(f"P{ct}: insufficient data")
                continue
            slope, intercept = np.polyfit(sample[xvar], sample[yvar], 1)
            x_fit = np.linspace(sample[xvar].min(), sample[xvar].max(), 200)
            ax.plot(x_fit, slope * x_fit + intercept, color=COLORS[ct], linewidth=3.2)
            r, p = pearsonr(sample[xvar], sample[yvar])
            significance = "*" if p < .05 else ""
            stats.append(f"P{ct}: r = {r:.2f}{significance}")
        ax.set_xlabel(xlabel, fontsize=25)
        ax.set_ylabel(ylabel, fontsize=25)
        ax.tick_params(labelsize=21)
        ax.grid(alpha=.2, linewidth=.8)
        ax.text(.035, .965, "\n".join(stats), transform=ax.transAxes,
                va="top", ha="left", fontsize=21,
                bbox={"facecolor": "white", "edgecolor": "none", "alpha": .82,
                      "boxstyle": "round,pad=0.3"})
        ax.text(.01, 1.02, f"({chr(97 + panel)})", transform=ax.transAxes,
                ha="left", va="bottom", fontsize=25)
    handles = [
        plt.Line2D([], [], color=COLORS[1], marker="o", linestyle="None",
                   markersize=9, label="P1"),
        plt.Line2D([], [], color=COLORS[2], marker="o", linestyle="None",
                   markersize=9, label="P2"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False,
               bbox_to_anchor=(.5, -0.10), fontsize=22)
    out_png = Path(out_png)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=240, bbox_inches="tight")
    fig.savefig(out_png.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)

def plot_pw_pbl(data, pw_dir, out_csv, out_png):
    data = data.copy()
    if "PW" not in data.columns:
        data["time_utc"] = pd.to_datetime(data["time_utc"]).dt.tz_localize(None)
        data["t_obs"] = data["time_utc"] - pd.Timedelta(hours=1)
        data = data.reset_index(drop=True)
        data["row_id"] = np.arange(len(data))
        sample_field(data, pw_dir, "tcwv", "PW", 1.0, monthly=True)
    data = data.dropna(subset=["PW", "PBL", "type_ct"])
    Path(out_csv).parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(out_csv, index=False, encoding="utf-8-sig")

    fig, ax = plt.subplots(figsize=(8.2, 7.0), constrained_layout=True)
    stats = []
    for ct in (1, 2):
        sample = data.loc[data.type_ct == ct, ["PW", "PBL"]].dropna()
        ax.scatter(sample.PW, sample.PBL, s=8, alpha=.14, color=COLORS[ct],
                   edgecolors="none", rasterized=True, label=f"P{ct}")
        slope, intercept = np.polyfit(sample.PW, sample.PBL, 1)
        x_fit = np.linspace(sample.PW.min(), sample.PW.max(), 200)
        ax.plot(x_fit, slope * x_fit + intercept, color=COLORS[ct], linewidth=2.4)
        r, p = pearsonr(sample.PW, sample.PBL)
        significance = "*" if p < .05 else ""
        stats.append(f"P{ct}: r = {r:.2f}{significance}")
    ax.set_xlabel("PW (mm)", fontsize=25)
    ax.set_ylabel("PBL (m)", fontsize=25)
    ax.tick_params(labelsize=21)
    ax.grid(alpha=.2, linewidth=.8)
    ax.legend(frameon=False, fontsize=22, loc="best")
    ax.text(.035, .965, "\n".join(stats), transform=ax.transAxes,
            va="top", ha="left", fontsize=21,
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": .82,
                  "boxstyle": "round,pad=0.3"})
    out_png = Path(out_png)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=240, bbox_inches="tight")
    fig.savefig(out_png.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)

def plot_all_with_correlation(data, out_png):
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.5), constrained_layout=True)
    specifications = [("SH", "PBL", "SH (10$^{6}$ J m$^{-2}$)", "PBL (m)"),
                      ("LH", "LCL", "LH (W m$^{-2}$)", "LCL (m)")]
    for panel, (ax, (xvar, yvar, xlabel, ylabel)) in enumerate(zip(axes, specifications)):
        stats_text = []
        for ct in (1, 2):
            sample = data.loc[data.type_ct == ct, [xvar, yvar]].dropna()
            ax.scatter(sample[xvar], sample[yvar], s=9, alpha=.18,
                       color=COLORS[ct], edgecolors="none", rasterized=True,
                       label=f"P{ct}")
            slope, intercept = np.polyfit(sample[xvar], sample[yvar], 1)
            x_fit = np.linspace(sample[xvar].min(), sample[xvar].max(), 200)
            ax.plot(x_fit, slope * x_fit + intercept, color=COLORS[ct],
                    linewidth=2.4, zorder=5)
            r, p = pearsonr(sample[xvar], sample[yvar])
            p_text = "p < 0.001" if p < .001 else f"p = {p:.3f}"
            stats_text.append(
                f"P{ct}: r = {r:.2f}\n"
                f"p: {p_text.replace('p = ', '').replace('p ', '')}, n = {len(sample):,}"
            )
        ax.set_xlabel(xlabel, fontsize=16)
        ax.set_ylabel(ylabel, fontsize=16)
        ax.tick_params(labelsize=13)
        ax.grid(alpha=.22)
        ax.legend(frameon=False, fontsize=13, loc="lower right")
        ax.text(.03, .97, "\n\n".join(stats_text), transform=ax.transAxes,
                ha="left", va="top", fontsize=11, linespacing=1.15,
                bbox={"facecolor": "white", "edgecolor": "none", "alpha": .82,
                      "boxstyle": "round,pad=0.3"})
        ax.text(.01, 1.02, f"({chr(97 + panel)})", transform=ax.transAxes,
                ha="left", va="bottom", fontsize=16)
    out_png = Path(out_png)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=240, bbox_inches="tight")
    fig.savefig(out_png.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--matched", required=True)
    p.add_argument("--sh-pbl", required=True)
    p.add_argument("--lh-dir", required=True)
    p.add_argument("--lcl-dir", required=True)
    p.add_argument("--out-csv", required=True)
    p.add_argument("--out-png", default=str(Path(__file__).resolve().parents[1] / "images" / "figS05_ci_sh_lh_ef_lcl_scatter.png"))
    p.add_argument("--plot-only", action="store_true")
    p.add_argument("--ef-lcl", action="store_true")
    p.add_argument("--combined-ef", action="store_true")
    p.add_argument("--pw-pbl", action="store_true")
    p.add_argument("--pw-dir", default=str(Path(__file__).resolve().parents[1] / 'data' / 'era5' / 'PW_2D'))
    p.add_argument("--suffix", default="lst12_18")
    args = p.parse_args()
    if args.plot_only or args.ef_lcl or args.combined_ef or args.pw_pbl:
        data = pd.read_csv(args.out_csv, encoding="utf-8-sig")
    else:
        data = load_samples(args)
        Path(args.out_csv).parent.mkdir(parents=True, exist_ok=True)
        data.to_csv(args.out_csv, index=False, encoding="utf-8-sig")
    if args.pw_pbl:
        pw_csv = Path(args.out_csv).with_name(f"ci_pw_pbl_pairs_{args.suffix}_lag1h.csv")
        plot_pw_pbl(data, args.pw_dir, pw_csv, args.out_png)
    elif args.ef_lcl or args.combined_ef:
        sh_flux = data["SH"] * 1e6 / 3600.0
        valid = (sh_flux > 0) & (data["LH"] > 0)
        data = data.copy()
        data["EF"] = np.where(valid, data["LH"] / (data["LH"] + sh_flux), np.nan)
        if args.ef_lcl:
            data = data.loc[valid].copy()
            out_csv = Path(args.out_csv).with_name(f"ci_ef_lcl_upward_pairs_{args.suffix}_lag1h.csv")
            data.to_csv(out_csv, index=False, encoding="utf-8-sig")
            plot_ef_lcl(data, args.out_png)
        else:
            out_csv = Path(args.out_csv).with_name(f"ci_sh_lh_ef_lcl_pairs_{args.suffix}_lag1h.csv")
            data.to_csv(out_csv, index=False, encoding="utf-8-sig")
            plot_combined_flux_ef(data, args.out_png, args.pw_dir)
        print("upward-only samples:", data.loc[data.EF.notna()].groupby("type_ct").size().to_dict())
    else:
        plot_all_with_correlation(data, args.out_png)
    print(data.groupby(["type_ct", "type_name"]).size())

if __name__ == "__main__":
    main()
