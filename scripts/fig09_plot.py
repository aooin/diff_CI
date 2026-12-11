#!/usr/bin/env python3

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import mannwhitneyu

ORDER = [(1, "Developing"), (1, "Declining"), (2, "Developing"), (2, "Declining")]
LABELS = ["P1\nDeveloping", "P1\nDeclining", "P2\nDeveloping", "P2\nDeclining"]
COLORS = ["#fe817d", "#d93f2d", "#81b8df", "#2f6fa3"]
C_SENS, C_LAT, C_NA = "#e2a33c", "#4f86b5", "#c9c9c9"

def eadv_degrees(sensible, latent):

    ok = (sensible > 0) & (latent > 0)
    out = np.full(len(sensible), np.nan)
    out[ok] = np.degrees(np.arctan2(latent[ok], sensible[ok]))
    return out

def pick_lagged_values(d, hcf_dir, lag_hours):
    d = d.copy()
    d["t_lag"] = d.time_utc + pd.Timedelta(hours=lag_hours)
    parts = []
    for (year, month), g in d.groupby([d.t_lag.dt.year, d.t_lag.dt.month]):
        path = Path(hcf_dir) / f"hcf_grid_{year:04d}{month:02d}.nc"
        g = g.copy()
        if not path.exists():
            print(f"[warning] missing {path.name}, {len(g)} samples set to missing at this time")
            for var in ["TDEF", "BCLH", "SHDEF_M", "LHDEF_M"]:
                g[var] = np.nan
            parts.append(g)
            continue
        with xr.open_dataset(path) as ds:
            lat_name = "latitude" if "latitude" in ds.coords else "lat"
            lon_name = "longitude" if "longitude" in ds.coords else "lon"
            lat = np.asarray(ds[lat_name].values, float)
            lon = np.asarray(ds[lon_name].values, float)
            lat_order = (np.arange(lat.size - 1, -1, -1) if lat[0] > lat[-1]
                         else np.arange(lat.size))
            lon_order = (np.arange(lon.size - 1, -1, -1) if lon[0] > lon[-1]
                         else np.arange(lon.size))
            times = pd.DatetimeIndex(pd.to_datetime(ds.time.values))
            time_map = {t: i for i, t in enumerate(times)}
            g["ti_lag"] = g.t_lag.map(time_map)
            g["yi"] = np.searchsorted(lat[lat_order], g.hcf_lat.to_numpy(float))
            g["xi"] = np.searchsorted(lon[lon_order], g.hcf_lon.to_numpy(float))
            g["yi"] = g.yi.clip(0, lat.size - 1).astype(int)
            g["xi"] = g.xi.clip(0, lon.size - 1).astype(int)
            hit = g.ti_lag.notna()
            ti = g.loc[hit, "ti_lag"].astype(int).to_numpy()
            yi = g.loc[hit, "yi"].to_numpy()
            xi = g.loc[hit, "xi"].to_numpy()
            for var in ["TDEF", "BCLH", "SHDEF_M", "LHDEF_M"]:
                vals = np.full(len(g), np.nan)
                picked = np.asarray(ds[var].values[ti, lat_order[yi], lon_order[xi]],
                                    float)
                if var in ("SHDEF_M", "LHDEF_M"):
                    picked = picked / 1e6
                vals[hit.to_numpy()] = picked
                g[var] = vals
            n_nohit = int((~hit).sum())
            if n_nohit:
                print(f"[warning] {path.name} has {n_nohit} samples at lag="
                      f"{lag_hours} h have no matching time step, set to missing")
        parts.append(g)
    return pd.concat(parts, ignore_index=True)

def add_terrain_height(d, elevation_file):

    with xr.open_dataset(elevation_file) as ds:
        lat_name = "latitude" if "latitude" in ds.coords else "lat"
        lon_name = "longitude" if "longitude" in ds.coords else "lon"
        z_name = "z" if "z" in ds.data_vars else "elevation"
        point_lat = xr.DataArray(d["center_lat"].to_numpy(float), dims="points")
        point_lon = xr.DataArray(d["center_lon"].to_numpy(float), dims="points")
        terrain = np.asarray(ds[z_name].sel(
            {lat_name: point_lat, lon_name: point_lon}, method="nearest"
        ).to_numpy(), dtype=float).squeeze().reshape(-1)
        units = str(ds[z_name].attrs.get("units", "")).lower()
    if z_name == "z" or "m2" in units or "s-2" in units:
        terrain = terrain / 9.80665
    d = d.copy()
    d["terrain_m"] = terrain
    return d

def load(matched, ct_csv, hcf_dir="", lag_hours=0,
         elevation_file="", terrain_max=None):
    d = pd.read_csv(matched, encoding="utf-8-sig", parse_dates=["time_utc"])
    if elevation_file:
        d = add_terrain_height(d, elevation_file)
        if terrain_max is not None:
            before = len(d)
            d = d[np.isfinite(d["terrain_m"]) &
                  (d["terrain_m"] < terrain_max)].copy()
            print(f"Terrain filter < {terrain_max:g} m: {before:,} -> {len(d):,}")
    if "type_ct" not in d.columns:
        ct = pd.read_csv(ct_csv, encoding="utf-8-sig")
        ct["date"] = pd.to_datetime(ct["date"]).dt.normalize()
        ct["type_ct"] = pd.to_numeric(ct["circulation_type"], errors="coerce")
        d["date"] = d["time_utc"].dt.normalize()
        d = d.merge(ct[["date", "type_ct"]].drop_duplicates("date"),
                    on="date", how="inner", validate="many_to_one")
    d["type_ct"] = pd.to_numeric(d.type_ct, errors="coerce")
    for col in ["SHDEF_M", "LHDEF_M", "TDEF"]:
        d[col] = pd.to_numeric(d[col], errors="coerce")
    d = d[d.type_ct.isin([1, 2])].copy()
    if lag_hours != 0:
        if not hcf_dir:
            raise SystemExit("--hcf-dir is required when --lag-hours is used")
        d = pick_lagged_values(d, hcf_dir, lag_hours)
    d["EADV_M"] = eadv_degrees(d.SHDEF_M.to_numpy(float), d.LHDEF_M.to_numpy(float))
    return d

def draw_box(ax, groups):
    vals = [np.asarray(v, float) for v in groups]
    vals = [v[np.isfinite(v)] for v in vals]
    box = ax.boxplot(vals, positions=np.arange(1, len(vals) + 1), widths=.48,
                     patch_artist=True, showfliers=False,
                     medianprops={"color": "black", "linewidth": 3.0},
                     whiskerprops={"linewidth": 2.2}, capprops={"linewidth": 2.2})
    for patch, color in zip(box["boxes"], COLORS):
        patch.set_facecolor(color)
        patch.set_alpha(.78)
        patch.set_linewidth(2.2)
    rng = np.random.default_rng(20260922)
    for x, v, color in zip(np.arange(1, len(vals) + 1), vals, COLORS):
        ax.scatter(x + rng.uniform(-.13, .13, len(v)), v, s=5, alpha=.10,
                   color=color, edgecolors="none")
        ax.text(x, np.nanmedian(v) + 2.0, f"{np.nanmedian(v):.1f}", ha="center",
                va="bottom", fontsize=21, fontweight="normal", zorder=7,
                bbox=dict(facecolor="white", alpha=.65, edgecolor="none", pad=1.5))
    ax.axhline(45, color="black", linestyle="--", linewidth=1.2, zorder=5)
    p1 = mannwhitneyu(vals[0], vals[1], alternative="two-sided").pvalue
    p2 = mannwhitneyu(vals[2], vals[3], alternative="two-sided").pvalue
    ax.set_xticks(np.arange(1, len(vals) + 1), LABELS, fontsize=22)
    ax.set_ylim(0, 95)
    ax.set_yticks([0, 15, 30, 45, 60, 75, 90])
    ax.set_ylabel("E$_{adv}$ (°)", fontsize=24)
    ax.tick_params(axis="y", labelsize=22)
    ax.grid(axis="y", alpha=.28)
    return p1, p2

def draw_bars(ax, stats):
    y = np.arange(len(stats))[::-1]
    left = np.zeros(len(stats))
    for key, color, name in [("share_sensible", C_SENS, "Sensible-heat limited"),
                             ("share_latent", C_LAT, "Latent-heat limited"),
                             ("share_na", C_NA, "Not applicable (no deficit)")]:
        vals = np.array([s[key] for s in stats])
        ax.barh(y, vals, left=left, height=.6, color=color, alpha=.85,
                edgecolor="white", linewidth=.8, label=name)
        for yy, v, lf in zip(y, vals, left):
            if v >= 5:
                ax.text(lf + v / 2, yy, f"{v:.0f}%", ha="center", va="center",
                        fontsize=21, fontweight="normal", color="black")
        left = left + vals
    for yy, s in zip(y, stats):
        ax.text(1.012, yy, f"n={s['n_all']:,}", transform=ax.get_yaxis_transform(),
                ha="left", va="center", fontsize=21)
    ax.set_yticks(y, LABELS, fontsize=22)
    ax.set_xlim(0, 100)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xlabel("Fraction of all CI samples (%)", fontsize=24)
    ax.tick_params(axis="x", labelsize=22)
    ax.grid(axis="x", alpha=.25)
    ax.legend(loc="lower center", bbox_to_anchor=(.5, -.30), ncol=3,
              frameon=False, fontsize=21)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--matched", required=True)
    ap.add_argument("--ct", default="")
    ap.add_argument("--hcf-dir", default="",
                    help="Directory of HCF grid NetCDF files (required with --lag-hours)")
    ap.add_argument("--lag-hours", type=int, default=0,
                    help="Hour offset of the sampling time relative to CI time; -1 means 1 h before CI")
    ap.add_argument("--hours", nargs=2, type=float, default=None,
                    metavar=("LO", "HI"),
                    help="Keep only CI samples whose BJT hour (as recorded in the data) falls in [LO, HI)")
    ap.add_argument("--elevation-file", default="",
                    help="Terrain geopotential/elevation file; enables filtering by terrain at the CI centre")
    ap.add_argument("--terrain-max", type=float, default=None,
                    help="Keep only CI samples with terrain height strictly below this value (m)")
    ap.add_argument("--out-csv", required=True)
    ap.add_argument("--out-png", default=str(Path(__file__).resolve().parents[1] / "images" / "fig09_hcf_eadv_ct_ci_groups.png"))
    args = ap.parse_args()

    d = load(args.matched, args.ct, args.hcf_dir, args.lag_hours,
             args.elevation_file, args.terrain_max)
    if args.hours:
        lo, hi = args.hours
        bjt = pd.to_datetime(d.bjt)
        hh = bjt.dt.hour + bjt.dt.minute / 60.0
        keep = ((hh >= lo) & (hh < hi)).to_numpy()
        d = d[keep].copy()
        print(f"BJT window [{lo:g}, {hi:g}) h: kept {len(d)} records, "
              f"time range {pd.to_datetime(d.bjt).min()} ~ {pd.to_datetime(d.bjt).max()}")
    when = "CI time" if args.lag_hours == 0 else f"{abs(args.lag_hours)} h before CI"
    print(f"Input: {args.matched}\nmatched samples {len(d)} | sampling time: {when}")
    print("BJT hour range:", int(pd.to_datetime(d.bjt).dt.hour.min()), "-",
          int(pd.to_datetime(d.bjt).dt.hour.max()))

    stats = []
    for (ct, name), label in zip(ORDER, LABELS):
        sub = d[(d.type_ct == ct) & (d.type_name == name)]
        eadv = sub.EADV_M.to_numpy(float)
        ok = np.isfinite(eadv)
        stats.append({
            "label": label.replace("\n", " "),
            "n_all": len(sub),
            "n_eadv": int(ok.sum()),
            "n_sensible": int((eadv[ok] < 45).sum()),
            "n_latent": int((eadv[ok] > 45).sum()),
            "pct_sensible": 100.0 * (eadv[ok] < 45).mean(),
            "pct_latent": 100.0 * (eadv[ok] > 45).mean(),
            "pct_na": 100.0 * (~ok).mean(),
            "share_sensible": 100.0 * (eadv[ok] < 45).sum() / len(sub),
            "share_latent": 100.0 * (eadv[ok] > 45).sum() / len(sub),
            "share_na": 100.0 * (~ok).sum() / len(sub),
            "eadv_mean": float(np.nanmean(eadv)),
            "eadv_median": float(np.nanmedian(eadv)),
            "eadv_p25": float(np.nanpercentile(eadv, 25)),
            "eadv_p75": float(np.nanpercentile(eadv, 75)),
            "pct_tdef_zero": 100.0 * (sub.TDEF.to_numpy(float) == 0).mean(),
        })
        s = stats[-1]
        print(f"{s['label']}: n_all={s['n_all']} n_EADV={s['n_eadv']} "
              f"median={s['eadv_median']:.1f}° mean={s['eadv_mean']:.1f}° | "
              f"share of all samples: sensible-dominated={s['share_sensible']:.1f}% "
              f"latent-dominated={s['share_latent']:.1f}% not applicable={s['share_na']:.1f}% | "
              f"share of defined samples: sensible={s['pct_sensible']:.1f}% "
              f"latent={s['pct_latent']:.1f}% | TDEF==0 {s['pct_tdef_zero']:.1f}%")

    fig, axes = plt.subplots(1, 2, figsize=(23.0, 8.1), constrained_layout=True,
                             gridspec_kw={"width_ratios": [1.0, 1.0]})
    groups = [d.loc[(d.type_ct == ct) & (d.type_name == name), "EADV_M"].dropna()
              for ct, name in ORDER]
    p1, p2 = draw_box(axes[0], groups)
    draw_bars(axes[1], stats)
    for ax, label in [(axes[0], "(a)"), (axes[1], "(b)")]:
        ax.text(-.02, 1.01, label, transform=ax.transAxes, ha="left",
                va="bottom", fontsize=26, fontweight="normal")
    fig.savefig(args.out_png, dpi=220, bbox_inches="tight")
    plt.close(fig)

    out = pd.DataFrame(stats)
    out.insert(0, "source", Path(args.matched).name)
    out.insert(1, "lag_hours", args.lag_hours)
    out.to_csv(args.out_csv, index=False, encoding="utf-8-sig")
    print("CT1 Dev-Dec p =", p1, " CT2 Dev-Dec p =", p2)
    print("Summary table:", args.out_csv)
    print("Figure:", args.out_png)

if __name__ == "__main__":
    main()
