#!/usr/bin/env python

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import pearsonr

_SCRIPTS = Path(__file__).parent

RADAR = [("ET", "ET (km)"), ("VIL", "VIL (kg m$^{-2}$)"), ("CRmax", "CRmax (dBZ)")]
ENV = [("CAPE", "CAPE"), ("CIN", "CIN"), ("PW", "PW"),
       ("K_index", "K-index"), ("Shear", r"Shear$_{1000-500}$"),
       ("PBL", "PBL"), ("LCL", "LCL"), ("LCLd", "LCLd")]
GROUPS = [(1, 0, "P1 - Declining"), (1, 1, "P1 - Developing"),
          (2, 0, "P2 - Declining"), (2, 1, "P2 - Developing")]
MIN_PER_DAY, N_BOOT, CI_LEVEL, SEED, MIN_DAYS_DAY = 3, 500, 0.95, 42, 60
SHEAR_SOURCE_COL = "Shear1000-500"
SHEAR_LABEL = r"Shear$_{1000-500}$"

def _rho(x, y):
    r = pearsonr(x, y)
    value = getattr(r, "statistic", None)
    return float(value if value is not None else r[0])

def to_day_table(sub):
    g = sub.groupby("day")
    out = pd.DataFrame({"n_ci": g.size(), "ET": g["ET"].mean(),
                        "VIL": g["VIL"].mean(), "CRmax": g["CRmax"].mean()})
    for variable, _ in ENV:
        out[variable] = g[variable].first()
    out = out.reset_index()
    return out[out["n_ci"] >= MIN_PER_DAY].reset_index(drop=True)

def make_boot(day_series, seed):
    code = pd.factorize(day_series)[0]
    n_day = int(code.max()) + 1
    members = [np.flatnonzero(code == k) for k in range(n_day)]
    rng = np.random.RandomState(seed)
    return [np.concatenate([members[p] for p in rng.randint(0, n_day, n_day)]) for _ in range(N_BOOT)]

def correlate(table, boot, tag, min_n):
    alpha = (1.0 - CI_LEVEL) / 2.0
    rows = []
    for radar_variable, _ in RADAR:
        x = pd.to_numeric(table[radar_variable], errors="coerce").to_numpy(float)
        for env_variable, _ in ENV:
            y = pd.to_numeric(table[env_variable], errors="coerce").to_numpy(float)
            valid = np.isfinite(x) & np.isfinite(y)
            n = int(valid.sum())
            if n < min_n:
                continue
            rho = _rho(x[valid], y[valid])
            stats = []
            for idx in boot:
                selected = idx[valid[idx]]
                if selected.size < min_n or np.unique(x[selected]).size < 3:
                    continue
                value = _rho(x[selected], y[selected])
                if np.isfinite(value):
                    stats.append(value)
            if len(stats) < 20:
                continue
            lo, hi = np.percentile(stats, [alpha * 100, (1 - alpha) * 100])
            rows.append({"level": tag, "radar": radar_variable, "env": env_variable,
                         "n": n, "rho": rho, "ci_lo": lo, "ci_hi": hi,
                         "significant": bool(lo > 0 or hi < 0)})
    return rows

BASE_DIR = _SCRIPTS.parent
DATA_DIR = BASE_DIR / "data"
IMG_DIR = BASE_DIR / "images"
JOIN_CSV = DATA_DIR / "radar_env_daily_joined.csv"
DAILY_CSV = DATA_DIR / "env_daily_by_circulation.csv"
OUT_PNG = IMG_DIR / "figS04_radar_env_deseason_pearson_shear1000_500.png"
OUT_CSV = DATA_DIR / "radar_env_deseason_pearson_shear1000_500.csv"

HALF_WINDOW = 20
RADAR_COLS = [v for v, _ in RADAR]
ENV_COLS = [v for v, _ in ENV]
LEVELS = [("raw", "Raw (daily mean)"),
          ("deseason", "Deseasonalised")]

def deseason(doy, val, half=HALF_WINDOW):
    v = np.asarray(val, dtype=float)
    lo, hi = int(doy.min()), int(doy.max())
    grid = np.arange(lo, hi + 1)
    cyc = np.empty(grid.size, dtype=float)
    for k, d in enumerate(grid):
        sel = np.abs(doy - d) <= half
        vs = v[sel]
        cyc[k] = np.nanmean(vs) if np.isfinite(vs).any() else np.nan
    return v - cyc[doy - lo]

def plot_deseason(res, out_png=OUT_PNG,
                  colorbar_label=r"Spearman rank correlation coefficient"):

    data = res[res["level"] == "deseason"]
    n_radar, n_env = len(RADAR), len(ENV)
    fig, axes = plt.subplots(2, 2, figsize=(14.6, 10.2))
    fig.subplots_adjust(left=0.09, right=0.975, top=0.94, bottom=0.19,
                        wspace=0.25, hspace=0.82)

    finite = np.abs(data["rho"].to_numpy(float))
    vmax = float(np.nanmax(finite))
    vmax = min(0.70, max(0.20, np.ceil(vmax * 20) / 20))
    im = None

    for panel, (ax, (ct, ci_type, label)) in enumerate(
            zip(axes.flat, GROUPS)):
        sub = data[(data["circulation_type"] == ct)
                   & (data["ci_type"] == ci_type)]
        mat = np.full((n_radar, n_env), np.nan)
        sig = np.zeros((n_radar, n_env), bool)
        for a, (rv, _) in enumerate(RADAR):
            for b, (ev, _) in enumerate(ENV):
                row = sub[(sub["radar"] == rv) & (sub["env"] == ev)]
                if len(row) and np.isfinite(row["rho"].iloc[0]):
                    mat[a, b] = row["rho"].iloc[0]
                    sig[a, b] = bool(row["significant"].iloc[0])

        im = ax.imshow(mat, cmap="RdBu_r", vmin=-vmax, vmax=vmax,
                       aspect="auto")
        ax.text(-0.08, 1.06, f"({chr(97 + panel)})", transform=ax.transAxes,
                ha="left", va="bottom", fontsize=17, fontweight="normal")
        for a in range(n_radar):
            for b in range(n_env):
                if not np.isfinite(mat[a, b]):
                    ax.text(b, a, "n/a", ha="center", va="center",
                            fontsize=13, color="#888888")
                    continue
                txt = f"{mat[a, b]:.2f}" + ("*" if sig[a, b] else "")
                ax.text(b, a, txt, ha="center", va="center", fontsize=14,
                        color=("white" if abs(mat[a, b]) > 0.58 * vmax
                               else "black"))

        ax.set_xticks(range(n_env))
        ax.set_xticklabels([lab for _, lab in ENV], fontsize=16,
                           rotation=38, ha="right", rotation_mode="anchor")
        ax.set_yticks(range(n_radar))
        ax.set_yticklabels([var for var, _ in RADAR], fontsize=18)
        ax.set_title(label, fontsize=17, pad=10)
        ax.tick_params(axis="both", length=0, labelsize=16)
        for sp in ax.spines.values():
            sp.set_visible(False)

    cax = fig.add_axes([0.35, 0.075, 0.30, 0.018])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal")
    cb.set_label(colorbar_label, fontsize=17, labelpad=7)
    cb.ax.tick_params(labelsize=16)
    cb.outline.set_visible(False)
    fig.savefig(out_png, dpi=300)
    plt.close(fig)

def _pearson(x, y):

    r = pearsonr(x, y)
    val = getattr(r, "statistic", None)
    return float(val if val is not None else r[0])

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", choices=["spearman", "pearson"],
                        default="pearson")
    args = parser.parse_args()

    if args.method == "pearson":
        global _rho
        _rho = _pearson
        out_png = OUT_PNG
        out_csv = OUT_CSV
        colorbar_label = "Pearson correlation coefficient"
    else:
        out_png = OUT_PNG
        out_csv = OUT_CSV
        colorbar_label = "Spearman rank correlation coefficient"

    if not JOIN_CSV.exists():
        raise FileNotFoundError(
            f"Missing input file: {JOIN_CSV}. LCLd must be recomputed as PBL-LCL; "
            "redrawing from the old LCL results in the existing CSV is not allowed.")

    df = pd.read_csv(JOIN_CSV, encoding="utf-8-sig")
    df["day"] = pd.to_datetime(df["day"])

    env_full = pd.read_csv(DAILY_CSV, encoding="utf-8-sig")
    env_full = env_full.rename(
        columns={"K-index": "K_index", SHEAR_SOURCE_COL: "Shear"})
    if not {"PBL", "LCL"}.issubset(env_full.columns):
        raise KeyError("The environment table lacks PBL or LCL; cannot compute LCLd=PBL-LCL")
    env_full["LCLd"] = (pd.to_numeric(env_full["PBL"], errors="coerce")
                        - pd.to_numeric(env_full["LCL"], errors="coerce"))
    env_full["day"] = pd.to_datetime(
        env_full["date"], errors="coerce").dt.normalize()
    env_daily = (env_full[["day"] + ENV_COLS].dropna(subset=["day"])
                 .drop_duplicates("day").sort_values("day")
                 .reset_index(drop=True))
    env_doy = env_daily["day"].dt.dayofyear.to_numpy()
    for v in ENV_COLS:
        env_daily[v + "_a"] = deseason(env_doy, env_daily[v].to_numpy(float))
    env_anom = env_daily[["day"] + [v + "_a" for v in ENV_COLS]].rename(
        columns={v + "_a": v for v in ENV_COLS})
    df = df.drop(columns=[v for v in ENV_COLS if v in df.columns]).merge(
        env_daily[["day"] + ENV_COLS], on="day", how="left")
    print(f"[env] seasonal cycle estimated from {len(env_daily)} days; "
          f"DOY {env_doy.min()}-{env_doy.max()}, half-window {HALF_WINDOW} days")

    rows = []
    for ct, ci_type, label in GROUPS:
        sub = df[(df["ct"] == ct) & (df["type"] == ci_type)]
        day_tab = to_day_table(sub)
        if len(day_tab) < MIN_DAYS_DAY:
            print(f"[skip] {label}: only {len(day_tab)} days")
            continue

        boot = make_boot(day_tab["day"], SEED + 10 * ct + ci_type)
        rec_raw = correlate(day_tab, boot, "raw", MIN_DAYS_DAY)

        tab = day_tab.copy()
        doy = tab["day"].dt.dayofyear.to_numpy()
        for v in RADAR_COLS:
            tab[v] = deseason(doy, tab[v].to_numpy(float))
        tab = tab.drop(columns=ENV_COLS).merge(env_anom, on="day", how="left")
        boot = make_boot(tab["day"], SEED + 5000 + 10 * ct + ci_type)
        rec_des = correlate(tab, boot, "deseason", MIN_DAYS_DAY)

        for r in rec_raw + rec_des:
            r["circulation_type"] = ct
            r["ci_type"] = ci_type
            r["group"] = label
            r["n_days"] = len(day_tab)
        rows.extend(rec_raw + rec_des)
        print(f"     {label:18s} {len(day_tab):3d} days  "
              f"raw {len(rec_raw)} pairs / deseasonalized {len(rec_des)} pairs")

    res = pd.DataFrame(rows)
    if res.empty:
        raise RuntimeError("No correlations were computed")
    res = res[["group", "circulation_type", "ci_type", "level", "radar", "env",
               "n", "n_days", "rho", "ci_lo", "ci_hi", "significant"]]
    res.to_csv(out_csv, index=False, encoding="utf-8-sig")
    print("     written:", out_csv, f"({len(res)} rows)")

    wide = res.pivot_table(index=["group", "radar", "env"], columns="level",
                           values="rho").reset_index()
    wide["abs_raw"] = wide["raw"].abs()
    wide = wide.sort_values("abs_raw", ascending=False).drop(columns="abs_raw")
    print("\nTop 15 strongest raw correlations (raw -> deseason):")
    print(wide.head(15).round(2).to_string(index=False))

    plot_deseason(res, out_png=out_png, colorbar_label=colorbar_label)
    print("     written:", out_png)

if __name__ == "__main__":
    main()
