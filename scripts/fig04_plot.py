#!/usr/bin/env python

import os
from pathlib import Path

import bz2
import numpy as np
import pandas as pd
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from matplotlib.path import Path as MplPath

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DATA_DIRS = [Path(f"/path/to/radar_data/{y}") for y in range(2018, 2024)]
CI_CSV = Path(os.environ.get(
    "DIFFMFC_CI_CSV",
    "/path/to/radar_data/csv_files/ci_attributes_2018_2023.csv"))
BASE_DIR = Path(os.environ.get(
    "DIFFMFC_OUT", Path(__file__).resolve().parents[1]))
DATA_DIR = BASE_DIR / "data"
IMG_DIR = BASE_DIR / "images"
CT_CSV = DATA_DIR / "circulation_types_jja_2018_2023.csv"
OUT_CSV = DATA_DIR / "violin_features_by_circulation.csv"
OUT_PNG = IMG_DIR / "fig04_violin_features_by_circulation.png"
OUT_PNG_CT_ROWS = IMG_DIR / "fig04_violin_features_by_circulation_ct_rows.png"
FEAT_CACHE = DATA_DIR / "ci_et_cr_vil_features.csv"

NY, NX = 2001, 2101
DATA_LAT_MIN, DATA_LAT_MAX = 20.0, 40.0
DATA_LON_MIN, DATA_LON_MAX = 104.0, 125.0
PRODUCT_SPECS = {"VIL": 100.0, "ET": 10.0}
PRODUCTS = ("ET", "VIL")
CR_MAX_CEILING = 80.0

YEARS = range(2018, 2024)
JJA_MONTHS = [6, 7, 8]
LON_MIN, LON_MAX = 110.0, 120.0
LAT_MIN, LAT_MAX = 30.0, 40.0
TYPE_INFO = {
    1: ("Developing", "#d95f02"),
    0: ("Declining", "#1f78b4"),
}
CT_COLORS = {1: "#1f77b4", 2: "#ff7f0e"}
MEAN_FMT = {"ET": "{:.2f}", "CRmax": "{:.1f}", "VIL": "{:.2f}"}

NUM_WORKERS = 8

def latlon_to_pixel_float(lat, lon):
    y = (DATA_LAT_MAX - lat) / (DATA_LAT_MAX - DATA_LAT_MIN) * (NY - 1)
    x = (lon - DATA_LON_MIN) / (DATA_LON_MAX - DATA_LON_MIN) * (NX - 1)
    return y, x

def read_radar_product(file_path, product):

    with file_path.open("rb") as f:
        raw = f.read()
    try:
        data = np.frombuffer(bz2.decompress(raw), dtype=np.int16)
    except Exception:
        data = np.frombuffer(raw, dtype=np.int16)
    data = data.reshape(NY, NX).astype(np.float32)
    data = data / PRODUCT_SPECS[product]
    data[data < 0] = np.nan
    return data

def parse_ci_file(ci_file):

    try:
        raw_lines = [
            line.strip() for line in ci_file.read_text(encoding="utf-8").splitlines()
        ]
    except Exception:
        return {}
    lines = [line for line in raw_lines if line]
    polygons = {}
    for index in range(0, len(lines), 3):
        if index + 1 >= len(lines):
            break
        header = [item.strip() for item in lines[index].split(",")]
        if not header or not header[0].startswith("CI"):
            continue
        coords_values = [float(item) for item in lines[index + 1].split()]
        if len(coords_values) < 6 or len(coords_values) % 2 != 0:
            continue
        polygons[header[0]] = np.array(
            coords_values, dtype=np.float32).reshape(-1, 2)
    return polygons

def build_polygon_mask(coords_lonlat):
    pixel_points = []
    for lon, lat in coords_lonlat:
        y, x = latlon_to_pixel_float(lat, lon)
        pixel_points.append([x, y])
    polygon = np.array(pixel_points, dtype=np.float32)
    min_x = max(0, int(np.floor(np.min(polygon[:, 0]))))
    max_x = min(NX - 1, int(np.ceil(np.max(polygon[:, 0]))))
    min_y = max(0, int(np.floor(np.min(polygon[:, 1]))))
    max_y = min(NY - 1, int(np.ceil(np.max(polygon[:, 1]))))
    xs = np.arange(min_x, max_x + 1, dtype=np.float32)
    ys = np.arange(min_y, max_y + 1, dtype=np.float32)
    grid_x, grid_y = np.meshgrid(xs, ys)
    grid_points = np.column_stack((grid_x.ravel() + 0.5, grid_y.ravel() + 0.5))
    path = MplPath(polygon)
    mask = path.contains_points(
        grid_points, radius=1e-6).reshape(len(ys), len(xs))
    return (min_y, max_y, min_x, max_x), mask

def find_data_dir(case_id):
    for data_dir in DATA_DIRS:
        if (data_dir / case_id).exists():
            return data_dir
    return None

def process_group(args):

    case_id, time_str, rows = args
    data_dir = find_data_dir(case_id)
    if data_dir is None:
        return []
    polygons = parse_ci_file(
        data_dir / case_id / "Label" / "CI" / f"CI_{case_id}_{time_str}.txt")
    if not polygons:
        return []
    prods = {}
    for prod in PRODUCTS:
        f = data_dir / case_id / "Radar" / prod / f"RADR_{prod}_{time_str}.bin"
        prods[prod] = read_radar_product(f, prod) if f.exists() else None
    out = []
    for ci_id in rows:
        polygon = polygons.get(ci_id)
        if polygon is None:
            continue
        bbox, mask = build_polygon_mask(polygon)
        min_y, max_y, min_x, max_x = bbox
        feat = {"case": case_id, "time_str": time_str, "ci_id": ci_id}
        for prod, data in prods.items():
            if data is None:
                feat[prod] = np.nan
                continue
            v = data[min_y:max_y + 1, min_x:max_x + 1][mask]
            v = v[~np.isnan(v)]
            feat[prod] = float(v.mean()) if len(v) else np.nan
        out.append(feat)
    return out

def load_and_match():
    ci = pd.read_csv(CI_CSV, encoding="utf-8-sig", dtype={"time": str})
    ci["time_str"] = ci["time"].str.strip().str[:12]
    ci["datetime_bjt"] = pd.to_datetime(
        ci["time_str"], format="%Y%m%d%H%M", errors="coerce")
    ci["type"] = pd.to_numeric(ci["type"], errors="coerce")
    ci = ci.dropna(subset=["datetime_bjt", "type", "center_lon", "center_lat"])
    ci["type"] = ci["type"].astype(int)
    ci = ci[
        ci["datetime_bjt"].dt.year.isin(YEARS)
        & ci["datetime_bjt"].dt.month.isin(JJA_MONTHS)
        & ci["type"].isin([0, 1])
        & ci["center_lon"].between(LON_MIN, LON_MAX, inclusive="both")
        & ci["center_lat"].between(LAT_MIN, LAT_MAX, inclusive="both")
    ].copy()

    ci["CRmax"] = pd.to_numeric(ci["dbz_max"], errors="coerce")
    n_bad = int((ci["CRmax"] > CR_MAX_CEILING).sum())
    ci.loc[ci["CRmax"] > CR_MAX_CEILING, "CRmax"] = np.nan
    print(f"CRmax from attribute table dbz_max, removed >{CR_MAX_CEILING:.0f} dBZ outliers: {n_bad} records")
    n_before = len(ci)
    ci = ci[ci["datetime_bjt"].dt.minute == 0]
    print(f"Hourly filter (minute=00): {n_before:,} -> {len(ci):,}")
    ci["date"] = (ci["datetime_bjt"] - pd.Timedelta(hours=8)).dt.normalize()

    ct = pd.read_csv(CT_CSV, encoding="utf-8-sig")
    ct["date"] = pd.to_datetime(ct["date"], errors="coerce").dt.normalize()
    ct["circulation_type"] = pd.to_numeric(
        ct["circulation_type"], errors="coerce")
    ct = ct.dropna(subset=["date", "circulation_type"])
    ct["circulation_type"] = ct["circulation_type"].astype(int)
    ct = ct[ct["date"].dt.year.isin(YEARS)
            & ct["date"].dt.month.isin(JJA_MONTHS)].drop_duplicates("date")

    matched = ci.merge(ct, on="date", how="inner", validate="many_to_one")
    print(f"Matched circulation types: {len(matched):,}")
    return matched

def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    IMG_DIR.mkdir(parents=True, exist_ok=True)
    print("=" * 80)
    print("07. ET/CR/VIL features of hourly CI: circulation type x CI type (violin plot)")
    print("Domain: JJA 2018-2023, 110-120E / 30-40N, hourly CI")
    print("=" * 80)

    matched = load_and_match()

    use_cache = False
    if FEAT_CACHE.exists():
        feat = pd.read_csv(FEAT_CACHE, encoding="utf-8-sig",
                           dtype={"case": str, "time_str": str, "ci_id": str})
        if {"ET", "VIL"}.issubset(feat.columns):
            use_cache = True
            feat = feat[["case", "time_str", "ci_id", "ET", "VIL"]]
            print(f"Reading sample cache: {FEAT_CACHE} ({len(feat):,} records)")
        else:
            print(f"Cache lacks ET/VIL columns, resampling: {FEAT_CACHE}")
    if not use_cache:

        groups = {}
        for case_id, time_str, ci_id in matched[
                ["case", "time_str", "ci_id"]].itertuples(index=False):
            groups.setdefault((case_id, time_str), []).append(ci_id)
        print(f"Unique (case, time) groups: {len(groups):,}")

        tasks = [(case_id, time_str, ids)
                 for (case_id, time_str), ids in groups.items()]
        if NUM_WORKERS > 1 and len(tasks) > 1:
            with ProcessPoolExecutor(max_workers=NUM_WORKERS) as ex:
                feat_rows = [r for res in ex.map(process_group, tasks) for r in res]
        else:
            feat_rows = [r for t in tasks for r in process_group(t)]
        feat = pd.DataFrame(feat_rows)
        feat.to_csv(FEAT_CACHE, index=False, encoding="utf-8-sig")
        print(f"CI sampled successfully: {len(feat):,} / {len(matched):,} (cached {FEAT_CACHE})")

    merged = matched.merge(
        feat, on=["case", "time_str", "ci_id"], how="left", suffixes=("", "_x"))

    stats_rows = []
    for prod, unit in [("ET", "km"), ("CRmax", "dBZ"), ("VIL", "kg/m^2")]:
        for ci_type, (ci_label, _) in TYPE_INFO.items():
            for circulation_type in sorted(merged["circulation_type"].unique()):
                sub = merged[
                    (merged["type"] == ci_type)
                    & (merged["circulation_type"] == circulation_type)]
                v = sub[prod].dropna()
                if len(v) == 0:
                    continue
                stats_rows.append({
                    "feature": prod, "unit": unit,
                    "ci_type": ci_type, "ci_label": ci_label,
                    "circulation_type": int(circulation_type),
                    "n": len(v),
                    "mean": float(v.mean()), "median": float(v.median()),
                    "std": float(v.std()), "q25": float(v.quantile(0.25)),
                    "q75": float(v.quantile(0.75)),
                    "min": float(v.min()), "max": float(v.max()),
                })
    stats = pd.DataFrame(stats_rows)
    stats.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")

    ci_types = list(TYPE_INFO)
    ct_types = sorted(merged["circulation_type"].unique())
    features = [("ET", "ET (km)"), ("CRmax", "CRmax (dBZ)"),
                ("VIL", "VIL (kg/m$^2$)")]
    n_rows, n_cols = len(ci_types), len(features)

    fig, axes = plt.subplots(n_rows, n_cols,
                             figsize=(5.0 * n_cols, 4.8 * n_rows),
                             sharey="col")
    for row, ci_type in enumerate(ci_types):
        ci_label, ci_color = TYPE_INFO[ci_type]
        for col, (prod, ylabel) in enumerate(features):
            ax = axes[row, col]
            arrays, labels = [], []
            for circulation_type in ct_types:
                v = merged.loc[
                    (merged["type"] == ci_type)
                    & (merged["circulation_type"] == circulation_type),
                    prod].dropna()
                arrays.append(v.values)
                labels.append(f"P{circulation_type}")
            parts = ax.violinplot(arrays,
                                  positions=range(1, len(ct_types) + 1),
                                  showmeans=True, showmedians=True, widths=0.7)
            for i, body in enumerate(parts["bodies"]):
                body.set_facecolor(CT_COLORS[ct_types[i]])
                body.set_alpha(0.70)
                body.set_edgecolor("black")
                body.set_linewidth(0.8)
            for key, style in (("cmeans", {"color": "#d62728",
                                           "linestyle": "--"}),
                               ("cmedians", {"color": "black",
                                             "linestyle": "-"})):
                parts[key].set_linewidth(1.1)
                parts[key].set(**style)

            for pos, values in enumerate(arrays, start=1):
                if len(values) == 0:
                    continue
                mean_value = float(np.mean(values))
                side = -1 if pos == 1 else 1
                ax.text(pos + side * 0.34, mean_value,
                        MEAN_FMT[prod].format(mean_value),
                        ha="right" if side < 0 else "left", va="center",
                        fontsize=17, fontweight="normal", color="#d62728",
                        bbox=dict(facecolor="none", edgecolor="none", pad=0),
                        zorder=6)
            ax.set_xticks(range(1, len(ct_types) + 1))
            ax.set_xticklabels(labels, fontsize=18, fontweight="normal")
            ax.set_ylabel(ylabel, fontsize=19, labelpad=32)
            ax.tick_params(axis="y", labelsize=17)
            ax.set_xlim(0.2, len(ct_types) + 0.8)

            if col == 0:
                ax.text(-0.43, 0.5, ci_label, transform=ax.transAxes,
                        rotation=90, va="center", ha="center",
                        fontsize=20, fontweight="normal", color=ci_color,
                        clip_on=False)

            ax.text(0.0, 1.11, f"({chr(97 + row * n_cols + col)})",
                    transform=ax.transAxes, fontsize=21, fontweight="normal",
                    va="bottom", ha="left", clip_on=False)

    legend_handles = [
        plt.Line2D([0], [0], color="#d62728", linestyle="--", linewidth=1.6,
                   label="Mean"),
        plt.Line2D([0], [0], color="black", linestyle="-", linewidth=1.6,
                   label="Median"),
    ]
    fig.legend(handles=legend_handles, loc="lower center", ncol=2,
               frameon=False, fontsize=18)
    fig.tight_layout(rect=[0.075, 0.065, 1, 0.97])
    fig.savefig(OUT_PNG, dpi=400)
    plt.close(fig)

    ci_types_reordered = [0, 1]
    features_ct_rows = [("ET", "ET (km)"), ("VIL", "VIL (kg/m$^2$)"),
                        ("CRmax", "CRmax (dBZ)")]
    fig2, axes2 = plt.subplots(len(ct_types), len(features_ct_rows),
                               figsize=(6.2 * len(features_ct_rows), 4.8 * len(ct_types)),
                               sharey="col")
    for row, circulation_type in enumerate(ct_types):
        for col, (prod, ylabel) in enumerate(features_ct_rows):
            ax = axes2[row, col]
            arrays, labels = [], []
            for ci_type in ci_types_reordered:
                v = merged.loc[
                    (merged["circulation_type"] == circulation_type)
                    & (merged["type"] == ci_type), prod].dropna()
                arrays.append(v.values)
                labels.append(TYPE_INFO[ci_type][0])
            parts = ax.violinplot(arrays, positions=[1, 2], showmeans=True,
                                  showmedians=True, widths=0.7)
            for i, body in enumerate(parts["bodies"]):
                body.set_facecolor(TYPE_INFO[ci_types_reordered[i]][1])
                body.set_alpha(0.70)
                body.set_edgecolor("black")
                body.set_linewidth(0.8)
            for key, style in (("cmeans", {"color": "#d62728",
                                             "linestyle": "--"}),
                               ("cmedians", {"color": "black",
                                               "linestyle": "-"})):
                parts[key].set_linewidth(1.1)
                parts[key].set(**style)
            for pos, values in enumerate(arrays, start=1):
                if len(values) == 0:
                    continue
                mean_value = float(np.mean(values))
                side = -1 if pos == 1 else 1
                ax.text(pos + side * 0.34, mean_value,
                        MEAN_FMT[prod].format(mean_value),
                        ha="right" if side < 0 else "left", va="center",
                        fontsize=17, fontweight="normal", color="#d62728",
                        bbox=dict(facecolor="none", edgecolor="none", pad=0),
                        zorder=6)
            ax.set_xticks([1, 2])
            ax.set_xticklabels(labels, fontsize=18, fontweight="normal")
            ax.set_ylabel(ylabel, fontsize=19, labelpad=32)
            ax.tick_params(axis="y", labelsize=17)
            ax.set_xlim(0.2, 2.8)
            if col == 0:
                ax.text(-0.43, 0.5, f"P{circulation_type}",
                        transform=ax.transAxes, rotation=90,
                        va="center", ha="center", fontsize=20,
                        fontweight="normal", color=CT_COLORS[circulation_type],
                        clip_on=False)
            ax.text(0.0, 1.11, f"({chr(97 + row * len(features_ct_rows) + col)})",
                    transform=ax.transAxes, fontsize=21,
                    fontweight="normal", va="bottom", ha="left",
                    clip_on=False)
    fig2.legend(handles=legend_handles, loc="lower center", ncol=2,
                frameon=False, fontsize=18)
    fig2.tight_layout(rect=[0.075, 0.065, 1, 0.97])
    fig2.savefig(OUT_PNG_CT_ROWS, dpi=400)
    plt.close(fig2)

    print("\nStatistics:")
    print(stats.to_string(index=False))
    print(f"\nStatistics: {OUT_CSV}")
    print(f"Main figure: {OUT_PNG}")
    print(f"CT-row figure: {OUT_PNG_CT_ROWS}")

def load_merged():

    matched = load_and_match()
    if not FEAT_CACHE.exists():
        raise FileNotFoundError(f"Missing ET/VIL sample cache: {FEAT_CACHE}")
    feat = pd.read_csv(FEAT_CACHE, encoding="utf-8-sig",
                       dtype={"case": str, "time_str": str, "ci_id": str})
    feat = feat[["case", "time_str", "ci_id", "ET", "VIL"]]
    return matched.merge(feat, on=["case", "time_str", "ci_id"],
                         how="left", suffixes=("", "_x"))


from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde

OUT_PNG = IMG_DIR / "fig04c_violin_by_circulation.png"
OUT_PNG_APPENDIX = IMG_DIR / "fig04c_p95_ci_appendix.png"
OUT_CSV = DATA_DIR / "violin_p95_ci_by_circulation.csv"

Q_LEVEL = 0.95
N_BOOT = int(os.environ.get("QDIFF_NBOOT", "500"))
CI_LEVEL = 0.95
SEED = 42

ZOOM_CT_COLORS = {1: "#1b9e77", 2: "#e7298a"}

CI_TYPES_REORDERED = [0, 1]
FEATURES = [("ET", "ET (km)"), ("VIL", r"VIL (kg m$^{-2}$)"), ("CRmax", "CRmax (dBZ)")]

WHIS_LO, WHIS_HI = 5.0, 95.0
VIOLIN_HALF_W = 0.38
BOX_HALF_W = 0.19

def quantile_ci(values, q, n_boot, ci_level, seed):

    a = np.asarray(values, dtype=np.float64)
    a = a[np.isfinite(a)]
    if len(a) < 2:
        return float("nan"), float("nan"), float("nan")
    q_hat = float(np.quantile(a, q))
    rng = np.random.RandomState(seed)
    n = len(a)
    boot = np.empty(n_boot, dtype=np.float64)
    for k in range(n_boot):
        boot[k] = np.quantile(a[rng.randint(0, n, n)], q)
    alpha = (1.0 - ci_level) / 2.0
    lo = float(np.percentile(boot, alpha * 100.0))
    hi = float(np.percentile(boot, (1.0 - alpha) * 100.0))
    return q_hat, lo, hi

def draw_violin_panel(ax, merged, circulation_type, prod, ylabel,
                      p95_store, ann_store, seed_off):
    arrays, labels, colors = [], [], []
    for ci_type in CI_TYPES_REORDERED:
        v = merged.loc[(merged["circulation_type"] == circulation_type)
                       & (merged["type"] == ci_type), prod].dropna()
        arrays.append(v.values)
        labels.append(TYPE_INFO[ci_type][0])
        colors.append(TYPE_INFO[ci_type][1])

    positions = [1, 2]

    for pos, values, c in zip(positions, arrays, colors):
        a = np.asarray(values, dtype=np.float64)
        a = a[np.isfinite(a)]
        if a.size < 2:
            continue
        lo, hi = (float(v) for v in np.percentile(a, [WHIS_LO, WHIS_HI]))
        if not (np.isfinite(lo) and np.isfinite(hi) and hi > lo):
            continue
        grid = np.linspace(lo, hi, 256)
        dens = gaussian_kde(a)(grid)
        dens = dens / dens.max() * VIOLIN_HALF_W
        ax.fill_betweenx(grid, pos - dens, pos + dens,
                         facecolor="none", edgecolor=c, linewidth=3.2,
                         zorder=2)

    bp = ax.boxplot(arrays, positions=positions, widths=2 * BOX_HALF_W,
                    whis=(WHIS_LO, WHIS_HI), showfliers=False,
                    showmeans=True, meanline=True,
                    patch_artist=True, showcaps=True)
    for i, c in enumerate(colors):
        bp["boxes"][i].set(facecolor="white", edgecolor=c,
                           linewidth=2.8, zorder=3)
        for art in bp["whiskers"][2 * i:2 * i + 2]:
            art.set(color=c, linewidth=2.6, zorder=3)

        for art in bp["caps"][2 * i:2 * i + 2]:
            art.set(color=c, linewidth=2.8, linestyle=(0, (3, 2)), zorder=3)
        bp["means"][i].set(color="black", linewidth=2.8,
                           linestyle=(0, (4, 3)), zorder=5)
        bp["medians"][i].set(color="#d62728", linewidth=3.2, zorder=5)

    for pos, values, ci_type, c in zip(positions, arrays,
                                       CI_TYPES_REORDERED, colors):
        q_hat, lo, hi = quantile_ci(values, Q_LEVEL, N_BOOT, CI_LEVEL,
                                    SEED + seed_off + ci_type)
        if np.isfinite(q_hat):
            p95_store[(int(circulation_type), ci_type, prod)] = (
                q_hat, lo, hi, int(len(values)))
        if len(values) == 0:
            continue

        p5, p95 = (float(v) for v in np.percentile(values, [5.0, 95.0]))
        ann_store[(int(circulation_type), ci_type, prod)] = (
            pos, p5, p95, float(np.mean(values)), float(np.median(values)), c)

    ax.set_xticks(positions)
    ax.set_xticklabels(labels, fontsize=21, fontweight="normal")
    ax.set_ylabel(ylabel, fontsize=22, labelpad=32)
    ax.tick_params(axis="y", labelsize=20)
    ax.set_xlim(0.2, 2.8)

def annotate_violin_panel(ax, prod, circulation_type, ann_store):
    fmt = MEAN_FMT[prod]
    min_gap_pt = 32.0
    clear_pt = 20.0
    for ci_type in CI_TYPES_REORDERED:
        rec = ann_store.get((int(circulation_type), ci_type, prod))
        if rec is None:
            continue
        pos, p5, p95, mean_value, median_value, c = rec

        y_mean = ax.transData.transform((pos, mean_value))[1]
        y_med = ax.transData.transform((pos, median_value))[1]
        gap_pt = abs(y_mean - y_med) * 72.0 / ax.figure.dpi
        shift = max(0.0, (min_gap_pt - gap_pt) / 2.0)
        mean_upper = y_mean >= y_med
        y_mean_txt = y_mean + (shift if mean_upper else -shift)
        y_med_txt = y_med + (-shift if mean_upper else shift)
        y_top, y_bot = max(y_mean_txt, y_med_txt), min(y_mean_txt, y_med_txt)

        pt_per_px = 72.0 / ax.figure.dpi
        y95 = ax.transData.transform((pos, p95))[1]
        y5 = ax.transData.transform((pos, p5))[1]

        outward = -1.0 if pos < 1.5 else 1.0
        x_edge = ax.transData.transform(
            (pos + outward * (BOX_HALF_W + 0.06), p95))[0]
        x_mid = ax.transData.transform((pos, p95))[0]
        dx_pt = abs(x_edge - x_mid) * pt_per_px
        if (y95 - y_top) * pt_per_px < clear_pt:
            ax.annotate(fmt.format(p95), (pos, p95), textcoords="offset points",
                        xytext=(outward * dx_pt, 0),
                        ha="left" if outward > 0 else "right", va="center",
                        fontsize=19, fontweight="normal", color=c, zorder=7)
        else:
            ax.annotate(fmt.format(p95), (pos, p95), textcoords="offset points",
                        xytext=(0, 7), ha="center", va="bottom",
                        fontsize=19, fontweight="normal", color=c, zorder=7)
        if (y_bot - y5) * pt_per_px < clear_pt:
            ax.annotate(fmt.format(p5), (pos, p5), textcoords="offset points",
                        xytext=(outward * dx_pt, 0),
                        ha="left" if outward > 0 else "right", va="center",
                        fontsize=19, fontweight="normal", color=c, zorder=7)
        else:
            ax.annotate(fmt.format(p5), (pos, p5), textcoords="offset points",
                        xytext=(0, -7), ha="center", va="top",
                        fontsize=19, fontweight="normal", color=c, zorder=7)

        ax.annotate(fmt.format(mean_value), (pos, mean_value),
                    textcoords="offset points",
                    xytext=(0, y_mean_txt - y_mean), ha="center", va="center",
                    fontsize=19, fontweight="normal", color="black", zorder=8)
        ax.annotate(fmt.format(median_value), (pos, median_value),
                    textcoords="offset points",
                    xytext=(0, y_med_txt - y_med), ha="center", va="center",
                    fontsize=19, fontweight="normal", color="#d62728", zorder=8)

def draw_zoom_panel(ax, prod, ylabel, p95_store, ct_types):

    los, his = [], []
    for ct in ct_types:
        for ci_type in CI_TYPES_REORDERED:
            q, lo, hi, _n = p95_store[(ct, ci_type, prod)]
            los.append(lo)
            his.append(hi)
    span = max(his) - min(los)
    pad = 0.30 * span if span > 0 else 0.1
    for ct in ct_types:
        offset = -0.085 if ct == ct_types[0] else 0.085
        xs, ys, yerrs = [], [], []
        for ci_type in CI_TYPES_REORDERED:
            q, lo, hi, _n = p95_store[(ct, ci_type, prod)]
            xs.append(1.0 if ci_type == 0 else 2.0)
            ys.append(q)
            yerrs.append([max(q - lo, 0.0), max(hi - q, 0.0)])
        ys = np.asarray(ys)
        yerrs = np.asarray(yerrs).T
        ax.errorbar(np.asarray(xs) + offset, ys, yerr=yerrs,
                    fmt="o", ms=13, mfc="white", mew=3.0,
                    color=ZOOM_CT_COLORS[ct], mec=ZOOM_CT_COLORS[ct],
                    ecolor=ZOOM_CT_COLORS[ct], elinewidth=3.6, capsize=7,
                    capthick=3.6, label=f"P{ct}", zorder=4)
        for x, y in zip(np.asarray(xs) + offset, ys):
            is_ct1 = (ct == ct_types[0])
            ax.annotate(MEAN_FMT[prod].format(y), (x, y),
                        textcoords="offset points",
                        xytext=(-19 if is_ct1 else 19, 8),
                        ha="right" if is_ct1 else "left",
                        fontsize=16, color=ZOOM_CT_COLORS[ct])
    ax.set_ylim(min(los) - pad, max(his) + pad)
    ax.set_xlim(0.45, 2.55)
    ax.set_xticks([1, 2])
    ax.set_xticklabels(["Declining", "Developing"], fontsize=20)
    ax.set_ylabel(f"P{Q_LEVEL * 100:.0f}  {ylabel}", fontsize=22, labelpad=15)
    ax.tick_params(axis="y", labelsize=19)

def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    IMG_DIR.mkdir(parents=True, exist_ok=True)
    print("=" * 80)
    print("07c. Violin plot (main) + P%.0f and 95%% CI (appendix)" % (Q_LEVEL * 100))
    print(f"bootstrap n={N_BOOT}, quantile=P{Q_LEVEL * 100:.0f}")
    print("=" * 80)

    merged = load_merged()
    print(f"Matched samples: {len(merged):,}")
    ct_types = sorted(merged["circulation_type"].unique())
    n_cols = len(FEATURES)
    n_violin_rows = len(ct_types)

    p95_store = {}
    ann_store = {}

    fig = plt.figure(figsize=(6.2 * n_cols, 4.7 * n_violin_rows))
    gs = fig.add_gridspec(n_violin_rows, n_cols, hspace=0.45, wspace=0.30,
                          left=0.11, right=0.985, top=0.93, bottom=0.16)

    axes_violin = []
    for row in range(n_violin_rows):
        row_axes = []
        for col in range(n_cols):
            if row == 0:
                ax = fig.add_subplot(gs[row, col])
            else:
                ax = fig.add_subplot(gs[row, col], sharey=axes_violin[0][col])
            row_axes.append(ax)
        axes_violin.append(row_axes)

    for row, circulation_type in enumerate(ct_types):
        for col, (prod, ylabel) in enumerate(FEATURES):
            ax = axes_violin[row][col]
            draw_violin_panel(ax, merged, circulation_type, prod, ylabel,
                              p95_store, ann_store, seed_off=100 * row + 10 * col)
            if col == 0:
                ax.text(-0.30, 0.5, f"P{circulation_type}",
                        transform=ax.transAxes, rotation=90,
                        va="center", ha="center", fontsize=23,
                        fontweight="normal", color="black",
                        clip_on=False)
            ax.text(0.0, 1.11, f"({chr(97 + row * n_cols + col)})",
                    transform=ax.transAxes, fontsize=24, fontweight="normal",
                    va="bottom", ha="left", clip_on=False)

    fig.canvas.draw()
    for col, (prod, _ylabel) in enumerate(FEATURES):
        ax0 = axes_violin[0][col]
        lo, hi = ax0.get_ylim()
        h_pt = ax0.get_window_extent().height * 72.0 / fig.dpi
        need = 26.0 / h_pt * (hi - lo)
        p5_all = [v[1] for k, v in ann_store.items() if k[2] == prod]
        p95_all = [v[2] for k, v in ann_store.items() if k[2] == prod]
        lo_new = min(lo, min(p5_all) - need)
        hi_new = max(hi, max(p95_all) + need)
        if lo_new < lo or hi_new > hi:
            print(f"  Main panel {prod} y range: [{lo:g}, {hi:g}] -> "
                  f"[{lo_new:g}, {hi_new:g}] (padding for extreme values)")
            for row in range(n_violin_rows):
                axes_violin[row][col].set_ylim(lo_new, hi_new)

    for row, circulation_type in enumerate(ct_types):
        for col, (prod, _ylabel) in enumerate(FEATURES):
            annotate_violin_panel(axes_violin[row][col], prod,
                                  circulation_type, ann_store)

    legend_handles = [
        plt.Line2D([0], [0], color="black", linestyle="--", linewidth=1.6,
                   label="Mean"),
        plt.Line2D([0], [0], color="#d62728", linestyle="-", linewidth=1.6,
                   label="Median"),
    ]
    fig.legend(handles=legend_handles, loc="lower center", ncol=2,
               frameon=False, fontsize=20, bbox_to_anchor=(0.5, 0.02))
    fig.savefig(OUT_PNG, dpi=400)
    plt.close(fig)

    fig2 = plt.figure(figsize=(5.0 * n_cols, 5.2))
    gs2 = fig2.add_gridspec(1, n_cols, wspace=0.28,
                            left=0.09, right=0.985, top=0.88, bottom=0.21)
    for col, (prod, ylabel) in enumerate(FEATURES):
        ax = fig2.add_subplot(gs2[0, col])
        draw_zoom_panel(ax, prod, ylabel, p95_store, ct_types)
        ax.text(0.0, 1.10, f"({chr(97 + col)})",
                transform=ax.transAxes, fontsize=23, fontweight="normal",
                va="bottom", ha="left", clip_on=False)

    legend_handles2 = [
        plt.Line2D([0], [0], color=ZOOM_CT_COLORS[1], linestyle="none", marker="o",
                   ms=12, mfc="white", mec=ZOOM_CT_COLORS[1], mew=3.0, label="P1"),
        plt.Line2D([0], [0], color=ZOOM_CT_COLORS[2], linestyle="none", marker="o",
                   ms=12, mfc="white", mec=ZOOM_CT_COLORS[2], mew=3.0, label="P2"),
    ]
    fig2.legend(handles=legend_handles2, loc="lower center", ncol=2,
                frameon=False, fontsize=20, bbox_to_anchor=(0.5, 0.015))
    fig2.savefig(OUT_PNG_APPENDIX, dpi=400)
    plt.close(fig2)

    rows = []
    for (ct, ci_type, prod), (q, lo, hi, n) in sorted(p95_store.items()):
        rows.append({
            "feature": prod, "ci_type": ci_type,
            "ci_label": TYPE_INFO[ci_type][0], "circulation_type": ct,
            "n": n, "p95": q, "ci_lo": lo, "ci_hi": hi,
        })
    df = pd.DataFrame(rows)
    df.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")
    print("\nP95 (95% CI):")
    print(df.to_string(index=False))
    print(f"\nStatistics: {OUT_CSV}")
    print(f"Main figure: {OUT_PNG}")
    print(f"Appendix figure: {OUT_PNG_APPENDIX}")

if __name__ == "__main__":
    main()
