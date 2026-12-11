#!/usr/bin/env python

import argparse
import os
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm

BASE_DIR = Path(os.environ.get("DIFFMFC_OUT", Path(__file__).resolve().parents[1]))
DATA_DIR = BASE_DIR / "data"
IMG_DIR = BASE_DIR / "images"
CT_CSV = DATA_DIR / "circulation_types_jja_2018_2023.csv"
OUT_CSV = DATA_DIR / "cape_omega850_lat_bjt_heatmap.csv"
OUT_PNG = IMG_DIR / "figS03_cape_omega850_lat_bjt_heatmap.png"

CAPE_DIR = Path(os.environ.get("DIFFMFC_CAPE_DIR", Path(__file__).resolve().parents[1] / 'data' / 'era5' / 'CAPE_UV_2D'))
OMEGA_DIR = Path(os.environ.get("DIFFMFC_OMEGA_DIR", Path(__file__).resolve().parents[1] / 'data' / 'era5' / 'OMEGA_3D'))
LAND_MASK_PATH = Path(os.environ.get("DIFFMFC_LSM", Path(__file__).resolve().parents[1] / 'data' / 'static' / 'land_mask.nc'))

YEARS = range(2018, 2024)
MONTHS = (6, 7, 8)
LON_MIN, LON_MAX = 110.0, 120.0
LAT_MIN, LAT_MAX = 30.0, 40.0
LAT_EDGES = np.arange(LAT_MIN, LAT_MAX + 0.001, 0.5)
LAT_CENTERS = (LAT_EDGES[:-1] + LAT_EDGES[1:]) / 2.0
HOUR_EDGES = np.arange(25)
HOUR_CENTERS = np.arange(24) + 0.5
OMEGA_LEVEL = 850

plt.rcParams["font.weight"] = "normal"
plt.rcParams["axes.titleweight"] = "normal"
plt.rcParams["axes.labelweight"] = "normal"

def find_coord(obj, names):
    for name in names:
        if name in obj.coords or name in obj.dims:
            return name
    raise KeyError(f"Coordinate {names} not found; available coordinates: {list(obj.coords)}")

def time_coord(obj):
    for name in ("time", "valid_time"):
        if name in obj.dims:
            return name
    for name in ("time", "valid_time"):
        if name in obj.coords:
            return name
    raise KeyError(f"Time coordinate not found; available coordinates: {list(obj.coords)}")

def level_coord(obj):
    return find_coord(obj, ("isobaricInhPa", "level", "pressure_level", "plev"))

def load_ct_map():
    ct = pd.read_csv(CT_CSV, encoding="utf-8-sig")
    ct["date"] = pd.to_datetime(ct["date"], errors="coerce").dt.normalize()
    ct["circulation_type"] = pd.to_numeric(
        ct["circulation_type"], errors="coerce")
    ct = ct.dropna(subset=["date", "circulation_type"]).copy()
    ct["circulation_type"] = ct["circulation_type"].astype(int)
    ct = ct[
        ct["date"].dt.year.isin(YEARS)
        & ct["date"].dt.month.isin(MONTHS)
    ].drop_duplicates("date")
    print("Days per circulation type:")
    print(ct.groupby("circulation_type")["date"].nunique().to_string())
    return ct.set_index("date")["circulation_type"]

def load_land_mask():
    with xr.open_dataset(LAND_MASK_PATH) as ds:
        land = ds["lsm"]
        for dim in list(land.dims):
            if dim not in ("latitude", "longitude", "lat", "lon"):
                land = land.isel({dim: 0}, drop=True)
        latn = find_coord(land, ("latitude", "lat"))
        lonn = find_coord(land, ("longitude", "lon"))
        land = land.rename({latn: "latitude", lonn: "longitude"})
        land = land.sortby("latitude").sortby("longitude").load()
    return land.clip(0.0, 1.0)

def align_field_land(field, land):
    latn = find_coord(field, ("latitude", "lat"))
    lonn = find_coord(field, ("longitude", "lon"))
    rename = {}
    if latn != "latitude":
        rename[latn] = "latitude"
    if lonn != "longitude":
        rename[lonn] = "longitude"
    if rename:
        field = field.rename(rename)
    drop = [name for name in ("valid_time", "number", "step", "surface")
            if name in field.coords and name not in field.dims]
    if drop:
        field = field.drop_vars(drop)
    field = field.sortby("latitude").sortby("longitude")
    field, land = xr.align(field, land, join="inner")
    return field, land

def latitude_band_means(field, land, tdim):

    field = field.transpose(tdim, "latitude", "longitude")
    arr = np.asarray(field.values, dtype=np.float64)
    lat = np.asarray(field["latitude"].values, dtype=np.float64)
    land_arr = np.asarray(land.values, dtype=np.float64)
    result = np.full((arr.shape[0], len(LAT_CENTERS)), np.nan)

    for j, (lo, hi) in enumerate(zip(LAT_EDGES[:-1], LAT_EDGES[1:])):
        if j == len(LAT_CENTERS) - 1:
            idx = np.where((lat >= lo) & (lat <= hi))[0]
        else:
            idx = np.where((lat >= lo) & (lat < hi))[0]
        if len(idx) == 0:
            continue
        values = arr[:, idx, :]
        weights = (land_arr[idx, :]
                   * np.cos(np.deg2rad(lat[idx]))[:, None])
        weights = weights[None, :, :]
        valid = np.isfinite(values) & np.isfinite(weights) & (weights > 0)
        num = np.sum(np.where(valid, values * weights, 0.0), axis=(1, 2))
        den = np.sum(np.where(valid, weights, 0.0), axis=(1, 2))
        result[:, j] = np.where(den > 0, num / den, np.nan)
    return result

def records_from_field(field, land, variable, ct_map, scale=1.0):
    tdim = time_coord(field)
    field, land_aligned = align_field_land(field, land)
    tdim = time_coord(field)
    field = field.sel(
        latitude=slice(LAT_MIN, LAT_MAX),
        longitude=slice(LON_MIN, LON_MAX),
    ).load()
    land_aligned = land_aligned.sel(
        latitude=field.latitude, longitude=field.longitude)

    values = latitude_band_means(field, land_aligned, tdim) * scale
    times = pd.DatetimeIndex(pd.to_datetime(field[tdim].values))
    dates = times.normalize()
    cts = pd.Series(dates).map(ct_map).to_numpy()
    hours_bjt = (times.hour + 8) % 24

    rows = []
    for i, time in enumerate(times):
        if pd.isna(cts[i]):
            continue
        for j, lat in enumerate(LAT_CENTERS):
            value = values[i, j]
            if np.isfinite(value):
                rows.append({
                    "time_utc": time,
                    "circulation_type": int(cts[i]),
                    "hour_bjt": int(hours_bjt[i]),
                    "lat": float(lat),
                    "variable": variable,
                    "value": float(value),
                })
    return rows

def collect_cape(land, ct_map):
    rows = []
    for year in YEARS:
        for month in MONTHS:
            path = CAPE_DIR / f"era5_{year}_{month:02d}.nc"
            if not path.exists():
                print(f"  [skip] missing CAPE file: {path}")
                continue
            print(f"Reading CAPE:{path}")
            with xr.open_dataset(path) as ds:
                if "cape" not in ds:
                    raise KeyError(f"{path} has no cape; available variables: {list(ds.data_vars)}")
                rows.extend(records_from_field(
                    ds["cape"], land, "CAPE", ct_map, scale=1.0))
    return rows

def collect_omega850(land, ct_map):
    rows = []
    for year in YEARS:
        path = OMEGA_DIR / f"era5_{year}_JJA.zip"
        if not path.exists():
            print(f"  [skip] missing Omega file: {path}")
            continue
        print(f"Reading Omega:{path}")
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            with zipfile.ZipFile(path) as zf:
                members = [name for name in zf.namelist() if not name.endswith("/")]
                if not members:
                    raise ValueError(f"Empty archive: {path}")
                zf.extract(members[0], tmp)
                grib = tmp / members[0]
            with xr.open_dataset(
                grib,
                engine="cfgrib",
                backend_kwargs={
                    "indexpath": "",
                    "filter_by_keys": {"shortName": "w"},
                },
            ) as ds:
                if "w" not in ds:
                    raise KeyError(f"{path} has no w; available variables: {list(ds.data_vars)}")
                omega = ds["w"]
                lev = level_coord(omega)
                levels = np.asarray(omega[lev].values, dtype=float)
                if OMEGA_LEVEL not in levels:
                    raise ValueError(f"{path} lacks {OMEGA_LEVEL} hPa; available levels: {levels}")
                omega = omega.sel({lev: OMEGA_LEVEL})
                tdim = time_coord(omega)
                omega = omega.sel({tdim: omega[tdim].dt.month.isin(MONTHS)})
                rows.extend(records_from_field(
                    omega, land, "Omega850", ct_map, scale=100.0))
    return rows

def build_stats():
    land = load_land_mask()
    ct_map = load_ct_map()
    records = collect_cape(land, ct_map)
    records.extend(collect_omega850(land, ct_map))
    if not records:
        raise ValueError("No CAPE or Omega data were read")
    raw = pd.DataFrame(records)
    stats = raw.groupby(
        ["variable", "circulation_type", "hour_bjt", "lat"],
        as_index=False,
    ).agg(value=("value", "mean"), n=("value", "count"))
    stats.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")
    print(f"Statistics:{OUT_CSV}({len(stats):,} rows)")
    return stats

def grid_for(stats, variable, circulation_type):
    d = stats[
        (stats["variable"] == variable)
        & (stats["circulation_type"] == circulation_type)
    ]
    return d.pivot(index="lat", columns="hour_bjt", values="value").reindex(
        index=LAT_CENTERS, columns=np.arange(24)).to_numpy(dtype=float)

def robust_limits(values, diverging=False):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return (-1.0, 1.0) if diverging else (0.0, 1.0)
    if diverging:
        vmax = float(np.nanpercentile(np.abs(values), 98))
        return -max(vmax, 1e-9), max(vmax, 1e-9)
    vmin, vmax = np.nanpercentile(values, [2, 98])
    return float(vmin), float(max(vmax, vmin + 1e-9))

def plot_stats(stats):
    ct_types = sorted(stats["circulation_type"].unique())
    if ct_types != [1, 2]:
        print(f"Warning: circulation type is {ct_types}, expected [1, 2]")

    cape_all = stats.loc[stats.variable == "CAPE", "value"].to_numpy()
    cape_vmin, cape_vmax = robust_limits(cape_all)

    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.8), sharex=True, sharey=True)
    mesh = None
    for col, ct in enumerate((1, 2)):
        ax = axes[col]
        grid = grid_for(stats, "CAPE", ct)
        mesh = ax.pcolormesh(
            HOUR_EDGES, LAT_EDGES, grid, cmap="YlOrRd",
            vmin=cape_vmin, vmax=cape_vmax, shading="flat")

        ax.set_xlim(0, 24)
        ax.set_ylim(LAT_MIN, LAT_MAX)
        ax.set_xticks(np.arange(0, 24, 3) + 0.5)
        ax.set_xticklabels([f"{h:02d}" for h in range(0, 24, 3)])
        ax.set_yticks(np.arange(30, 41, 2))
        ax.tick_params(axis="both", labelsize=18)
        ax.set_title(f"P{ct}", fontsize=22, pad=12)
        ax.set_xlabel("Time (LST)", fontsize=21)
        ax.text(0.0, 1.025, f"({chr(97 + col)})",
                transform=ax.transAxes, va="bottom", ha="left", fontsize=23)
        if col == 0:
            ax.set_ylabel("Latitude (°N)", fontsize=21)

    pos_left = axes[0].get_position()
    pos_right = axes[1].get_position()
    cax = fig.add_axes([pos_right.x1 + 0.018, pos_left.y0,
                        0.020, pos_left.height])
    cbar = fig.colorbar(mesh, cax=cax)
    cbar.set_label(r"CAPE (J kg$^{-1}$)", fontsize=20)
    cbar.ax.tick_params(labelsize=17)

    fig.subplots_adjust(left=0.085, right=0.88, bottom=0.16, top=0.90,
                        wspace=0.16)
    fig.savefig(OUT_PNG, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Figure:{OUT_PNG}")

def main():
    parser = argparse.ArgumentParser(
        description="Latitude-BJT heat maps of CAPE and 850 hPa Omega")
    parser.add_argument("--plot-only", action="store_true",
                        help="Redraw from the generated CSV only")
    args = parser.parse_args()

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    IMG_DIR.mkdir(parents=True, exist_ok=True)
    print("=" * 80)
    print("32. CAPE and 850 hPa Omega latitude-BJT heat maps (CT1/CT2)")
    print("Domain: JJA 2018-2023, 110-120E, 30-40N")
    print("=" * 80)

    if args.plot_only:
        if not OUT_CSV.exists():
            raise FileNotFoundError(f"Statistics CSV not found: {OUT_CSV}")
        stats = pd.read_csv(OUT_CSV, encoding="utf-8-sig")
    else:
        stats = build_stats()
    plot_stats(stats)

if __name__ == "__main__":
    main()
