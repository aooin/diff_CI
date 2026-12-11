#!/usr/bin/env python

import argparse
import os
import sys
import tempfile
import warnings
import zipfile
from pathlib import Path

os.environ.setdefault(
    "ECCODES_DEFINITION_PATH",
    os.path.join(sys.prefix, "share", "eccodes", "definitions"),
)
_proj_db = os.path.join(sys.prefix, "share", "proj", "proj.db")
if os.path.exists(_proj_db):
    os.environ["PROJ_LIB"] = os.path.dirname(_proj_db)

import numpy as np
import pandas as pd
import xarray as xr

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from cartopy.mpl.ticker import LongitudeFormatter, LatitudeFormatter

warnings.filterwarnings("ignore")

plt.rcParams["font.weight"] = "normal"
plt.rcParams["axes.titleweight"] = "normal"
plt.rcParams["axes.labelweight"] = "normal"

OMEGA_DIR = Path(os.environ.get("DIFFMFC_OMEGA_DIR",
                                "/path/to/era5/omega_3d"))
Q_DIR = Path(os.environ.get("DIFFMFC_Q_DIR",
                            "/path/to/era5/3D_T_Q_GEO"))
MFC_DIR = Path(os.environ.get("DIFFMFC_MFC_DIR", "/path/to/era5/MFC"))
LSM_NC = Path(os.environ.get("DIFFMFC_LSM",
                             "/path/to/static_data/land_mask.nc"))
BASE_DIR = Path(os.environ.get("DIFFMFC_OUT", Path(__file__).resolve().parents[1]))
DATA_DIR = BASE_DIR / "data"
IMG_DIR = BASE_DIR / "images"
CN_BORDER_SHP = Path(
    "/path/to/static_data/china/chinashp/bou1_4m/bou1_4p.shp")
CN_PROV_SHP = Path(
    "/path/to/static_data/china/chinashp/bou2_4m/bou2_4p.shp")

CT_CSV = DATA_DIR / "circulation_types_jja_2018_2023.csv"
COMP_NC = DATA_DIR / "composites.nc"
PROFILE_CSV = DATA_DIR / "fig02_profile_omega_qv_mfc.csv"
T2_CSV = DATA_DIR / "fig02_t2_mean.csv"
OUT_PNG = IMG_DIR / "fig01_z500_wspd_omega_qv_mfc.png"

YEARS = list(range(2018, 2024))
MONTHS = [6, 7, 8]
CI_REGION = (110.0, 120.0, 30.0, 40.0)
OMEGA_LEVELS = (500, 600, 700, 800, 850, 900, 950, 1000)
MFC_VAR_NAMES = ("p84.162", "vimdf")
MFC_LEVEL_CODE = 0.0
QV_850_LEVEL = 850.0
PRESS_LEVELS_TICK = (500, 600, 700, 800, 850, 900, 950, 1000)
G = 9.80665
QUIVER_STEP = 6
QUIVER_SCALE_FIG02 = 40
CI_BOX = (110.0, 120.0, 30.0, 40.0)
T2_DIR = Path(os.environ.get("DIFFMFC_T2_DIR", "/path/to/era5/T2"))

OMEGA_CMAP = "RdBu_r"
QV_COLOR = "#2ca02c"
MFC_COLOR = "black"

AXIS_LABEL_FS = 24
TICK_LABEL_FS = 22
TITLE_FS = 28
PANEL_TAG_FS = 30
CONTOUR_LABEL_FS = 20

def draw_map(ax, lw=0.5):
    ax.coastlines(resolution="50m", linewidth=lw, color="black", alpha=0.6)
    ax.add_feature(cfeature.LAKES, linewidth=lw, edgecolor="black", alpha=0.3)
    import geopandas as gpd
    if CN_PROV_SHP.exists():
        gpd.read_file(CN_PROV_SHP).boundary.plot(
            ax=ax, color="black", linewidth=0.8, alpha=0.6)
    if CN_BORDER_SHP.exists():
        gpd.read_file(CN_BORDER_SHP).boundary.plot(
            ax=ax, color="black", linewidth=1.5, alpha=0.9)

def _find_coord(obj, names):
    for n in names:
        if n in obj.coords or n in obj.dims:
            return n
    return None

def _time_coord(a):
    for n in ("time", "valid_time"):
        if n in a.dims:
            return n
    for n in ("time", "valid_time"):
        if n in a.coords:
            return n
    raise KeyError(f"Time coordinate not found: {list(a.coords)}")

def _level_coord(a):
    n = _find_coord(a, ("isobaricInhPa", "level", "pressure_level", "plev"))
    if n is None:
        raise KeyError(f"Pressure-level coordinate not found: {list(a.coords)}")
    return n

def load_land_mask():

    with xr.open_dataset(LSM_NC) as ds:
        lsm = ds["lsm"]
        if "time" in lsm.dims:
            lsm = lsm.isel(time=0, drop=True)
        lsm = lsm.sortby("latitude").load()
    return (lsm >= 0.5).rename("land")

def area_mean_land(field, land, time_name, lat_name, lon_name):
    f = field.transpose(time_name, lat_name, lon_name)
    w = np.cos(np.deg2rad(f[lat_name].values))[None, :, None]
    land_v = land.values[None, :, :]
    arr = np.asarray(f.values, dtype=np.float64)
    valid = np.isfinite(arr) & land_v
    num = np.sum(np.where(valid, arr * w, 0.0), axis=(1, 2))
    den = np.sum(np.where(valid, w, 0.0), axis=(1, 2))
    return np.where(den > 0, num / np.maximum(den, 1e-12), np.nan)

def area_mean_land_profile(field, land, time_name, lev_name, lat_name, lon_name):
    f = field.transpose(time_name, lev_name, lat_name, lon_name)
    w = np.cos(np.deg2rad(f[lat_name].values))[None, None, :, None]
    land_v = land.values[None, None, :, :]
    arr = np.asarray(f.values, dtype=np.float64)
    valid = np.isfinite(arr) & land_v
    num = np.sum(np.where(valid, arr * w, 0.0), axis=(2, 3))
    den = np.sum(np.where(valid, w, 0.0), axis=(2, 3))
    return np.where(den > 0, num / np.maximum(den, 1e-12), np.nan)

def align_to_land(da, land):

    lat_name = _find_coord(da, ("latitude", "lat"))
    lon_name = _find_coord(da, ("longitude", "lon"))

    drop = [c for c in ("valid_time", "number", "step", "surface")
            if c in da.coords and c not in da.dims]
    if drop:
        da = da.drop_vars(drop)
    da = da.sortby(lat_name).sortby(lon_name)
    land2 = land.sortby("latitude").sortby("longitude")
    da, land2 = xr.align(da, land2, join="inner", exclude="")
    return da, land2

def ct_hour_frame(times_utc):
    ct = pd.read_csv(CT_CSV, encoding="utf-8-sig")
    ct["date"] = pd.to_datetime(ct["date"]).dt.normalize()
    tmap = ct.set_index("date")["circulation_type"]
    t = pd.DatetimeIndex(pd.to_datetime(times_utc))
    df = pd.DataFrame({"time_utc": t})
    df["ct"] = df["time_utc"].dt.normalize().map(tmap)
    df = df[df["ct"].notna()].copy()
    df["ct"] = df["ct"].astype(int)
    df["hour_lst"] = (df["time_utc"].dt.hour + 8) % 24
    return df

def collect_omega(land, records, tmpdir):

    for year in YEARS:
        zf_path = OMEGA_DIR / f"era5_{year}_JJA.zip"
        if not zf_path.exists():
            print(f"  [skip] missing omega: {zf_path}")
            continue
        with tempfile.TemporaryDirectory(dir=tmpdir) as td:
            td = Path(td)
            with zipfile.ZipFile(zf_path) as zf:
                zf.extract(zf.namelist()[0], td)
            grib = next(td.iterdir())
            with xr.open_dataset(
                grib, engine="cfgrib",
                backend_kwargs={"indexpath": "", "filter_by_keys": {"shortName": "w"}},
            ) as ds:
                lvl = _level_coord(ds)
                tc = _time_coord(ds)
                latn = _find_coord(ds, ("latitude", "lat"))
                lonn = _find_coord(ds, ("longitude", "lon"))
                w = ds["w"].sortby(latn)
                w = w.sel({tc: w[tc].dt.month.isin(MONTHS)})
                w = w.sel({lvl: [l for l in OMEGA_LEVELS if l in w[lvl].values]})
                w = w.sel({latn: slice(CI_REGION[2], CI_REGION[3]),
                           lonn: slice(CI_REGION[0], CI_REGION[1])})
                wa, land_a = align_to_land(w, land)
                prof = area_mean_land_profile(wa, land_a, tc, lvl, latn, lonn)
                levels = np.asarray(wa[lvl].values, dtype="float64")
                times = pd.DatetimeIndex(wa[tc].values)
                del w
            print(f"  omega {year}: {len(times)} hours x {len(levels)} levels")
            for i, L in enumerate(levels):
                for t, v in zip(times, prof[:, i]):
                    records.append((t, "omega", float(L), float(v)))

def collect_qv(land, records, tmpdir):

    for year in YEARS:
        for month in MONTHS:
            zf_path = Q_DIR / f"era5_{year}_{month:02d}.zip"
            if not zf_path.exists():
                print(f"  [skip] missing q: {zf_path}")
                continue
            with tempfile.TemporaryDirectory(dir=tmpdir) as td:
                td = Path(td)
                with zipfile.ZipFile(zf_path) as zf:
                    zf.extract(zf.namelist()[0], td)
                grib = next(td.iterdir())
                with xr.open_dataset(
                    grib, engine="cfgrib",
                    backend_kwargs={"indexpath": "", "filter_by_keys": {
                        "shortName": "q", "typeOfLevel": "isobaricInhPa"}},
                ) as ds:
                    lvl = _level_coord(ds)
                    tc = _time_coord(ds)
                    latn = _find_coord(ds, ("latitude", "lat"))
                    lonn = _find_coord(ds, ("longitude", "lon"))

                    q = ds["q"].sortby(latn).sel(
                        {latn: slice(CI_REGION[2], CI_REGION[3]),
                         lonn: slice(CI_REGION[0], CI_REGION[1])})
                    qa, land_a = align_to_land(q, land)
                    prof = area_mean_land_profile(qa, land_a, tc, lvl, latn, lonn)
                    levels = np.asarray(qa[lvl].values, dtype="float64")
                    times = pd.DatetimeIndex(qa[tc].values)
                    del q
            print(f"  qv {year}-{month:02d}: {len(times)} hours x {len(levels)} levels")
            for i, L in enumerate(levels):
                for t, v in zip(times, prof[:, i]):
                    records.append((t, "qv", float(L), float(v)))

def collect_mfc(land, records):
    for year in YEARS:
        nc_path = MFC_DIR / f"{year}_5-9.nc"
        if not nc_path.exists():
            print(f"  [skip] missing MFC: {nc_path}")
            continue
        with xr.open_dataset(nc_path) as ds:
            name = next((n for n in MFC_VAR_NAMES if n in ds.data_vars), None)
            if name is None:
                raise KeyError(
                    f"{nc_path.name}: MFC variable not found, available: {list(ds.data_vars)}")
            var = ds[name].squeeze(drop=True)
            latn = _find_coord(var, ("latitude", "lat"))
            lonn = _find_coord(var, ("longitude", "lon"))
            var = var.sortby(latn).sel(
                {latn: slice(CI_REGION[2], CI_REGION[3]),
                 lonn: slice(CI_REGION[0], CI_REGION[1])})
            tc = _time_coord(var)
            keep = var[tc].dt.month.isin(MONTHS)
            var = var.sel({tc: keep})
            va, land_a = align_to_land(var, land)
            vals = -area_mean_land(va, land_a, tc, latn, lonn)
            times = pd.DatetimeIndex(va[tc].values)
            del var
        print(f"  MFC {year}: {len(times)} hours (var={name})")
        for t, v in zip(times, vals):
            records.append((t, "mfc", MFC_LEVEL_CODE, float(v)))

def mean_t2_by_ct():
    if T2_CSV.exists():
        print(f"* Using T2 cache: {T2_CSV}")
        df = pd.read_csv(T2_CSV, encoding="utf-8-sig")
        return {int(r.ct): float(r.t2m_mean) for r in df.itertuples()}

    recs = []
    for year in YEARS:
        p = T2_DIR / f"{year}_5-9.nc"
        if not p.exists():
            print(f"  [skip] missing T2: {p}")
            continue
        with xr.open_dataset(p) as ds:
            latn = _find_coord(ds, ("latitude", "lat"))
            lonn = _find_coord(ds, ("longitude", "lon"))
            tc = _time_coord(ds)
            t2 = ds["t2m"].sortby(latn).sortby(lonn)
            t2 = t2.sel({tc: t2[tc].dt.month.isin(MONTHS)})
            t2 = t2.sel({latn: slice(CI_BOX[2], CI_BOX[3]),
                         lonn: slice(CI_BOX[0], CI_BOX[1])})
            vals = t2.mean(dim=(latn, lonn)).values - 273.15
            times = pd.DatetimeIndex(t2[tc].values)
        print(f"  T2 {year}: {len(times)} hours")
        for t, v in zip(times, vals):
            recs.append((t, float(v)))

    df = pd.DataFrame(recs, columns=["time_utc", "t2m"])
    df = df.merge(ct_hour_frame(df["time_utc"].unique()), on="time_utc",
                  how="inner")
    df = (df.groupby("ct", as_index=False)["t2m"].mean()
          .rename(columns={"t2m": "t2m_mean"}))
    df.to_csv(T2_CSV, index=False, encoding="utf-8-sig")
    print(f"T2 cache: {T2_CSV}")
    return {int(r.ct): float(r.t2m_mean) for r in df.itertuples()}

def build_profile():

    land = load_land_mask()
    print(f"Land grid points: {int(land.values.sum())} / {land.size}")
    records = []
    with tempfile.TemporaryDirectory(prefix="fig02_") as td:
        collect_omega(land, records, td)
        collect_qv(land, records, td)
    collect_mfc(land, records)

    long_df = pd.DataFrame(records, columns=["time_utc", "var", "level", "value"])
    info = ct_hour_frame(long_df["time_utc"].unique())
    merged = long_df.merge(info, on="time_utc", how="inner")
    print(f"Matched samples: {len(merged)}")

    out = (merged.groupby(["ct", "hour_lst", "var", "level"], as_index=False)
           ["value"].mean())
    out = out.sort_values(["ct", "var", "level", "hour_lst"])
    out.to_csv(PROFILE_CSV, index=False, encoding="utf-8-sig")
    print(f"Profile cache: {PROFILE_CSV}")
    return out

def _omega_levels(vals_1e2):

    amax = float(np.nanmax(np.abs(vals_1e2)))
    step = max(0.5, np.ceil(amax / 8.0 * 2.0) / 2.0)
    amax = np.ceil(amax / step) * step
    return np.arange(-amax, amax + step / 2.0, step)

def plot_fig02(profile, n_days, t2_means, k=2):

    plt.rcParams["font.size"] = 15
    sl = slice(None, None, QUIVER_STEP)
    with xr.open_dataset(COMP_NC) as ds:
        lat = ds.latitude.values.astype("float64")
        lon = ds.longitude.values.astype("float64")
        ivts = [ds[f"type{kk+1}_ivt"].values for kk in range(k)]
        ztots = [ds[f"type{kk+1}_z500"].values for kk in range(k)]
        uas = [ds[f"type{kk+1}_u850_anom"].values for kk in range(k)]
        vas = [ds[f"type{kk+1}_v850_anom"].values for kk in range(k)]

    vmin, vmax = 0, 480
    mflev = np.linspace(vmin, vmax, 25)

    om = profile[profile["var"] == "omega"].copy()
    qv = profile[profile["var"] == "qv"].copy()
    mfc = profile[profile["var"] == "mfc"].copy()
    om["val"] = om["value"] * 100.0
    qv["val"] = qv["value"] * 1000.0
    mfc["val"] = mfc["value"] * 1e5
    q850 = qv[np.isclose(qv["level"], QV_850_LEVEL)].copy()

    hrs = np.arange(24)
    p_om = np.sort(om["level"].unique().astype("float64"))
    om_levels = _omega_levels(om["val"].values)
    print(f"omega filled contours: {om_levels[0]:.1f} ~ {om_levels[-1]:.1f} "
          f"(step={om_levels[1]-om_levels[0]:.1f}, {len(om_levels)-1} bins)")

    _mall = mfc["val"].values
    MFC_YLIM = (float(np.floor(min(0.0, np.nanmin(_mall)) / 0.5) * 0.5),
                float(np.ceil(np.nanmax(_mall) / 0.5) * 0.5))
    _qall = q850["val"].values
    QV_YLIM = (float(np.floor(np.nanmin(_qall) * 2) / 2),
               float(np.ceil(np.nanmax(_qall) * 2) / 2))
    print(f"MFC y-axis  : {MFC_YLIM[0]:.1f} ~ {MFC_YLIM[1]:.1f} (x1e-5 kg m-2 s-1)")
    print(f"q850 y-axis : {QV_YLIM[0]:.1f} ~ {QV_YLIM[1]:.1f} (g kg-1)")

    FIG_W = 17.8
    LEFT, RIGHT, WSPACE = 0.10, 0.96, 0.38
    w_frac = (RIGHT - LEFT) / (k + (k - 1) * WSPACE)
    aspect = ((float(lat.max()) - float(lat.min()))
              / (float(lon.max()) - float(lon.min())))
    mh = w_frac * FIG_W * aspect
    STRIP_RATIO = 0.46
    strip_in = mh * STRIP_RATIO / (1.0 + STRIP_RATIO)
    prof_in = mh - strip_in
    CBAR_IN = 0.31
    CBAR_TXT = 0.58
    TXT_H = 0.42
    PAD = 0.10

    TOP_M = 0.03 * mh + TXT_H
    GAP_MAP = 0.10 * mh + TXT_H + PAD
    GAP_CBAR = 0.12
    TITLE_IN = 0.03 * prof_in + TXT_H
    ROW_IN = 0.42 * strip_in + TXT_H + PAD
    BOT_M = 0.14
    fig_h = 2.0 * mh + (TOP_M + GAP_MAP + CBAR_IN + CBAR_TXT + GAP_CBAR
                        + TITLE_IN + ROW_IN + CBAR_IN + CBAR_TXT + BOT_M)
    print(f"Layout: map height={mh:.2f} in, strip height={strip_in:.2f} in, "
          f"canvas={FIG_W:.1f}x{fig_h:.2f} in")

    def y_in(inch):

        return 1.0 - inch / fig_h

    fig = plt.figure(figsize=(FIG_W, fig_h))
    grid_top = fig.add_gridspec(1, k, wspace=WSPACE, left=LEFT, right=RIGHT,
                                top=y_in(TOP_M), bottom=y_in(TOP_M + mh))

    grp_top_in = TOP_M + mh + GAP_MAP + CBAR_IN + CBAR_TXT + GAP_CBAR + TITLE_IN
    grid_bot = fig.add_gridspec(1, k, wspace=WSPACE, left=LEFT, right=RIGHT,
                                top=y_in(grp_top_in), bottom=y_in(grp_top_in + mh))

    for kk in range(k):
        ax = fig.add_subplot(grid_top[0, kk], projection=ccrs.PlateCarree())
        draw_map(ax)
        ax.set_extent([float(lon.min()), float(lon.max()),
                       float(lat.min()), float(lat.max())], crs=ccrs.PlateCarree())
        cf = ax.contourf(lon, lat, ivts[kk], levels=mflev, cmap="Blues",
                         extend="both", transform=ccrs.PlateCarree())
        zlev = np.arange(5700, 5960, 30)
        cs = ax.contour(lon, lat, ztots[kk], levels=zlev, colors="gray",
                        linewidths=1.0, transform=ccrs.PlateCarree())
        ax.clabel(cs, fontsize=CONTOUR_LABEL_FS, inline=True, fmt="%d")
        q = ax.quiver(lon[sl], lat[sl], uas[kk][sl, sl], vas[kk][sl, sl],
                      scale=QUIVER_SCALE_FIG02, width=0.0022, color="black",
                      headwidth=4, headlength=7,
                      transform=ccrs.PlateCarree())
        ax.plot([CI_BOX[0], CI_BOX[1], CI_BOX[1], CI_BOX[0], CI_BOX[0]],
                [CI_BOX[2], CI_BOX[2], CI_BOX[3], CI_BOX[3], CI_BOX[2]],
                color="purple", linewidth=2.0, transform=ccrs.PlateCarree())
        ax.text(0.02, 1.03, f"({chr(97 + kk)})", transform=ax.transAxes,
                fontsize=PANEL_TAG_FS, fontweight="normal", va="bottom", ha="left")

        m_lat = (lat >= CI_BOX[2]) & (lat <= CI_BOX[3])
        m_lon = (lon >= CI_BOX[0]) & (lon <= CI_BOX[1])
        ivt_region_mean = float(np.nanmean(ivts[kk][np.ix_(m_lat, m_lon)]))
        print(f"  CT{kk+1} regional mean IVT = {ivt_region_mean:.2f} kg m-1 s-1")
        print(f"  CT{kk+1} regional mean T2  = {t2_means[kk+1]:.2f} degC")
        ax.text(0.03, 0.96,
                f"mean IVT = {ivt_region_mean:.0f} kg m$^{{-1}}$ s$^{{-1}}$\n"
                f"mean T2 = {t2_means[kk+1]:.1f} °C",
                transform=ax.transAxes, fontsize=TICK_LABEL_FS, ha="left", va="top",
                bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="0.6", alpha=0.85))
        ax.set_title(f"P{kk+1}  ({n_days[kk]/552*100:.1f}%)", fontsize=TITLE_FS)
        ax.text(0.5, -0.10, "Longitude", transform=ax.transAxes,
                ha="center", va="top", fontsize=AXIS_LABEL_FS)
        ax.text(-0.12, 0.5, "Latitude", transform=ax.transAxes,
                ha="center", va="center", rotation=90, fontsize=AXIS_LABEL_FS)
        gl = ax.gridlines(draw_labels=True, linewidth=0.3, alpha=0.4, linestyle="--")
        gl.top_labels = False
        gl.right_labels = False
        gl.xlabel_style = {"size": TICK_LABEL_FS}
        gl.ylabel_style = {"size": TICK_LABEL_FS}
        gl.xformatter = LongitudeFormatter()
        gl.yformatter = LatitudeFormatter()

    for kk in range(k):
        ct_no = kk + 1
        sub_om = (om[om["ct"] == ct_no]
                  .pivot_table(index="level", columns="hour_lst", values="val")
                  .reindex(index=p_om, columns=hrs))
        g_mfc = mfc[mfc["ct"] == ct_no].set_index("hour_lst").reindex(hrs)
        g_q = q850[q850["ct"] == ct_no].set_index("hour_lst").reindex(hrs)

        gsub = grid_bot[0, kk].subgridspec(2, 1, height_ratios=[1.0, STRIP_RATIO],
                                           hspace=0.0)
        axp = fig.add_subplot(gsub[0])
        axm = fig.add_subplot(gsub[1], sharex=axp)
        axq = axm.twinx()

        cfo = axp.contourf(hrs, p_om, sub_om.values, levels=om_levels,
                           cmap=OMEGA_CMAP, extend="both")

        axp.set_ylim(float(p_om.max()), float(p_om.min()))
        axp.set_yticks([l for l in PRESS_LEVELS_TICK if p_om.min() <= l <= p_om.max()])
        axp.set_xticks(np.arange(0, 24, 3))
        axp.set_xlim(0, 23)
        axp.set_ylabel("Pressure (hPa)", fontsize=AXIS_LABEL_FS)
        axp.tick_params(labelsize=TICK_LABEL_FS)
        axp.tick_params(labelbottom=False)
        axp.set_title(f"P{ct_no}", fontsize=TITLE_FS)
        axp.text(0.0, 1.03, f"({chr(99 + kk)})", transform=axp.transAxes,
                 fontsize=PANEL_TAG_FS, fontweight="normal", va="bottom", ha="left")

        gv_m = g_mfc["val"].values
        axm.axhline(0, color="0.55", linewidth=0.8, linestyle=":")
        axm.fill_between(hrs, 0, gv_m, color="0.82", linewidth=0)
        axm.plot(hrs, gv_m, color=MFC_COLOR, linewidth=1.8)
        axm.set_ylim(*MFC_YLIM)
        _mt = [t for t in (-1, 0, 1, 2, 3, 4) if MFC_YLIM[0] <= t <= MFC_YLIM[1]]
        axm.set_yticks(_mt)

        axm.set_yticklabels([str(t) if t in (-1, 0, 2) else "" for t in _mt])
        axm.set_xticks(np.arange(0, 24, 3))
        axm.set_xlim(0, 23)

        axm.set_xlabel("Time (LST)", fontsize=AXIS_LABEL_FS, labelpad=10)
        axm.set_ylabel("MFC\n($10^{-5}$ kg m$^{-2}$ s$^{-1}$)",
                       fontsize=AXIS_LABEL_FS, color=MFC_COLOR, labelpad=8)
        axm.tick_params(labelsize=TICK_LABEL_FS)
        axm.grid(True, alpha=0.3, linewidth=0.6, linestyle="--")

        gv_q = g_q["val"].values
        axq.plot(hrs, gv_q, color=QV_COLOR, linewidth=2.0,
                 marker="s", markersize=3.5)
        axq.set_ylim(*QV_YLIM)
        _qt = [t for t in np.arange(np.floor(QV_YLIM[0]), QV_YLIM[1] + 0.5, 1.0)
               if QV_YLIM[0] <= t <= QV_YLIM[1]]
        axq.set_yticks(_qt)
        axq.set_yticklabels([f"{t:g}" if i % 2 == 0 else ""
                             for i, t in enumerate(_qt)])
        axm.text(1.10, 0.5, "q$_{850}$\n(g kg$^{-1}$)",
                 transform=axm.transAxes, rotation=270, ha="center", va="center",
                 multialignment="center", fontsize=AXIS_LABEL_FS, color=QV_COLOR)
        axq.tick_params(axis="y", labelsize=TICK_LABEL_FS, colors=QV_COLOR, pad=1)
        axq.spines["right"].set_color(QV_COLOR)

        for a in (axp, axm):
            for spine in a.spines.values():
                spine.set_linewidth(1.2)

    cb_w = 0.56
    cb_h = CBAR_IN / fig_h

    def cbar_bottom(top_inch):

        return 1.0 - (top_inch + CBAR_IN) / fig_h

    cticks = [0, 60, 120, 180, 240, 300, 360, 420, 480]
    _ivt_bot = cbar_bottom(TOP_M + mh + GAP_MAP)
    cax = fig.add_axes([0.22, _ivt_bot, cb_w, cb_h])
    cb_ivt = fig.colorbar(cf, cax=cax, orientation="horizontal", ticks=cticks)
    cb_ivt.ax.tick_params(labelsize=TICK_LABEL_FS)
    cb_ivt.set_label("IVT (kg m$^{-1}$ s$^{-1}$)", fontsize=AXIS_LABEL_FS)
    ax.quiverkey(q, 0.855, _ivt_bot + 0.5 * cb_h, 5, "5 m s$^{-1}$", labelpos="E",
                 coordinates="figure", fontproperties={"size": TICK_LABEL_FS})

    om_cbar_ticks = [t for t in om_levels if abs(t % 2) < 1e-6]
    pb0 = grid_bot[0, 0].get_position(fig)
    pb1 = grid_bot[0, k - 1].get_position(fig)
    cb_x = 0.5 * (pb0.x0 + pb1.x1) - 0.5 * cb_w
    _om_bot = cbar_bottom(grp_top_in + mh + ROW_IN)
    cb = fig.colorbar(cfo, orientation="horizontal", ticks=om_cbar_ticks,
                      cax=fig.add_axes([cb_x, _om_bot, cb_w, cb_h]))
    cb.ax.tick_params(labelsize=TICK_LABEL_FS)
    cb.set_label(r"$\omega$ ($10^{-2}$ Pa s$^{-1}$)", fontsize=AXIS_LABEL_FS)

    fig.savefig(OUT_PNG, dpi=200)
    plt.close(fig)
    print(f"fig02: {OUT_PNG}")

def main():
    ap = argparse.ArgumentParser(
        description="fig02 bottom row: pressure-LST profile (omega) + MFC/q850 strips")
    ap.add_argument("--plot-only", action="store_true",
                    help="Redraw from cached CSV only, without reading raw data")
    args = ap.parse_args()

    ct = pd.read_csv(CT_CSV, encoding="utf-8-sig")
    n_days = {kk: int((ct["circulation_type"] == kk).sum()) for kk in (1, 2)}
    n_days_list = [n_days[1], n_days[2]]

    if args.plot_only:
        if not PROFILE_CSV.exists():
            raise SystemExit(f"[plot-only] missing cache: {PROFILE_CSV}")
        profile = pd.read_csv(PROFILE_CSV, encoding="utf-8-sig")
        print(f"* Using cache: {PROFILE_CSV}")
    else:
        profile = build_profile()
    t2_means = mean_t2_by_ct()
    plot_fig02(profile, n_days_list, t2_means)

if __name__ == "__main__":
    main()
