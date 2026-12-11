


## Repository structure

```
.
├── scripts/
│   ├── fig01_plot.py  … fig10_plot.py     # main-text figures (Figures 1–10)
│   ├── figS01_plot.py … figS05_plot.py    # supplementary figures (Figures S1–S5)
│   └── hcfcalc.f90                        # Fortran routine computing the HCF diagnostics
└── data/
    ├── *.csv                              # cached statistics used by the plotting scripts
    └── composites.nc                      # circulation-type composite fields for Figure 1
```

Generated figures are written to `images/`, which is created automatically on the first run.

## Requirements

Python 3.9 or newer, with:

```
numpy
pandas
xarray
scipy
matplotlib
cartopy
geopandas
```

Reading NetCDF input also requires a backend for `xarray` (`netCDF4` or `h5netcdf`).
The Fortran routine is stand-alone; any Fortran 90 compiler (e.g. `gfortran`) can build it,
for example:


## Configuration

Every script reads the project root from `DIFFMFC_OUT` (default: the repository root) and
expects the data in `<root>/data` and the figures in `<root>/images`.

```bash
export DIFFMFC_OUT=/path/to/this/repository
```

Inputs that are not redistributed here are configured through environment variables:

| Variable | Used by | Content |
| --- | --- | --- |
| `DIFFMFC_CI_CSV` | fig03, fig04, fig05 | CI attribute table (2018–2023) |
| `DIFFMFC_OMEGA_DIR` | fig01, figS03 | ERA5 vertical velocity (monthly NetCDF or JJA archives) |
| `DIFFMFC_Q_DIR` | fig01 | ERA5 specific humidity |
| `DIFFMFC_MFC_DIR` | fig01 | MFC fields |
| `DIFFMFC_T2_DIR` | fig01 | ERA5 2-m temperature |
| `DIFFMFC_CAPE_DIR` | figS03 | ERA5 CAPE |
| `DIFFMFC_LSM` | fig01, figS03 | land–sea mask NetCDF |
| `DIFFMFC_AREA_MAX` | fig05 | maximum CI area (km²), default `1000` |

The defaults of these paths are placeholders (`/path/to/...`); set them to the actual
locations of the ERA5 data before running the scripts that need them.

## Figure scripts

Run the scripts from the repository root. Main-text figures:

| Script | Output | Content |
| --- | --- | --- |
| `fig01_plot.py` | `fig01_z500_wspd_omega_qv_mfc.png` | 500-hPa geopotential height and wind speed composites, pressure–local-time omega profiles, precipitable water and moisture flux convergence |
| `fig02_plot.py` | `fig02_env_box_by_circulation.png` (plus `_subset`, `_pdf`, `_pdf_subset`) | daily-mean environmental variables by circulation type (CAPE, K-index, CIN, PW, PBL, LCL; subset version adds LCLd and 1000–500 hPa shear) |
| `fig03_plot.py` | `fig03_lat_bjt_diurnal_hourly.png` | latitude–BJT diurnal cycle of hourly CI frequency by circulation type |
| `fig04_plot.py` | `fig04c_violin_by_circulation.png`, `fig04c_p95_ci_appendix.png` | ET, VIL and CRmax distributions by circulation type and CI stage, with P95 bootstrap confidence intervals |
| `fig05_plot.py` | `fig05_env_ci_scatter_subset_shear1000_500.png` | daily CI counts versus environmental variables, with the developing ratio |
| `fig06_plot.py` | `fig06_env_correlation_by_circulation_deseason_shear1000_500.png` | deseasonalized environmental correlation matrices by circulation type |
| `fig07_plot.py` | `fig07_logistic_coefficients_three_variables_shear1000_500.png` | logistic-regression coefficients for the probability of CI development |
| `fig08_plot.py` | `fig08_hcf_ct_ci_violin_4groups.png` | HCF variables (θdef, BCL, SHdef, LHdef) by circulation type and CI stage |
| `fig09_plot.py` | `fig09_hcf_eadv_ct_ci_groups.png` | Eadv distribution and the fraction of sensible- and latent-heat-limited samples |
| `fig10_plot.py` | `fig10_ci_stage_cdf_qdiff_<var-set>_<suffix>.png` | CDFs and quantile differences between developing and declining CI |

Supplementary figures:

| Script | Output | Content |
| --- | --- | --- |
| `figS01_plot.py` | `figS01_ci_hcf_match_schematic.png` | schematic of the CI–HCF grid matching procedure |
| `figS02_plot.py` | `figS02_k_selection_metrics.png` | K-selection metrics for the circulation typing (silhouette, CH, DB, elbow) |
| `figS03_plot.py` | `figS03_cape_omega850_lat_bjt_heatmap.png` | CAPE and 850-hPa omega latitude–BJT heat maps |
| `figS04_plot.py` | `figS04_radar_env_deseason_pearson_shear1000_500.png` | deseasonalized radar–environment Pearson correlations |
| `figS05_plot.py` | `figS05_ci_sh_lh_ef_lcl_scatter.png` | relationships between SH–PBL, PW–PBL, EF–LCL and LH–LCL |

## Running the scripts

```bash
export DIFFMFC_OUT=/path/to/this/repository

python scripts/fig01_plot.py
python scripts/fig02_plot.py
python scripts/fig03_plot.py --plot-only     # redraw from the cached statistics
python scripts/fig04_plot.py
python scripts/fig05_plot.py
python scripts/fig06_plot.py
python scripts/fig07_plot.py
python scripts/fig08_plot.py --csv data/hcf_ci_grid_dedup_4vars_ct_lst12_18.csv
python scripts/fig09_plot.py --matched data/hcf_ci_grid_dedup_4vars_ct_lst12_18.csv \
                             --out-csv data/eadv_ci_4groups_summary.csv
python scripts/fig10_plot.py
python scripts/figS01_plot.py
python scripts/figS02_plot.py
python scripts/figS03_plot.py --plot-only
python scripts/figS04_plot.py
python scripts/figS05_plot.py --matched data/hcf_ci_grid_dedup_4vars_ct_lst12_18.csv \
                              --sh-pbl data/ci_sh_pbl_pairs_lst12_18_lag1h.csv \
                              --lh-dir /path/to/era5/LH \
                              --lcl-dir /path/to/era5/LCL \
                              --out-csv data/ci_sh_lh_ef_lcl_pairs_lst12_18_lag1h.csv \
                              --combined-ef
```

`fig08_plot.py`, `fig09_plot.py` and `figS05_plot.py` take the sample table and the NetCDF
directories on the command line; the CI–HCF matched tables and the paired flux tables are
produced by the preceding HCF/CI matching and sampling steps and are therefore not shipped
with this repository.

## Data provided

`data/` contains the cached statistics needed by the default code paths:

- circulation typing: `circulation_types_jja_2018_2023.csv`, `circulation_typing_metrics.csv`
- Figure 1: `composites.nc`, `fig02_profile_omega_qv_mfc.csv`, `fig02_t2_mean.csv`
- environmental daily means: `env_daily_by_circulation.csv`, `env_ci_scatter_by_ct.csv`
- CI diurnal statistics: `ci_diurnal_by_circulation_hourly.csv`, `ci_lat_bjt_diurnal_hourly.csv`
- CAPE/omega heat-map statistics: `cape_omega850_lat_bjt_heatmap.csv`
- HCF stage statistics: `{cape,shdef,lhdef}_stage_{cdf,quantile_diff}_lst12_18.csv`
- violin statistics: `violin_p95_ci_by_circulation.csv`

Raw ERA5 fields, the radar CI attribute table and the HCF grid files are not included
because of their size; see the availability statement of the manuscript.

## Notes

- Statistics are computed for JJA 2018–2023 over 110–120°E, 30–40°N.
- P1/P2 denote the two circulation types; "Developing"/"Declining" denote the CI stages.
- Scripts write their outputs to `images/` and their intermediate tables to `data/`.


