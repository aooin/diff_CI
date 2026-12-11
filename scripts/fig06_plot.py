#!/usr/bin/env python

import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import pearsonr

BASE_DIR = Path(os.environ.get(
    "DIFFMFC_OUT", Path(__file__).resolve().parents[1]))
IN_CSV = BASE_DIR / "data" / "env_ci_scatter_by_ct.csv"
OUT_CSV = BASE_DIR / "data" / "env_correlation_by_circulation_deseason.csv"
OUT_PNG = BASE_DIR / "images" / "fig06_env_correlation_by_circulation_deseason.png"
VARIABLES = ["CAPE", "K-index", "CIN", "PW", "PBL", "LCL", "LCLd",
             "Shear850-500"]
VARIABLE_LABELS = {name: name for name in VARIABLES}
HALF_WINDOW = 20

def stars(p):
    return "*" if p < 0.05 else ""

def remove_seasonal_cycle(dates, values):
    doy = dates.dt.dayofyear.to_numpy()
    values = pd.to_numeric(values, errors="coerce").to_numpy(float)
    cycle = np.full(367, np.nan)
    for day in range(1, 367):
        distance = np.abs(doy - day)
        distance = np.minimum(distance, 366 - distance)
        sample = values[distance <= HALF_WINDOW]
        if np.isfinite(sample).any():
            cycle[day] = np.nanmean(sample)
    return values - cycle[doy]

def calculate(df):
    rows, matrices = [], {}
    for ct in (1, 2):
        sub = df[df["type"] == ct]
        nvar = len(VARIABLES)
        rmat = np.eye(nvar, dtype=float)
        pmat = np.zeros((nvar, nvar), dtype=float)
        for i, xname in enumerate(VARIABLES):
            for j, yname in enumerate(VARIABLES):
                pair = sub[[xname, yname]].dropna()
                if i == j:
                    r, p = 1.0, 0.0
                else:
                    r, p = pearsonr(pair[xname], pair[yname])
                rmat[i, j], pmat[i, j] = r, p
                if j >= i:
                    rows.append({"circulation_type": ct,
                                 "variable_1": xname,
                                 "variable_2": yname,
                                 "r": r, "p": p, "n": len(pair),
                                 "significance": stars(p) if i != j else ""})
        matrices[ct] = (rmat, pmat)
    return pd.DataFrame(rows), matrices

def plot(matrices):
    fig, axes = plt.subplots(1, 2, figsize=(18.5, 8.0))
    image = None
    for panel, ct in enumerate((1, 2)):
        ax = axes[panel]
        rmat, pmat = matrices[ct]
        masked = np.ma.masked_where(
            np.triu(np.ones_like(rmat, dtype=bool), k=1), rmat)
        cmap = plt.get_cmap("RdBu_r").copy()
        cmap.set_bad(alpha=0)
        image = ax.imshow(masked, vmin=-1, vmax=1, cmap=cmap,
                          interpolation="nearest")
        labels = [VARIABLE_LABELS.get(name, name) for name in VARIABLES]
        ax.set_xticks(range(len(VARIABLES)), labels,
                      rotation=45, ha="right", fontsize=17)
        ax.set_yticks(range(len(VARIABLES)), labels, fontsize=17)
        ax.set_title(f"P{ct}", fontsize=25, pad=14)
        ax.set_xticks(np.arange(-.5, len(VARIABLES), 1), minor=True)
        ax.set_yticks(np.arange(-.5, len(VARIABLES), 1), minor=True)
        ax.grid(which="minor", color="white", linewidth=1.5)
        ax.tick_params(which="minor", bottom=False, left=False)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        for i in range(len(VARIABLES)):
            for j in range(i + 1):
                mark = "" if i == j else stars(pmat[i, j])
                color = "white" if abs(rmat[i, j]) >= 0.55 else "black"
                ax.text(j, i, f"{rmat[i, j]:.2f}{mark}",
                        ha="center", va="center", fontsize=15, color=color)
        ax.text(-0.08, 1.04, f"({chr(97 + panel)})", transform=ax.transAxes,
                fontsize=23, ha="left", va="bottom")
    fig.subplots_adjust(left=0.07, right=0.88, bottom=0.14,
                        top=0.90, wspace=0.25)
    cax = fig.add_axes([0.91, 0.20, 0.018, 0.65])
    cbar = fig.colorbar(image, cax=cax)
    cbar.set_label("Pearson correlation coefficient", fontsize=19)
    cbar.ax.tick_params(labelsize=16)
    fig.text(0.5, 0.015, "* p < 0.05", ha="center", fontsize=17)
    fig.savefig(OUT_PNG, dpi=220, bbox_inches="tight")
    plt.close(fig)

def main():
    df = pd.read_csv(IN_CSV, encoding="utf-8-sig")
    df["date"] = pd.to_datetime(df["date"])
    df["type"] = pd.to_numeric(df["type"], errors="coerce")
    df["LCLd"] = (pd.to_numeric(df["PBL"], errors="coerce") -
                  pd.to_numeric(df["LCL"], errors="coerce"))
    for column in VARIABLES:
        df[column] = remove_seasonal_cycle(df["date"], df[column])
    table, matrices = calculate(df)
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")
    plot(matrices)
    print(f"Statistics table: {OUT_CSV}")
    print(f"Figure: {OUT_PNG}")

VARIABLES = ["CAPE", "K-index", "CIN", "PW", "PBL", "LCL", "LCLd", "Shear1000-500"]
VARIABLE_LABELS = {name: name for name in VARIABLES}
VARIABLE_LABELS["Shear1000-500"] = r"Shear$_{1000-500}$"
OUT_CSV = BASE_DIR / "data" / "env_correlation_by_circulation_deseason_shear1000_500.csv"
OUT_PNG = BASE_DIR / "images" / "fig06_env_correlation_by_circulation_deseason_shear1000_500.png"

if __name__ == "__main__":
    main()
