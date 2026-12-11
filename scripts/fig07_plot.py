#!/usr/bin/env python

import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import norm

plt.rcParams["font.weight"] = "normal"
plt.rcParams["axes.titleweight"] = "normal"
plt.rcParams["axes.labelweight"] = "normal"

BASE_DIR = Path(os.environ.get(
    "DIFFMFC_OUT", Path(__file__).resolve().parents[1]))
IN_CSV = BASE_DIR / "data" / "env_ci_scatter_by_ct.csv"
OUT_CSV = BASE_DIR / "data" / "logistic_coefficients_four_variables.csv"
OUT_PNG = BASE_DIR / "images" / "fig07_logistic_coefficients_four_variables.png"
VARIABLES = ["CAPE", "K-index", "LCL", "PBL"]
VARIABLE_LABELS = {name: name for name in VARIABLES}
CT_COLORS = {1: "#d93f2d", 2: "#2f6fa3"}
FIG_WIDTH = 10.0
LINE_WIDTH = 2.8
MARKER_EDGE_WIDTH = 2.0
MARKER_SIZE = 7
AXIS_LABEL_SIZE = 17
TICK_LABEL_SIZE = 14
SIGNIFICANCE_NOTE = "* p < 0.05, ** p < 0.01, *** p < 0.001"

def fit_grouped_binomial(sub):
    cols = VARIABLES + ["CI_Developing", "CI_Declining"]
    d = sub[cols].apply(pd.to_numeric, errors="coerce").dropna().copy()
    d["total"] = d["CI_Developing"] + d["CI_Declining"]
    d = d[d["total"] > 0].copy()
    means = d[VARIABLES].mean()
    stds = d[VARIABLES].std(ddof=0)
    standardized = (d[VARIABLES] - means) / stds
    x = np.column_stack([np.ones(len(d)), standardized.to_numpy(dtype=float)])
    y = d["CI_Developing"].to_numpy(dtype=float)
    n = d["total"].to_numpy(dtype=float)

    def nll(beta):
        eta = x @ beta
        return float(np.sum(n * np.logaddexp(0.0, eta) - y * eta))

    def gradient(beta):
        return x.T @ (n * expit(x @ beta) - y)

    fit = minimize(nll, np.zeros(x.shape[1]), jac=gradient, method="BFGS",
                   options={"gtol": 1e-8, "maxiter": 2000})
    beta = fit.x
    probability = expit(x @ beta)
    fisher = x.T @ ((n * probability * (1.0 - probability))[:, None] * x)
    covariance = np.linalg.pinv(fisher)
    se = np.sqrt(np.diag(covariance))
    zvalue = beta / se
    pvalue = 2.0 * norm.sf(np.abs(zvalue))

    rows = []
    for i, name in enumerate(["Intercept"] + VARIABLES):
        rows.append({
            "parameter": name,
            "coefficient": beta[i],
            "std_error": se[i],
            "z": zvalue[i],
            "p": pvalue[i],
            "ci95_low": beta[i] - 1.96 * se[i],
            "ci95_high": beta[i] + 1.96 * se[i],
            "odds_ratio": np.exp(beta[i]),
            "odds_ratio_ci95_low": np.exp(beta[i] - 1.96 * se[i]),
            "odds_ratio_ci95_high": np.exp(beta[i] + 1.96 * se[i]),
            "n_days": len(d),
            "n_ci": int(n.sum()),
            "converged": bool(fit.success or np.linalg.norm(gradient(beta)) < 1e-4),
        })
    scale = pd.DataFrame({"parameter": VARIABLES,
                          "original_mean": means.values,
                          "original_std": stds.values})
    return pd.DataFrame(rows).merge(scale, on="parameter", how="left")

def significance(pvalue):
    if pvalue < 0.001:
        return "***"
    if pvalue < 0.01:
        return "**"
    if pvalue < 0.05:
        return "*"
    return ""

def plot_coefficients(result):
    fig, ax = plt.subplots(figsize=(FIG_WIDTH, 5.8))
    positions = np.arange(len(VARIABLES))
    offsets = {1: -0.13, 2: 0.13}
    for ct in (1, 2):
        sub = result[(result["circulation_type"] == ct) &
                     result["parameter"].isin(VARIABLES)].set_index(
                         "parameter").loc[VARIABLES]
        coef = sub["coefficient"].to_numpy()
        low = sub["ci95_low"].to_numpy()
        high = sub["ci95_high"].to_numpy()
        ax.errorbar(coef, positions + offsets[ct],
                    xerr=[coef - low, high - coef], fmt="o",
                    markersize=MARKER_SIZE,
                    capsize=5, elinewidth=LINE_WIDTH, capthick=LINE_WIDTH,
                    markeredgewidth=MARKER_EDGE_WIDTH, linewidth=LINE_WIDTH,
                    color=CT_COLORS[ct], label=f"P{ct}")
        for i, pvalue in enumerate(sub["p"].to_numpy()):
            mark = significance(pvalue)
            if mark:
                ax.text(high[i] + 0.02, positions[i] + offsets[ct], mark,
                        va="center", ha="left", fontsize=13,
                        color=CT_COLORS[ct])
    ax.axvline(0, color="#555555", linewidth=1.1, linestyle="--")
    labels = [VARIABLE_LABELS.get(name, name) for name in VARIABLES]
    ax.set_yticks(positions, labels)
    ax.invert_yaxis()
    ax.set_xlabel("Standardized logistic regression coefficient", fontsize=AXIS_LABEL_SIZE)
    ax.set_ylabel("Environmental parameter", fontsize=AXIS_LABEL_SIZE)
    ax.tick_params(axis="both", labelsize=TICK_LABEL_SIZE)
    ax.grid(axis="x", alpha=0.3, linewidth=0.6)
    ax.legend(frameon=False, fontsize=14)
    ax.text(0.0, 1.03, SIGNIFICANCE_NOTE,
            transform=ax.transAxes, fontsize=12, ha="left")
    fig.tight_layout()
    fig.savefig(OUT_PNG, dpi=200, bbox_inches="tight")
    plt.close(fig)

def main():
    if not IN_CSV.exists():
        raise FileNotFoundError(f"Missing input data: {IN_CSV}")
    df = pd.read_csv(IN_CSV, encoding="utf-8-sig")
    outputs = []
    for ct in (1, 2):
        coefficient = fit_grouped_binomial(df[df["type"] == ct])
        coefficient.insert(0, "circulation_type", ct)
        outputs.append(coefficient)
    result = pd.concat(outputs, ignore_index=True)
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")
    plot_coefficients(result)
    selected = result[result["parameter"].isin(VARIABLES)]
    print(selected[["circulation_type", "parameter", "coefficient", "p",
                    "odds_ratio"]].to_string(index=False))
    print(f"Coefficient table: {OUT_CSV}")
    print(f"Figure: {OUT_PNG}")

VARIABLES = ["CAPE", "K-index", "LCLd", "Shear1000-500"]
VARIABLE_LABELS = {name: name for name in VARIABLES}
VARIABLE_LABELS["Shear1000-500"] = r"Shear$_{1000-500}$"
OUT_CSV = BASE_DIR / "data" / "logistic_coefficients_three_variables_shear1000_500.csv"
OUT_PNG = BASE_DIR / "images" / "fig07_logistic_coefficients_three_variables_shear1000_500.png"
FIG_WIDTH, LINE_WIDTH, MARKER_EDGE_WIDTH, MARKER_SIZE = 8.5, 4.0, 2.5, 8
AXIS_LABEL_SIZE, TICK_LABEL_SIZE = 15, 14
SIGNIFICANCE_NOTE = "* p < 0.05"

def significance(pvalue):
    return "*" if pvalue < 0.05 else ""

def main():
    if not IN_CSV.exists():
        raise FileNotFoundError(f"Missing input data: {IN_CSV}")
    df = pd.read_csv(IN_CSV, encoding="utf-8-sig")
    df["LCLd"] = df["PBL"] - df["LCL"]
    outputs = []
    for ct in (1, 2):
        coefficient = fit_grouped_binomial(df[df["type"] == ct])
        coefficient.insert(0, "circulation_type", ct)
        outputs.append(coefficient)
    result = pd.concat(outputs, ignore_index=True)
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")
    plot_coefficients(result)
    selected = result[result["parameter"].isin(VARIABLES)]
    print(selected[["circulation_type", "parameter", "coefficient", "p", "odds_ratio"]].to_string(index=False))
    print(f"Coefficient table: {OUT_CSV}")
    print(f"Figure: {OUT_PNG}")

if __name__ == "__main__":
    main()
