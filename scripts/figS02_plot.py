#!/usr/bin/env python

import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BASE_DIR = Path(os.environ.get(
    "DIFFMFC_OUT", Path(__file__).resolve().parent.parent))

DATA_DIR = BASE_DIR / "data"
IMG_DIR = BASE_DIR / "images"
IMG_DIR.mkdir(parents=True, exist_ok=True)

m = pd.read_csv(DATA_DIR / "circulation_typing_metrics.csv")
k = m["k"].values

best_sil = m.loc[m["silhouette"].idxmax()]
best_ch = m.loc[m["ch"].idxmax()]
best_db = m.loc[m["davies_bouldin"].idxmin()]

wcss = m["inertia"].values
p1 = np.array([k[0], wcss[0]])
p2 = np.array([k[-1], wcss[-1]])
dist = np.abs(np.cross(p2 - p1, np.array([k, wcss]).T - p1)) / np.linalg.norm(p2 - p1)
elbow_i = int(np.argmax(dist))
best_el = int(k[elbow_i])

fig, axes = plt.subplots(1, 4, figsize=(18.0, 4.2))

ax = axes[0]
ax.plot(k, m["silhouette"], "o-", color="#1f77b4", lw=1.8, ms=6)
ax.axvline(best_sil["k"], color="red", ls="--", lw=1.2)
ax.annotate(f"best K={int(best_sil['k'])}",
            xy=(best_sil["k"], best_sil["silhouette"]),
            xytext=(0, 10), textcoords="offset points",
            ha="center", color="red", fontsize=11)
ax.set_xlabel("K"); ax.set_ylabel("Silhouette")
ax.set_title("(a) Silhouette  (higher = better)", fontsize=11)

ax = axes[1]
ax.plot(k, m["ch"], "o-", color="#2ca02c", lw=1.8, ms=6)
ax.axvline(best_ch["k"], color="red", ls="--", lw=1.2)
ax.annotate(f"best K={int(best_ch['k'])}",
            xy=(best_ch["k"], best_ch["ch"]),
            xytext=(0, 10), textcoords="offset points",
            ha="center", color="red", fontsize=11)
ax.set_xlabel("K"); ax.set_ylabel("Calinski-Harabasz")
ax.set_title("(b) Calinski-Harabasz  (higher = better)", fontsize=11)

ax = axes[2]
ax.plot(k, m["davies_bouldin"], "o-", color="#d62728", lw=1.8, ms=6)
ax.axvline(best_db["k"], color="red", ls="--", lw=1.2)
ax.annotate(f"best K={int(best_db['k'])}",
            xy=(best_db["k"], best_db["davies_bouldin"]),
            xytext=(0, -14), textcoords="offset points",
            ha="center", color="red", fontsize=11)
ax.set_xlabel("K"); ax.set_ylabel("Davies-Bouldin")
ax.set_title("(c) Davies-Bouldin  (lower = better)", fontsize=11)

ax = axes[3]
ax.plot(k, wcss, "o-", color="#9467bd", lw=1.8, ms=6)
ax.axvline(best_el, color="red", ls="--", lw=1.2)
ax.annotate(f"elbow K={best_el}",
            xy=(best_el, wcss[elbow_i]),
            xytext=(0, -18), textcoords="offset points",
            ha="center", color="red", fontsize=11)
ax.set_xlabel("K"); ax.set_ylabel("WCSS (inertia)")
ax.set_title("(d) Elbow  (bend = good)", fontsize=11)

for ax in axes:
    ax.set_xticks(k)
    ax.grid(alpha=0.3)

fig.suptitle("Objective K selection  (JJA 2018-2023, 552 days, Z500+UV850 direct K-means)",
             fontsize=13)
fig.tight_layout(rect=(0, 0, 1, 0.94))

out = IMG_DIR / "figS02_k_selection_metrics.png"
fig.savefig(out, dpi=200, bbox_inches="tight")
print("Written:", out)
print(f"Silhouette suggests K = {int(best_sil['k'])}  (Sil={best_sil['silhouette']:.3f})")
print(f"CH         suggests K = {int(best_ch['k'])}  (CH={best_ch['ch']:.0f})")
print(f"DB         suggests K = {int(best_db['k'])}  (DB={best_db['davies_bouldin']:.3f})")
print(f"Elbow suggests K = {best_el}  (WCSS={wcss[elbow_i]:.0f})")
