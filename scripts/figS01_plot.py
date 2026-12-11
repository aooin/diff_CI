#!/usr/bin/env python3

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle

GREEN = "#1f9d55"
GRAY = "#8b939e"
FILL = "#f0f1f3"
EDGE = "#9aa3ad"
GRIDC = "#5b6470"
INK = "#1f2328"

matplotlib.rcParams.update({
    "font.size": 13,
    "axes.linewidth": 1.0,
    "font.family": "DejaVu Sans",
})

fig = plt.figure(figsize=(7.6, 5.8), dpi=220)
ax = fig.add_axes([0.020, 0.030, 0.960, 0.940])
ax.set_xlim(-2.72, 2.72)
ax.set_ylim(-2.45, 1.62)
ax.set_aspect("equal", adjustable="box")
ax.axis("off")

for gx in (-2, -1, 0, 1, 2):
    for gy in (-1, 0, 1):
        ax.add_patch(Rectangle((gx - 0.5, gy - 0.5), 1.0, 1.0,
                               facecolor="none", edgecolor=EDGE,
                               linewidth=0.8, zorder=0))

for gx in (-2, -1, 0, 1, 2):
    for gy in (-1, 0, 1):
        if gx == 0 and gy == 0:
            continue
        ax.plot(gx, gy, "o", ms=5.5, color=GRIDC, zorder=1)

ax.add_patch(Rectangle((-0.5, -0.5), 1.0, 1.0, facecolor=FILL,
                       edgecolor=EDGE, linewidth=1.3, zorder=0))
ax.add_patch(Circle((0, 0), 0.50, facecolor="none", edgecolor=GREEN,
                    linewidth=1.7, linestyle=(0, (5, 4)), zorder=2))
ax.plot(0, 0, "o", ms=9, color=GRIDC, zorder=4)
ax.plot([0, 0.368], [0, 0.368], "-", color=GREEN, linewidth=1.1, zorder=3)

ax.plot([0, -0.16], [0, -0.24], "-", color=GREEN, linewidth=1.7, zorder=3)
ax.plot([0, 0.48], [0, -0.36], "--", color=GRAY, linewidth=1.7, zorder=3)
ax.plot(-0.16, -0.24, "o", ms=8, color=GREEN, zorder=5)
ax.plot(0.48, -0.36, "o", ms=8, color=GRAY, zorder=5)

ax.annotate("HCF grid point", xy=(-0.06, 0.06), xytext=(-1.95, 0.95),
            color=GRIDC, fontsize=13, ha="left", va="center",
            arrowprops=dict(arrowstyle="->", color=GRIDC, linewidth=1.2))
ax.text(0.44, 0.50, "matching radius", color=GREEN, fontsize=12.5, ha="left")
ax.text(-0.60, 0.62, "grid cell", color=GRIDC, fontsize=12.5, ha="right")
ax.text(-0.78, -0.26, "CI A", color=GREEN, fontsize=13, ha="right", va="center")
ax.text(0.68, -0.40, "CI B", color=GRAY, fontsize=13, ha="left", va="center")

ax.plot(-2.46, -1.92, "o", ms=8, color=GREEN)
ax.plot(-0.62, -1.92, "o", ms=8, color=GRAY)
ax.text(-2.28, -1.92, "CI A   matched",
        fontsize=12.5, color=INK, ha="left", va="center")
ax.text(-0.44, -1.92, "CI B   unmatched",
        fontsize=12.5, color=INK, ha="left", va="center")

out = ("/path/to/project/images/"
       "figS01_ci_hcf_match_schematic.png")
fig.savefig(out, bbox_inches="tight", facecolor="white")
print("saved:", out)
