"""Draw Figure 1, a schematic of overlap and contact. It uses no patient images."""
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, PathPatch
from matplotlib.font_manager import fontManager
from matplotlib.path import Path

plt.rcParams.update({"font.size": 9, "font.family": "DejaVu Sans" if "Liberation Sans" not in {f.name for f in fontManager.ttflist} else "Liberation Sans"})
TOOTH, EDGE, NERVE, NEDGE, BONE = "#F3E3B3", "#8A6A12", "#9CCDE6", "#0B6E99", "#F4F4F4"


def smooth(points):
    """Closed smooth outline through the points (Catmull-Rom curve)."""
    p = np.array(points, float)
    n, verts, codes = len(p), [p[0]], [Path.MOVETO]
    for i in range(n):
        a, b, c, d = p[i - 1], p[i], p[(i + 1) % n], p[(i + 2) % n]
        verts += [b + (c - a) / 6, c - (d - b) / 6, c]
        codes += [Path.CURVE4] * 3
    return Path(verts, codes)


SIDE = [(-1.5, 6.9), (-.75, 7.25), (0, 6.95), (.75, 7.25), (1.5, 6.9), (1.65, 5.9), (1.35, 4.9), (1.25, 3.6), (1.0, 2.3), (.72, 2.05),
        (.5, 2.5), (.3, 3.7), (0, 4.25), (-.3, 3.7), (-.5, 2.5), (-.72, 2.05), (-1.0, 2.3), (-1.25, 3.6), (-1.35, 4.9), (-1.65, 5.9)]
FRONT = [(-1.15, 6.9), (-.55, 7.25), (0, 6.95), (.55, 7.25), (1.15, 6.9), (1.3, 5.9), (1.0, 4.9), (.72, 3.6), (.38, 2.4), (0, 2.05),
         (-.38, 2.4), (-.72, 3.6), (-1.0, 4.9), (-1.3, 5.9)]
R = .5                                                   # canal radius
CASES = [("a  Overlap with contact", 2.75, 1.0, "Scan"), ("b  Overlap without contact", 2.75, 1.95, "Scan"), ("c  No overlap", .95, 0, "No scan")]

fig, ax = plt.subplots(2, 3, figsize=(7.2, 5.3))
for j, (title, cy, cx, verdict) in enumerate(CASES):
    top, low = ax[0, j], ax[1, j]
    for a in (top, low):
        a.set(xlim=(-3, 3), ylim=(0, 7.7), xticks=[], yticks=[], aspect="equal", facecolor=BONE)
        for s in a.spines.values():
            s.set(color="#BBBBBB", linewidth=.8)
    top.add_patch(PathPatch(smooth(SIDE), fc=TOOTH, ec=EDGE, lw=1.4, zorder=2))
    top.axhspan(cy - R, cy + R, color=NERVE, alpha=.6, lw=0, zorder=3)
    for e in (cy - R, cy + R):
        top.axhline(e, color=NEDGE, lw=1.4, ls="--", zorder=4)
    low.add_patch(PathPatch(smooth(FRONT), fc=TOOTH, ec=EDGE, lw=1.4, zorder=2))
    low.add_patch(Circle((cx, cy), R, fc=NERVE, ec=NEDGE, lw=1.4, ls="--", zorder=3))
    top.set_title(title, loc="left", weight="bold", fontsize=9.5)
    low.set_xlabel(f"Overlap rule: {verdict.lower()}", fontsize=9.5, labelpad=6)
ax[1, 0].annotate("Touching", (.51, 2.62), (1.0, 1.15), ha="center", fontsize=8.5, arrowprops=dict(arrowstyle="-", lw=.9), zorder=6)
ax[1, 1].annotate("", (1.45, 2.75), (.5, 2.75), arrowprops=dict(arrowstyle="<->", lw=.9, shrinkA=0, shrinkB=0), zorder=6)
ax[1, 1].annotate("Gap", (.98, 2.68), (1.0, 1.15), ha="center", fontsize=8.5, arrowprops=dict(arrowstyle="-", lw=.9), zorder=6)
ax[0, 2].text(0, 5.7, "Tooth", ha="center", va="center", fontsize=8.5, zorder=6)
ax[0, 2].text(0, .95, "Canal", ha="center", va="center", fontsize=8.5, zorder=6)
ax[1, 2].annotate("", (-1.45, 4.3), (-2.85, 4.3), arrowprops=dict(arrowstyle="->", lw=1.1))
ax[1, 2].text(-2.85, 4.55, "X-ray\nbeam", fontsize=8.5, va="bottom")
ax[0, 0].set_ylabel("Panoramic view\n(from the side)", labelpad=8)
ax[1, 0].set_ylabel("Cross-section, as on CBCT\n(from the front)", labelpad=8)
fig.subplots_adjust(left=.085, right=.995, top=.945, bottom=.06, wspace=.05, hspace=.05)
fig.savefig("figures/fig1_schematic.png", dpi=300)
