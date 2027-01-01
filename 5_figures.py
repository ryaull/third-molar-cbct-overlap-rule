"""Draw Figures 2 and 3 from the files in results/. Figure 1 uses dataset images, so it is not stored here."""
import re
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve

plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
BLUE, GREY, RED, BROWN = "#0B6E99", "#666666", "#C2410C", "#A66000"
D, T = pd.read_csv("results/predictions.csv"), pd.read_csv("results/table1.csv")
y, AUTO, ONLY = D.contact.values, "radiograph + automatic outlines", "radiograph only"
nums = lambda s: [float(v) for v in re.findall(r"[\d.]+", s)]

fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 3.3), layout="constrained")
for k, mark, col, dx in ((AUTO, "o", BLUE, -.08), (ONLY, "s", GREY, .08)):
    v = np.array([nums(s) for s in T[T.method == "AI, " + k]["scans avoided"]])
    a.errorbar(np.arange(3) + dx, v[:, 0], [v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], fmt=mark, color=col, capsize=3, ms=5, label="AI, " + k)
    for x, w in enumerate(v):
        a.text(x + dx * 2, w[0], f"{w[0]:.1f}", ha="right" if dx < 0 else "left", va="center", color=col)
    f, t, _ = roc_curve(y, D[[f"{k}|prob|{s}" for s in (1, 2, 3)]].mean(axis=1))
    b.plot(100 * (1 - f), 100 * t, color=col, ls="-" if dx < 0 else "--", label="AI, " + k)
r = T.iloc[0]
o = nums(r["scans avoided"])
a.errorbar([3], [o[0]], [[o[0] - o[1]], [o[2] - o[0]]], fmt="D", color=BROWN, capsize=3, ms=5, label=r.method)
a.text(3.12, o[0], f"{o[0]:.1f}", va="center", color=BROWN)
a.set(xticks=range(4), xticklabels=["95%", "98%", "99%", f"Rule\n({nums(r.sensitivity)[0]}%)"], xlim=(-.6, 3.6), ylim=(0, 24),
      xlabel="Target sensitivity of the AI", ylabel="CBCT scans avoided (% of teeth)")
b.plot([50.13, 50.65], [85.80, 93.35], "^", color=RED, ms=7, label="Radiologists (published)")
b.text(52.5, 95.2, "2", color=RED, weight="bold"); b.text(46, 83.5, "1", color=RED, weight="bold")
b.plot(nums(r.specificity)[0], nums(r.sensitivity)[0], "D", color=BROWN, ms=6, label=r.method)
b.set(xlim=(0, 101), ylim=(40, 101.5), xlabel="Specificity (%)", ylabel="Sensitivity (%)")
a.legend(frameon=False, loc="upper right", fontsize=8); b.legend(frameon=False, loc="lower left", fontsize=8)
a.set_title("a", loc="left", weight="bold"); b.set_title("b", loc="left", weight="bold")
fig.savefig("figures/fig2_scans_avoided.png", dpi=300)

N = pd.read_csv("results/decision_curve.csv")
fig, a = plt.subplots(figsize=(4.6, 3.1), layout="constrained")
for k, col, ls in (("AI", BLUE, "-"), ("overlap rule", BROWN, "-."), ("AI, radiograph only", GREY, "--")):
    a.plot(100 * N.threshold, 100 * (N[k] - N["scan every tooth"]), color=col, ls=ls, label=k[0].upper() + k[1:])
a.axhline(0, color="k", lw=.9); a.text(49.5, -.25, "Scan every tooth", ha="right", va="top", fontsize=8)
a.set(xlim=(2, 50), ylim=(-1.3, 7.5), xlabel="Threshold probability of contact (%)", ylabel="Gain in net benefit over scanning\nevery tooth (per 100 teeth)")
a.legend(frameon=False, loc="upper left", fontsize=8)
fig.savefig("figures/fig3_decision_curve.png", dpi=300)
