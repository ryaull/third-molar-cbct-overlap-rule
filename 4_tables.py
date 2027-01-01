"""Rebuild every number in the paper from results/predictions.csv. No training or images needed."""
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from common import bootstrap_blocks, interval, TARGETS

D = pd.read_csv("results/predictions.csv", float_precision="round_trip")
y, num, n = D.contact.values, D.file.values, len(D)
B = bootstrap_blocks(num)
RULES = {"Overlap rule, automatic outlines": "auto_overlap", "Overlap rule, hand-drawn outlines": "hand_overlap",
         "Overlap rule, released feature": "released_overlap"}
SETS = ["radiograph + automatic outlines", "radiograph + hand outlines", "radiograph only"]
rule = {k: D[c].values == 1 for k, c in RULES.items()}
prob = {k: np.stack([D[f"{k}|prob|{s}"].values for s in (1, 2, 3)]) for k in SETS}
scan = {(k, t): np.stack([D[f"{k}|scan at {t}|{s}"].values == 1 for s in (1, 2, 3)]) for k in SETS for t in TARGETS}
pct = lambda f: "{:.1f} ({:.1f} to {:.1f})".format(*[100 * v for v in interval(f, n, B)])
num3 = lambda f: "{:.3f} ({:.3f} to {:.3f})".format(*interval(f, n, B))


def line(name, target, S):
    avg = lambda g: pct(lambda i: np.mean([g(s[i], y[i]) for s in S]))
    return {"method": name, "target": target, "sensitivity": avg(lambda s, l: s[l == 1].mean()), "specificity": avg(lambda s, l: 1 - s[l == 0].mean()),
            "scans avoided": avg(lambda s, l: 1 - s.mean()), "contact among cleared": avg(lambda s, l: (l[~s] == 1).mean())}


T1 = pd.DataFrame([line(k, "", [r]) for k, r in rule.items()] + [line("AI, " + k, t, scan[k, t]) for k in SETS for t in TARGETS])
T1.to_csv("results/table1.csv", index=False)
print(T1.to_string(index=False), "\n")


def avoided_at(k, r):
    """Scans avoided by model k when its cut-off is moved to match the sensitivity of rule r."""
    def f(i):
        s, out = r[i][y[i] == 1].mean(), []
        for p in prob[k]:
            c = np.sort(p[i][y[i] == 1])
            out.append((p[i] < c[int(np.floor((1 - s) * len(c) + 1e-9))]).mean())
        return np.mean(out)
    return f


auto, hand, rel = rule.values()
rows = []
for k, r, name in ((SETS[0], auto, "automatic"), (SETS[1], hand, "hand-drawn"), (SETS[2], auto, "automatic"), (SETS[0], rel, "released feature")):
    f = avoided_at(k, r)
    rows.append({"model": k, "rule": name, "AI avoids at the same sensitivity": pct(f), "AI minus rule, points": pct(lambda i: f(i) - (~r[i]).mean())})
M = pd.DataFrame(rows); M.to_csv("results/matched.csv", index=False); print(M.to_string(index=False), "\n")

auc = lambda k: (lambda i: np.mean([roc_auc_score(y[i], p[i]) for p in prob[k]]))
logit = lambda p: np.log(np.clip(p, 1e-4, 1 - 1e-4) / (1 - np.clip(p, 1e-4, 1 - 1e-4)))
rows = [{"model": k, "AUC": num3(auc(k)), "AUC where outlines overlap": num3(lambda i: auc(k)(i[auto[i]])),
         "Brier": num3(lambda i: np.mean([((p[i] - y[i]) ** 2).mean() for p in prob[k]])),
         "calibration slope": round(float(np.mean([LogisticRegression(C=1e6).fit(logit(p)[:, None], y).coef_[0, 0] for p in prob[k]])), 2)} for k in SETS]
A = pd.DataFrame(rows); A.to_csv("results/discrimination.csv", index=False); print(A.to_string(index=False))
print("AUC, hand minus automatic:", num3(lambda i: auc(SETS[1])(i) - auc(SETS[0])(i)), "\n")


def spec_at(k, s):
    def f(i):
        out = []
        for p in prob[k]:
            c = np.sort(p[i][y[i] == 1])
            out.append((p[i][y[i] == 0] < c[int(np.floor((1 - s) * len(c)))]).mean())
        return np.mean(out)
    return f


R = pd.DataFrame([{"reader": r, "sensitivity": a, "radiologist specificity": b, "AI specificity": pct(spec_at(SETS[0], a / 100))}
                  for r, a, b in (("Radiologist 1", 85.80, 50.13), ("Radiologist 2", 93.35, 50.65))])
R.to_csv("results/table2.csv", index=False); print(R.to_string(index=False), "\n")

early = num <= 1330
f = avoided_at(SETS[0], auto)
print("Without the last 148 files: AUC", num3(lambda i: auc(SETS[0])(i[early[i]])), "| AI minus rule, points", pct(lambda i: f(i[early[i]]) - (~auto[i[early[i]]]).mean()))

rows = []
for t in np.arange(.02, .51, .02):
    nb = lambda d: (d & (y == 1)).mean() - t / (1 - t) * (d & (y == 0)).mean()
    rows.append({"threshold": round(t, 2), "scan every tooth": nb(np.ones(n, bool)), "overlap rule": nb(auto),
                 "AI": np.mean([nb(p >= t) for p in prob[SETS[0]]]), "AI, radiograph only": np.mean([nb(p >= t) for p in prob[SETS[2]]])})
pd.DataFrame(rows).to_csv("results/decision_curve.csv", index=False)
