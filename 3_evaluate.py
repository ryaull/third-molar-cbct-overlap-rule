"""Train the contact models with nested cross-validation and save every held-out prediction and decision."""
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, torch
from PIL import Image
from scipy import ndimage as ndi
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from common import work, largest, pretrained, TARGETS

z = np.load(work("prepared.npz"))
X, Th, Kh = z["X"], z["T"], z["K"]
df = pd.read_pickle(work("table.pkl"))
y, num, n = df.Class.values, df.ImageNum.values, len(df)
P = np.load(work("outlines.npy"))
Ta, Ka = np.stack([largest(p[0] > .5) for p in P]), np.stack([largest(p[1] > .5) for p in P])
np.savez_compressed(work("auto_masks.npz"), T=Ta, K=Ka)
ROW = np.arange(227)


def shape_features(t, k):
    """20 measurements of the tooth (t) and canal (k) outlines; items 11 and 12 are the overlap centre."""
    ov, dt, dk = t & k, ndi.distance_transform_edt(~t), ndi.distance_transform_edt(~k)
    if ov.any():
        cen, gap = np.argwhere(ov).mean(0), 0
    else:
        s = dt + dk
        cen, gap = np.array(np.unravel_index(s.argmin(), s.shape), float), dt[k].min()
    ty, tx = np.where(t)
    ev, vec = np.linalg.eigh(np.cov(tx, ty))
    parts, inside, width = ndi.label(ov)[1], ndi.distance_transform_edt(t), ndi.distance_transform_edt(k).max(1)
    line = np.array([np.where(k[r])[0].mean() if k[r].any() else np.nan for r in ROW])
    beyond = np.nansum([(t[r] & (ROW < line[r])).sum() if not np.isnan(line[r]) else 0 for r in ROW])
    q, c = ~np.isnan(line), int(cen[0])
    return [ov.sum(), ov.sum() / t.sum(), ov.sum() / k.sum(), parts, gap, inside[k].max(), beyond / t.sum(), t.sum(), k.sum(),
            np.degrees(np.arctan2(vec[1, 1], vec[0, 1])) % 180, np.sqrt(ev[1] / ev[0]), cen[0], cen[1], np.median(width[width > 0]),
            width[max(0, c - 10):c + 11].max(), ty.max(), np.ptp(ty), np.ptp(tx), np.polyfit(ROW[q], line[q], 2)[0] * 1e3, ov.any(1).sum()]


net = pretrained("resnet50").eval()
MU, SD = torch.tensor([.485, .456, .406])[:, None, None], torch.tensor([.229, .224, .225])[:, None, None]
resize = lambda a: np.array(Image.fromarray(a).resize((224, 224), Image.BICUBIC))


def embed(images):
    out = []
    with torch.inference_mode():
        for b in range(0, n, 32):
            x = (torch.from_numpy(np.stack(images[b:b + 32])).float()[:, None].repeat(1, 3, 1, 1) / 255 - MU) / SD
            l3 = net.layer3(net.layer2(net.layer1(net.maxpool(net.act1(net.bn1(net.conv1(x)))))))
            out.append(torch.cat([l3.mean((2, 3)), net.layer4(l3).mean((2, 3))], 1).numpy())
    return np.concatenate(out)


def zoom(i, G, h=48):
    cy, cx = np.clip(np.round(G[i, 11:13]).astype(int), h, 226 - h)
    return X[i][cy - h:cy + h, cx - h:cx + h]


draw = lambda t, k: resize((t * 85 + k * 170).astype("uint8"))
Gh = np.array([shape_features(t, k) for t, k in zip(Th, Kh)])
Ga = np.array([shape_features(t, k) for t, k in zip(Ta, Ka)])
logistic = lambda: make_pipeline(StandardScaler(), PCA(100, random_state=0), LogisticRegression(C=.01, max_iter=2000))
forest = lambda: RandomForestClassifier(400, min_samples_leaf=5, max_features="sqrt", n_jobs=-1, random_state=0)
MODELS = {"shape_hand": (Gh, forest), "shape_auto": (Ga, forest),
          "mask_hand": (embed([draw(t, k) for t, k in zip(Th, Kh)]), logistic),
          "mask_auto": (embed([draw(t, k) for t, k in zip(Ta, Ka)]), logistic),
          "radiograph": (embed([resize(x) for x in X]), logistic),
          "zoom_hand": (embed([resize(zoom(i, Gh)) for i in range(n)]), logistic),
          "zoom_auto": (embed([resize(zoom(i, Ga)) for i in range(n)]), logistic)}
SETS = {"radiograph only": ["radiograph"],
        "radiograph + hand outlines": ["shape_hand", "mask_hand", "radiograph", "zoom_hand"],
        "radiograph + automatic outlines": ["shape_auto", "mask_auto", "radiograph", "zoom_auto"]}
print("features ready", flush=True)

logit = lambda p: np.log(np.clip(p, 1e-4, 1 - 1e-4) / (1 - np.clip(p, 1e-4, 1 - 1e-4)))
fit = lambda m, a, b: MODELS[m][1]().fit(MODELS[m][0][a], y[a]).predict_proba(MODELS[m][0][b])[:, 1]
split = lambda seed, lab, ids: StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(lab, lab, ids // 10)
average = lambda ps: np.mean([logit(p) for p in ps], 0)
prob = {k: np.zeros((3, n)) for k in SETS}
refer = {(k, t): np.zeros((3, n), bool) for k in SETS for t in TARGETS}
for s in range(3):
    for a, b in split(s, y, num):
        inner = {m: np.zeros(len(a)) for m in MODELS}
        for ia, ib in split(100 + s, y[a], num[a]):
            for m in MODELS:
                inner[m][ib] = fit(m, a[ia], a[ib])
        outer = {m: fit(m, a, b) for m in MODELS}
        for k, parts in SETS.items():
            pi, po = average([inner[m] for m in parts]), average([outer[m] for m in parts])
            prob[k][s, b] = LogisticRegression(C=1e6).fit(pi[:, None], y[a]).predict_proba(po[:, None])[:, 1]
            contact = np.sort(pi[y[a] == 1])                 # cut-offs come from training teeth only
            for t in TARGETS:
                refer[k, t][s, b] = po >= contact[int(np.floor((1 - t) * len(contact)))]
    print("repeat", s + 1, "of 3", flush=True)

out = {"file": num, "contact": y, "released_overlap": (df.DiscontinuityCanal.values > 0).astype(int),
       "hand_overlap": (Th & Kh).any((1, 2)).astype(int), "auto_overlap": (Ta & Ka).any((1, 2)).astype(int)}
for k in SETS:
    for s in range(3):
        out[f"{k}|prob|{s + 1}"] = prob[k][s]
        for t in TARGETS:
            out[f"{k}|scan at {t}|{s + 1}"] = refer[k, t][s].astype(int)
pd.DataFrame(out).to_csv("results/predictions.csv", index=False)
