"""Read the CONTACT files, decode the tooth and canal masks, and mirror all teeth to face the same way.

The masks are JPEGs that do not all use the same grey levels, and the grey level alone does not say
which structure is the tooth. In one family of files the tooth:canal levels are 1:5, in the other 4:2,
with the overlap (if any) as a further level. The family is recognised from the levels present.
"""
import os
import numpy as np, pandas as pd
from PIL import Image
from scipy import ndimage as ndi
from common import DATA, work, largest

frames = []
for s in ("Train", "Test"):
    d = pd.read_excel(f"{DATA}/{s.lower()}ImageFeatures.xlsx")
    d["split"] = s
    frames.append(d)
df = pd.concat(frames, ignore_index=True)
read = lambda kind: np.stack([np.array(Image.open(f"{DATA}/{s}/{s} {kind} v2/{i}.jpg").convert("RGB"))[..., 0]
                              for s, i in zip(df.split, df.ImageNum)])
X, M = read("Images"), read("Labels")


def grey_levels(m):
    h = np.bincount(m.ravel(), minlength=256).astype(float)
    h[:20] = 0
    smooth, out = np.convolve(h, np.ones(7), "same"), []
    while len(out) < 4:
        p = int(smooth.argmax())
        if smooth[p] < 12:
            break
        w = np.arange(max(0, p - 4), min(256, p + 5))
        out.append((int(round((w * h[w]).sum() / max(h[w].sum(), 1))), int(h[w].sum())))
        smooth[max(0, p - 12):p + 13] = 0
    return {round(a / 5) * 5 for a, b in out if b > 1000}


def decode(m):
    levels, mm = grey_levels(m), ndi.median_filter(m, 3)
    if levels & {40, 50}:                                   # family A: tooth 1, canal 5, overlap 3
        side, u = "A", 51 if 50 in levels else 42.5
        a = np.abs(mm[..., None] - np.array([0, u, 3 * u, 5 * u])).argmin(-1)
        ov = ndi.binary_opening(a == 2)
        tooth, canal = (a == 1) | ov, (a == 3) | (a == 2)
    else:                                                   # family B: canal 2, tooth 4, overlap 6
        side, u = "B", {85: 42.5, 100: 51, 130: 64}[min(levels)]
        a = np.abs(mm[..., None] - np.array([0, 2 * u, 4 * u] + ([255] if u == 42.5 else []))).argmin(-1)
        ov = ndi.binary_opening(a == 3) if u == 42.5 else np.zeros(m.shape, bool)
        tooth, canal = (a == 2) | ov, (a == 1) | ov
    clean = lambda b: largest(ndi.binary_opening(b, iterations=2) | ov & b)
    return side, clean(tooth), clean(canal)


side, T, K = zip(*[decode(m) for m in M])
T, K, flip = np.stack(T), np.stack(K), np.array(side) == "A"
np.savez_compressed(work("original.npz"), X=X, T=T, K=K)    # only for the example figure
for A in (X, T, K):
    A[flip] = A[flip][:, :, ::-1].copy()
np.savez_compressed(work("prepared.npz"), X=X, T=T, K=K)
df.to_pickle(work("table.pkl"))
print(len(df), "teeth,", int(df.Class.sum()), "with contact; hand-drawn outlines overlap in", int((T & K).any((1, 2)).sum()))
