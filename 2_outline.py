"""Draw the tooth and canal outlines automatically. Each tooth is outlined by a network that never saw it."""
import sys, time
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
from sklearn.model_selection import StratifiedGroupKFold
from common import work, pretrained

DEV = "cuda" if torch.cuda.is_available() else "cpu"
EPOCHS, BATCH = 8, 16
z = np.load(work("prepared.npz"))
df = pd.read_pickle(work("table.pkl"))
y, num = df.Class.values, df.ImageNum.values
S = torch.from_numpy(np.stack([z["X"].astype("f4") / 255, z["T"].astype("f4"), z["K"].astype("f4")], 1))
S = F.interpolate(S, size=(160, 160), mode="bilinear", antialias=True)


def conv(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(True),
                         nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(True))


class UNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.e = pretrained("resnet18")
        self.e.reset_classifier(0)
        self.d4, self.d3, self.d2, self.d1 = conv(768, 128), conv(256, 64), conv(128, 48), conv(112, 32)
        self.out = nn.Conv2d(32, 2, 1)

    def forward(self, x):
        e = self.e
        a = e.act1(e.bn1(e.conv1(x.repeat(1, 3, 1, 1))))
        b = e.layer1(e.maxpool(a)); c = e.layer2(b); d = e.layer3(c); t = e.layer4(d)
        for block, skip in ((self.d4, d), (self.d3, c), (self.d2, b), (self.d1, a)):
            t = block(torch.cat([F.interpolate(t, size=skip.shape[-2:], mode="bilinear"), skip], 1))
        return F.interpolate(self.out(t), scale_factor=2, mode="bilinear")


def augment(x):
    n = len(x)
    ang = (torch.rand(n) - .5) * .35
    q = 1 + (torch.rand(n) - .5) * .25
    th = torch.zeros(n, 2, 3)
    th[:, 0, 0], th[:, 0, 1], th[:, 1, 0], th[:, 1, 1] = q * ang.cos(), -q * ang.sin(), q * ang.sin(), q * ang.cos()
    th[:, :, 2] = (torch.rand(n, 2) - .5) * .15
    x = F.grid_sample(x, F.affine_grid(th, x.shape, align_corners=False), padding_mode="border", align_corners=False)
    x[:, :1] = ((x[:, :1] - .5) * (1 + (torch.rand(n, 1, 1, 1) - .5) * .5) + .5 + (torch.rand(n, 1, 1, 1) - .5) * .25).clamp(0, 1)
    return x


norm = lambda x: (x - .45) / .225
folds = list(StratifiedGroupKFold(5, shuffle=True, random_state=0).split(y, y, num // 10))
todo = [int(a) for a in sys.argv[1:]] or range(5)            # e.g. "python 2_outline.py 0" runs one fold as a test
P = np.zeros((len(y), 2, 227, 227), "f2")
for f in todo:
    tr, te = folds[f]
    torch.manual_seed(f)
    t0, net, steps = time.time(), UNet().to(DEV, memory_format=torch.channels_last), EPOCHS * (len(tr) // BATCH)
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=.01)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=steps, pct_start=.2)
    for _ in range(EPOCHS):
        net.train()
        order = torch.from_numpy(tr)[torch.randperm(len(tr))]
        for k in range(len(tr) // BATCH):
            x = augment(S[order[k * BATCH:(k + 1) * BATCH]].clone()).to(DEV)
            p, g = net(norm(x[:, :1])), x[:, 1:]
            q = p.sigmoid()
            dice = (2 * (q * g).sum((2, 3)) + 1) / ((q + g).sum((2, 3)) + 1)
            loss = F.binary_cross_entropy_with_logits(p, g) + 1 - dice.mean()
            opt.zero_grad(); loss.backward(); opt.step(); sch.step()
    net.eval()
    with torch.inference_mode():
        for i in range(0, len(te), 32):
            j = te[i:i + 32]
            P[j] = F.interpolate(net(norm(S[j, :1].to(DEV))).sigmoid(), size=(227, 227), mode="bilinear").cpu().numpy()
    m, g = P[te] > .5, np.stack([z["T"][te], z["K"][te]], 1)
    d = 2 * (m & g).sum((2, 3)) / (m.sum((2, 3)) + g.sum((2, 3)))
    print(f"fold {f}: Dice tooth {d[:, 0].mean():.3f}, canal {d[:, 1].mean():.3f} ({time.time() - t0:.0f} s)", flush=True)
if len(todo) == 5:
    np.save(work("outlines.npy"), P)
