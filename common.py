"""Shared settings and helpers."""
import os
import numpy as np
import torch, timm
from scipy import ndimage as ndi

DATA = os.environ.get("CONTACT_DATA", "contact_data")  # unzipped Kaggle dataset
WORK = os.environ.get("WORK_DIR", "work")              # large intermediate files
TARGETS = [0.95, 0.98, 0.99]
os.makedirs(WORK, exist_ok=True)
os.makedirs("results", exist_ok=True)
os.makedirs("figures", exist_ok=True)


def work(name):
    return os.path.join(WORK, name)


def largest(mask):
    """Keep the largest connected region."""
    lab, n = ndi.label(mask)
    return lab == (1 + np.argmax(np.bincount(lab.ravel())[1:])) if n else mask


def pretrained(name):
    """ImageNet weights from timm (a1_in1k). Put NAME.pt state dicts in WEIGHTS_DIR to work offline."""
    folder = os.environ.get("WEIGHTS_DIR")
    if folder:
        net = timm.create_model(name, pretrained=False)
        net.load_state_dict(torch.load(os.path.join(folder, name + ".pt"), weights_only=True))
        return net
    return timm.create_model(name + ".a1_in1k", pretrained=True)


def bootstrap_blocks(num, n_boot=1000):
    """Resample blocks of ten consecutive file numbers (a stand-in for patients)."""
    rng = np.random.default_rng(0)
    block = num // 10
    ids = np.unique(block)
    members = [np.where(block == u)[0] for u in ids]
    return [np.concatenate([members[j] for j in rng.integers(0, len(ids), len(ids))]) for _ in range(n_boot)]


def interval(f, n, boots):
    """Estimate and 95% percentile interval of f(indices)."""
    v = [f(i) for i in boots]
    return f(np.arange(n)), np.percentile(v, 2.5), np.percentile(v, 97.5)
