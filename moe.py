import hashlib
from pathlib import Path

import mlx.core as mx
import numpy as np

from prepare import transform
from train import SHAPES, network

EXPERTS = 15
STATS = ("scale", "mean", "std", "p", "sigma")
MAGIC = b"LEDGER03"
EXPERT_BYTES = 4 * sum(rows * cols for rows, cols in SHAPES)
BASE_HEADER = 8 + 4 * (128 * 128 + 4 * 128)
HEADER = BASE_HEADER + 4 * (EXPERTS - 1)
MODEL = Path("model3b.bin")


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def scores(panel, split):
    x = transform(panel[split], *(panel[k] for k in STATS[:3]))
    return (x @ panel["p"].T).astype("f")


def fit_cuts(train):
    first = np.sort(train[:, 0].astype("d"))
    idx = np.rint(np.arange(1, EXPERTS) * len(train) / EXPERTS).astype(int)
    cuts = ((first[idx - 1] + first[idx]) / 2).astype("f")
    counts = np.bincount(route(train, cuts), minlength=EXPERTS)
    if np.ptp(counts) > 1:
        raise ValueError("Cannot split PC1 into balanced experts")
    return cuts


def route(rows, cuts):
    return np.searchsorted(cuts, rows[:, 0].astype("f"), side="right")


def bounds(cuts, i):
    lower = float(cuts[i - 1]) if i else -np.inf
    upper = float(np.nextafter(cuts[i], np.float32(-np.inf))) if i < len(cuts) else np.inf
    return lower, upper


def read_weights(f):
    return [mx.array(np.fromfile(f, "<f4", rows * cols).reshape(rows, cols))
            for rows, cols in SHAPES]


def forward(c, sigma, weights, interval):
    z = c[:, :64] + 0.01 * network(c / sigma, weights[:4])
    first = mx.clip(z[:, :1], *interval)
    z = mx.concatenate([first, z[:, 1:]], axis=1)
    residual = 0.05 * network(z / sigma[:64], weights[4:])
    return z, mx.concatenate([z, mx.zeros_like(z)], axis=1) + residual
