import hashlib
import json
import math
from pathlib import Path

import mlx.core as mx
import mlx.optimizers as optim
import numpy as np

from paths import RECORDS, checksum_path
from prepare import transform

DIMS = (128, 5000, 9904, 5000, 64, 5000, 9904, 5000, 128)
SHAPES = [(b, a) for a, b in zip(DIMS, DIMS[1:])]
SEED = 713
BATCH = 512
EPOCHS = 4


def network(x, layers):
    for w in layers[:-1]:
        h = x @ w.T
        x = h * mx.sigmoid(h)
    return x @ layers[-1].T


def forward(c, sigma, weights):
    z = c[:, :64] + 0.01 * network(c / sigma, weights[:4])
    residual = 0.05 * network(z / sigma[:64], weights[4:])
    base = mx.concatenate([z, mx.zeros_like(z)], axis=1)
    return z, base + residual


def loss(weights, c, sigma):
    _, d = forward(c, sigma, weights)
    return 1000 * mx.mean(mx.square(c - d))


def initial():
    mx.random.seed(SEED)
    return [mx.random.normal((b, a)) / math.sqrt(a) for b, a in SHAPES]


def save(stats, weights):
    tmp = Path("model.tmp")
    with tmp.open("wb") as f:
        f.write(b"LEDGER01")
        for a in (*stats, *weights):
            data = np.asarray(a, dtype="<f4")
            if not np.isfinite(data).all():
                raise ValueError("Nonfinite checkpoint")
            data.tofile(f)
    tmp.replace("model.bin")


def train():
    panel = np.load("panel.npz")
    stats = [panel[k] for k in ("scale", "mean", "std", "p", "sigma")]
    sigma = mx.array(stats[-1])
    train, valid = [mx.array(transform(panel[key], *stats[:3]) @ stats[3].T,
                             dtype=mx.float32) for key in ("train", "valid")]
    weights = initial()
    count = sum(w.size for w in weights)
    assert count == 200_000_000
    rng = np.random.default_rng(SEED)
    opt = optim.Adam(learning_rate=0.00012)
    step = mx.value_and_grad(loss)
    record = dict(seed=SEED, parameters=count, batch_size=BATCH, epochs=[],
                  initial_valid=loss(weights, valid, sigma).item() / 1000)
    print(record, flush=True)
    best = math.inf
    for epoch in range(1, EPOCHS + 1):
        perm = rng.permutation(len(train)).astype("i")
        total = 0
        lr = 0.00012 * (0.5 ** (epoch - 1))
        opt.learning_rate = lr
        for i in range(0, len(train), BATCH):
            x = train[mx.array(perm[i:i + BATCH])]
            err, grad = step(weights, x, sigma)
            weights = opt.apply_gradients({"layers": grad}, {"layers": weights})["layers"]
            mx.eval(weights, opt.state, err)
            total += err.item() * len(x)
            if i % (32 * BATCH) == 0:
                print(epoch, i, err.item() / 1000, flush=True)
        mse = loss(weights, valid, sigma).item() / 1000
        if not math.isfinite(total + mse):
            raise ValueError("Nonfinite loss")
        row = dict(epoch=epoch, lr=lr, train_online=total / (1000 * len(train)),
                   valid=mse)
        print(row, flush=True)
        record["epochs"].append(row)
        if mse < best:
            best = mse
            save(stats, weights)
            record["best_epoch"] = epoch
        (RECORDS / "training.json").write_text(json.dumps(record, indent=2) + "\n")
    with open("model.bin", "rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    checksum_path("model.bin").write_text(digest + "  model.bin\n")


if __name__ == "__main__":
    train()
