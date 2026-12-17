import hashlib
import json
import math
from pathlib import Path

import mlx.core as mx
import mlx.optimizers as optim
import numpy as np

from paths import RECORDS, checksum_path
from calibrate_mask import calibrate_ranges
from masked import (CASES, MAGIC, SEED, SHAPES, STATS, condition, covariance, features,
                    scenario, standard, training_masks, validation_split)
from prepare import load_year, partition
from train import network

BATCH = 512
RATES = (0.0001, 0.000075, 0.00005, 0.000025)
RECENT_RATES = (0.0001, 0.0001, 0.000075, 0.00005, 0.000025, 0.0000125)
MODEL = Path("masked.bin")


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def forward(weights, inputs):
    z = network(inputs, weights[:4])
    return 0.3 * network(z, weights[4:])


def examples(x, known, cov, panel):
    base, sd = condition(x, known, cov)
    y = np.divide(x - base, sd, out=np.zeros_like(x), where=~known)
    weight = (~known) / (~known).sum(axis=1, keepdims=True)
    return tuple(mx.array(a, dtype=mx.float32) for a in (features(base, known, panel), y, weight))


def loss(weights, inputs, targets, weight):
    error = forward(weights, inputs) - targets
    return mx.mean(mx.sum(weight * (2 * mx.sqrt(1 + error**2) - 2), axis=1))


def mse(weights, data):
    inputs, targets, weight = data
    pred = forward(weights, inputs) if weights else 0
    return mx.mean(mx.sum(weight * (targets - pred)**2, axis=1)).item()


def read_best(path):
    with path.open("rb") as f:
        return [mx.array(np.fromfile(f, "<f4", a*b).reshape(a, b)) for a, b in SHAPES]


def fit(train, valid, cov, panel, record, best_path, recent=False):
    rng = np.random.default_rng(SEED + int(recent))
    known = np.vstack([scenario(case, len(valid), SEED + i) for i, case in enumerate(CASES)])
    validation = examples(np.tile(valid, (len(CASES), 1)), known, cov, panel)
    record["conditional_valid"] = mse(None, validation)
    if recent:
        weights = read_best(best_path)
        best = min(e["valid"] for e in record["epochs"])
        rates = RECENT_RATES
    else:
        mx.random.seed(SEED)
        weights = [mx.random.normal((a, b)) / math.sqrt(b) for a, b in SHAPES]
        best = math.inf
        rates = RATES
    assert sum(w.size for w in weights) == 200_000_000
    step = mx.value_and_grad(loss)
    opt = optim.Adam(learning_rate=rates[0], bias_correction=True)
    print("Conditional baseline", record["conditional_valid"], flush=True)
    for epoch, rate in enumerate(rates, len(record["epochs"]) + 1):
        opt.learning_rate = rate
        x = train[rng.permutation(len(train))]
        data = examples(x, training_masks(len(x), rng, group=4 if recent else 16), cov, panel)
        total = 0
        for start in range(0, len(x), BATCH):
            batch = [a[start:start+BATCH] for a in data]
            err, grad = step(weights, *batch)
            weights = opt.apply_gradients({"layers": grad}, {"layers": weights})["layers"]
            mx.eval(weights, opt.state, err)
            del grad
            total += err.item() * len(batch[0])
            if start % (BATCH * 32) == 0:
                print(epoch, start, err.item(), flush=True)
        score = mse(weights, validation)
        if not math.isfinite(total + score):
            raise ValueError("Nonfinite training result")
        row = dict(epoch=epoch, rate=rate, train_loss=total / len(x), valid=score)
        record["epochs"].append(row)
        print(row, flush=True)
        if score < best:
            best = score
            record["best_epoch"] = epoch
            with best_path.open("wb") as f:
                for w in weights:
                    np.asarray(w, dtype="<f4").tofile(f)


def recent_rows(panel):
    cert, raw, _ = load_year(2023)
    recent = raw[[partition(c) < 8 for c in cert]]
    np.testing.assert_array_equal(panel["train"][-len(recent):], recent)
    return len(recent)


def train_mask():
    panel = np.load("panel.npz")
    train = standard(panel, "train")
    valid = standard(panel, "valid")
    select, calibrate_ids = validation_split(panel)
    cov = covariance(train)
    record = dict(seed=SEED, batch=BATCH, parameters=200_000_000, train=len(train),
                  validation=len(select), calibration=len(calibrate_ids), epochs=[],
                  panel_sha256=digest(Path("panel.npz")))
    best = Path("masked-best.tmp")
    fit(train, valid[select], cov, panel, record, best)
    finish(panel, train, valid, cov, record, best)


def finish(panel, train, valid, cov, record, best):
    select, calibrate_ids = validation_split(panel)
    mx.clear_cache()
    n = recent_rows(panel)
    record["recent_rows"] = n
    record["recent_start_epoch"] = len(record["epochs"]) + 1
    record["recent_from_epoch"] = record["best_epoch"]
    fit(train[-n:], valid[select], cov, panel, record, best, recent=True)
    mx.clear_cache()
    weights = read_best(best)
    bands = calibrate_ranges(panel, cov, weights, valid[calibrate_ids], forward)
    assert bands.shape == (5, 128) and (bands > 0).all()
    tmp = MODEL.with_suffix(".tmp")
    with tmp.open("wb") as f:
        f.write(MAGIC)
        for item in [*(panel[k] for k in STATS), cov, bands, *weights]:
            values = np.asarray(item, dtype="<f4")
            if not np.isfinite(values).all():
                raise ValueError("Nonfinite model")
            values.tofile(f)
    tmp.replace(MODEL)
    record["model_sha256"] = digest(MODEL)
    checksum_path(MODEL).write_text(record["model_sha256"] + "  masked.bin\n")
    (RECORDS / "training_mask.json").write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    best.unlink()
    print(record, flush=True)


if __name__ == "__main__":
    train_mask()
