import json
import math
from pathlib import Path

import mlx.core as mx
import mlx.optimizers as optim
import numpy as np

from paths import RECORDS, checksum_path
from forecast import CASES, MAGIC, SEED, SHAPES, STATS, inputs, scenario, standard, training_masks
from train_mask import digest, forward

MODEL = Path("forecast.bin")
BEST = Path("forecast-best.tmp")
BATCH = 768
RATES = (1e-4, 7.5e-5, 4e-5)
RECENT = (1e-4, 1e-4, 7.5e-5, 5e-5, 2.5e-5, 1.25e-5)


def examples(rows, known, stats):
    x, base, sd = inputs(rows[:, :256], known, stats)
    return mx.array(x), mx.array((rows[:, 256:] - base[:, 256:]) / sd, dtype=mx.float32)


def loss(weights, x, y):
    err = forward(weights, x) - y
    return mx.mean(2 * mx.sqrt(1 + err**2) - 2)


def read_best():
    with BEST.open("rb") as f:
        return [mx.array(np.fromfile(f, "<f4", a * b).reshape(a, b)) for a, b in SHAPES]


def fit(weights, train, validation, stats, record, rates, recent=False):
    rng = np.random.default_rng(SEED + int(recent))
    opt = optim.Adam(learning_rate=rates[0], bias_correction=True)
    step = mx.value_and_grad(loss)
    vx, vy = validation
    best = min((r["valid"] for r in record["epochs"]), default=math.inf)
    for epoch, rate in enumerate(rates, 1 + len(record["epochs"])):
        opt.learning_rate = rate
        rows = train[rng.permutation(len(train))]
        known = training_masks(len(rows), rng, group=4 if recent else 16)
        x, y = examples(rows, known, stats)
        total = 0
        for start in range(0, len(rows), BATCH):
            end = min(start + BATCH, len(rows))
            err, grad = step(weights, x[start:end], y[start:end])
            weights = opt.apply_gradients({"weights": grad}, {"weights": weights})["weights"]
            mx.eval(weights, opt.state, err)
            del grad
            total += err.item() * (end - start)
            if start % (16 * BATCH) == 0:
                print(epoch, start, err.item(), flush=True)
        score = mx.mean((forward(weights, vx) - vy)**2).item()
        if not math.isfinite(total + score):
            raise ValueError("Nonfinite training result")
        row = dict(epoch=epoch, rate=rate, train_loss=total / len(rows), valid=score)
        record["epochs"].append(row)
        print(row, flush=True)
        if score < best:
            record["best_epoch"] = epoch
            best = score
            with BEST.open("wb") as f:
                for w in weights:
                    np.asarray(w, dtype="<f4").tofile(f)


def calibrate(weights, rows, stats):
    bands = []
    for index, case in enumerate(CASES):
        known = scenario(case, len(rows), SEED + 100 + index)
        x, y = examples(rows, known, stats)
        errors = np.abs(np.array(y - forward(weights, x)))
        bands.append(np.quantile(errors, .9, axis=0, method="higher"))
    return np.stack(bands)


def train_forecast():
    with np.load("forecast.npz") as panel:
        stats = {k: panel[k] for k in STATS}
        train = standard(panel["train"], stats)
        valid = standard(panel["valid"], stats)
        recent = train[panel["train_year"] == 2023]
        source = str(panel["source"])
    select, hold = np.array_split(np.random.default_rng(SEED).permutation(len(valid)), 2)
    cases = ("paired", "latest", "sparse", "single_year", "partial")
    known = np.vstack([scenario(c, len(select), SEED + i) for i, c in enumerate(cases)])
    validation = examples(np.tile(valid[select], (len(cases), 1)), known, stats)
    baseline = mx.mean(validation[1]**2).item()
    print("Conditional validation", baseline, flush=True)
    mx.random.seed(SEED)
    weights = [mx.random.normal((a, b)) / math.sqrt(b) for a, b in SHAPES]
    count = sum(w.size for w in weights)
    assert count == 200_000_000
    record = dict(seed=SEED, batch=BATCH, parameters=count, train=len(train),
                  recent_rows=len(recent), validation=len(select), calibration=len(hold),
                  conditional_valid=baseline, epochs=[], source_manifest_sha256=source)
    fit(weights, train, validation, stats, record, RATES)
    del weights
    mx.clear_cache()
    record.update(recent_from_epoch=record["best_epoch"], recent_start_epoch=len(RATES) + 1)
    fit(read_best(), recent, validation, stats, record, RECENT, recent=True)
    mx.clear_cache()
    weights = read_best()
    bands = calibrate(weights, valid[hold], stats)
    assert bands.shape == (6, 128) and (bands > 0).all()
    tmp = MODEL.with_suffix(".tmp")
    with tmp.open("wb") as f:
        f.write(MAGIC)
        for item in [*(stats[k] for k in STATS), bands, *weights]:
            values = np.asarray(item, dtype="<f4")
            if not np.isfinite(values).all():
                raise ValueError("Nonfinite model")
            values.tofile(f)
    tmp.replace(MODEL)
    record["model_sha256"] = digest(MODEL)
    checksum_path(MODEL).write_text(record["model_sha256"] + "  forecast.bin\n")
    (RECORDS / "training_forecast.json").write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    BEST.unlink()
    print("Best epoch", record["best_epoch"], record["model_sha256"])


if __name__ == "__main__":
    train_forecast()
