import json
import math
from pathlib import Path
import shutil
import tempfile

import mlx.core as mx
import mlx.optimizers as optim
import numpy as np

from paths import RECORDS, checksum_path
from forecast import CASES, MAGIC as DENSE_MAGIC, SEED, SHAPES, STATS, standard
from forecast_moe import (BAND_COUNT, CONTROL, COUNTS, EXPERT_BYTES, EXPERTS, MAGIC, MODEL,
                          examples, fit_cuts, route, stats_bytes, validation_split)
from train3b import write_json
from train_forecast import BATCH, MODEL as BASE, digest, forward, loss

RATES = (3e-5, 1.5e-5)


def read_weights(f):
    return [mx.array(np.fromfile(f, "<f4", a*b).reshape(a, b)) for a, b in SHAPES]


def save_weights(path, weights):
    with path.open("wb") as f:
        for w in weights:
            data = np.asarray(w, dtype="<f4")
            if not np.isfinite(data).all():
                raise ValueError("Nonfinite weight")
            data.tofile(f)
    if path.stat().st_size != EXPERT_BYTES:
        raise ValueError("Incomplete weights")


def fit(index, training, validation, cache):
    with BASE.open("rb") as f:
        f.seek(-EXPERT_BYTES, 2)
        weights = read_weights(f)
    rng = np.random.default_rng(SEED + 4000 + index)
    step = mx.value_and_grad(loss)
    opt = optim.Adam(learning_rate=RATES[0], bias_correction=True)
    vx, vy = map(mx.array, validation)

    def score():
        return mx.mean((forward(weights, vx) - vy)**2).item()

    record = dict(index=index, validation=len(vx), initial=score(), epochs=[])
    for epoch, ((x, y), rate) in enumerate(zip(training, RATES, strict=True), 1):
        opt.learning_rate = rate
        order = rng.permutation(len(x))
        total = 0
        for start in range(0, len(x), BATCH):
            rows = order[start:start+BATCH]
            err, grad = step(weights, mx.array(x[rows]), mx.array(y[rows]))
            weights = opt.apply_gradients({"layers": grad}, {"layers": weights})["layers"]
            mx.eval(weights, opt.state, err)
            del grad
            total += err.item() * len(rows)
        valid = score()
        if not math.isfinite(total + valid):
            raise ValueError("Nonfinite fit")
        result = dict(epoch=epoch, rows=len(x), steps=math.ceil(len(x) / BATCH),
                      loss=total / len(x), valid=valid)
        record["epochs"].append(result)
        print(index, result, flush=True)
        save_weights(cache / f"{index}-{epoch}.bin", weights)
    return record


def export(cache, records, calibration, header, cuts, model):
    n = sum(e["validation"] for e in records)
    scores = [sum(e["validation"] * e["epochs"][i]["valid"] for e in records) / n
              for i in range(len(RATES))]
    epoch = int(np.argmin(scores)) + 1
    print(model, "validation", scores, "selected", epoch, flush=True)
    x, y = calibration
    routes = route(x, cuts) if len(cuts) else np.zeros(len(x), int)
    errors = np.empty_like(y)
    files = []
    for i, expert in enumerate(records):
        path = cache / f"{expert['index']}-{epoch}.bin"
        files.append(path)
        expert["sha256"] = digest(path)
        with path.open("rb") as f:
            weights = read_weights(f)
        use = routes == i
        if not use.any():
            raise ValueError("Empty calibration route")
        errors[use] = np.abs(y[use] - np.array(forward(weights, mx.array(x[use]))))
        del weights
    if len({e["sha256"] for e in records}) != len(records):
        raise ValueError("Duplicate experts")
    bands = np.quantile(errors.reshape(len(CASES), -1, 128), .9, axis=1, method="higher")
    if not (np.isfinite(bands) & (bands > 0)).all():
        raise ValueError("Invalid calibration")
    tmp = model.with_suffix(".tmp")
    with tmp.open("wb") as f:
        f.write(header)
        bands.astype("<f4").tofile(f)
        cuts.astype("<f4").tofile(f)
        for path in files:
            with path.open("rb") as reader:
                shutil.copyfileobj(reader, f, 8 << 20)
    if tmp.stat().st_size != len(header) + 4*(BAND_COUNT + len(cuts)) + len(files)*EXPERT_BYTES:
        raise ValueError("Wrong model length")
    tmp.replace(model)
    checksum = digest(model)
    checksum_path(model).write_text(f"{checksum}  {model}\n")
    return dict(validation_mse=scores, selected_epoch=epoch, sha256=checksum, experts=records)


def train(cache):
    with np.load("forecast.npz") as panel:
        stats = {k: panel[k] for k in STATS}
        recent = standard(panel["train"][panel["train_year"] == 2023], stats)
        select, hold = validation_split(standard(panel["valid"], stats))
        source = str(panel["source"])
    base_hash = digest(BASE)
    base_record = json.loads((RECORDS / "training_forecast.json").read_text())
    if base_hash != base_record["model_sha256"] or source != base_record["source_manifest_sha256"]:
        raise ValueError("Dense checkpoint or source mismatch")
    header = stats_bytes(stats)
    with BASE.open("rb") as f:
        if f.read(8 + len(header)) != DENSE_MAGIC + header:
            raise ValueError("Training statistics differ")
    training = [examples(recent, stats, SEED + 3000 + 10*i, ("sparse", "single_year"))
                for i in range(len(RATES))]
    validation = examples(select, stats, SEED)
    cuts = fit_cuts(training[0][0])
    train_routes = [route(x, cuts) for x, _ in training]
    valid_routes = route(validation[0], cuts)
    print("Training", [np.bincount(r) for r in train_routes], "validation", np.bincount(valid_routes))
    record = dict(base_sha256=base_hash, source_manifest_sha256=source, batch=BATCH,
                  seed=SEED, rates=RATES, windows=len(recent), validation=len(select),
                  calibration=len(hold), counts=COUNTS, cuts=cuts.tolist(),
                  parameters=EXPERTS*EXPERT_BYTES//4, active_parameters=EXPERT_BYTES//4)
    experts = []
    for i in range(EXPERTS):
        subset = [(x[r == i], y[r == i]) for (x, y), r in zip(training, train_routes)]
        valid = [a[valid_routes == i] for a in validation]
        experts.append(fit(i, subset, valid, cache))
        mx.clear_cache()
    calibration = examples(hold, stats, SEED + 100)
    record["moe"] = export(cache, experts, calibration, MAGIC + header, cuts, MODEL)
    write_json((RECORDS / "training_forecast3b.json"), record)
    mx.clear_cache()
    dense = fit(EXPERTS, training, validation, cache)
    mx.clear_cache()
    record["control"] = export(cache, [dense], calibration, DENSE_MAGIC + header, np.array([]), CONTROL)
    write_json((RECORDS / "training_forecast3b.json"), record)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(dir=".", prefix=".forecast3b-") as cache:
        train(Path(cache))
