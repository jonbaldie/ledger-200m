import json
import math
from pathlib import Path
import shutil

import mlx.core as mx
import mlx.optimizers as optim
import numpy as np

from paths import RECORDS, checksum_path
from moe import (BASE_HEADER, EXPERT_BYTES, EXPERTS, HEADER, MAGIC, MODEL, STATS,
                 bounds, digest, fit_cuts, forward, read_weights, route, scores)
from train import BATCH, SEED

BASE = Path("model.bin")
CACHE = Path(".moe-cache")
RATES = (1.5e-5, 1e-5, 5e-6)


def write_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def fit_expert(index, rows, validation, sigma, interval, output):
    with BASE.open("rb") as f:
        f.seek(BASE_HEADER)
        weights = read_weights(f)
    rng = np.random.default_rng(SEED + index)
    train, valid = mx.array(rows), mx.array(validation)
    opt = optim.Adam(learning_rate=RATES[0], bias_correction=True)

    def loss(params, c):
        _, d = forward(c, sigma, params["layers"], interval)
        return 1000 * mx.mean(mx.square(c - d))

    step = mx.value_and_grad(loss)
    params = {"layers": weights}
    del weights
    before = loss(params, valid).item() / 1000
    history = []
    for lr in RATES:
        opt.learning_rate = lr
        total = 0
        order = rng.permutation(len(rows)).astype("i")
        for start in range(0, len(rows), BATCH):
            x = train[mx.array(order[start:start+BATCH])]
            err, grad = step(params, x)
            params = opt.apply_gradients(grad, params)
            mx.eval(params, opt.state, err)
            total += len(x) * err.item()
            del grad
        mse = loss(params, valid).item() / 1000
        if not math.isfinite(total + mse):
            raise ValueError(f"Expert {index} diverged")
        history.append(dict(rate=lr, train_online=total / (1000 * len(rows)), valid=mse))
        print(index, len(history), before, history[-1], flush=True)
    tmp = output.with_suffix(".tmp")
    with tmp.open("wb") as f:
        for w in params["layers"]:
            values = np.asarray(w, dtype="<f4")
            if not np.isfinite(values).all():
                raise ValueError(f"Invalid weights for expert {index}")
            values.tofile(f)
    if tmp.stat().st_size != EXPERT_BYTES:
        raise ValueError("Incomplete expert")
    tmp.replace(output)
    return dict(index=index, train=len(rows), valid=len(validation), initial_valid=before,
                epochs=history, sha256=digest(output))


def train():
    panel = np.load("panel.npz")
    base_hash = digest(BASE)
    if base_hash != checksum_path("model.bin").read_text().split()[0]:
        raise ValueError("Base digest mismatch")
    stats = b"".join(panel[k].astype("<f4").tobytes() for k in STATS)
    with BASE.open("rb") as f:
        if f.read(BASE_HEADER) != b"LEDGER01" + stats:
            raise ValueError("Panel and checkpoint differ")
    train, valid = scores(panel, "train"), scores(panel, "valid")
    cuts = fit_cuts(train)
    routes, val_routes = route(train, cuts), route(valid, cuts)
    sigma = mx.array(panel["sigma"])
    if len(np.unique(val_routes)) != EXPERTS:
        raise ValueError("Empty validation split")
    run = dict(base_sha256=base_hash, panel_sha256=digest(Path("panel.npz")),
               code_sha256={k: digest(Path(__file__).with_name(k)) for k in ("moe.py", "train3b.py", "train.py", "prepare.py")},
               seed=SEED, batch=BATCH, cuts=cuts.tolist())
    CACHE.mkdir(exist_ok=True)
    config = CACHE / "run.json"
    if config.exists():
        if json.loads(config.read_text()) != run:
            raise ValueError("Incompatible run in .moe-cache. Move it before restarting.")
    else:
        if any(CACHE.glob("[0-9][0-9].*")):
            raise ValueError("Missing run.json for existing experts. Move .moe-cache before restarting.")
        write_json(config, run)
    experts = []
    for i in range(EXPERTS):
        output = CACHE / f"{i:02}.bin"
        info = output.with_suffix(".json")
        expert = json.loads(info.read_text()) if info.exists() else None
        if (not expert or expert.get("index") != i or not output.exists()
                or output.stat().st_size != EXPERT_BYTES or digest(output) != expert.get("sha256")):
            expert = fit_expert(i, train[routes == i], valid[val_routes == i],
                                sigma, bounds(cuts, i), output)
            write_json(info, expert)
            mx.clear_cache()
        experts.append(expert)
    if len({e["sha256"] for e in experts}) != EXPERTS:
        raise ValueError("Repeated expert")
    tmp = MODEL.with_suffix(".tmp")
    with tmp.open("wb") as f:
        f.write(MAGIC + stats + cuts.astype("<f4").tobytes())
        for e in experts:
            with (CACHE / f"{e['index']:02}.bin").open("rb") as expert_file:
                shutil.copyfileobj(expert_file, f, 8 << 20)
    if tmp.stat().st_size != HEADER + EXPERTS * EXPERT_BYTES:
        raise ValueError("Wrong checkpoint size")
    tmp.replace(MODEL)
    model_hash = digest(MODEL)
    checksum_path(MODEL).write_text(f"{model_hash}  {MODEL}\n")
    mse = [sum(e["epochs"][j]["valid"] * e["valid"] for e in experts) / len(valid)
           for j in range(len(RATES))]
    write_json((RECORDS / "training3b.json"), dict(run, experts=experts, validation_mse=mse,
                                            model_sha256=model_hash))
    print("Validation", mse, flush=True)


if __name__ == "__main__":
    train()
