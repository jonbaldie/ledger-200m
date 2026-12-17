import json
from dataclasses import dataclass
from pathlib import Path

import mlx.core as mx
import numpy as np

from paths import SOURCE, checksum_path

import forecast
import forecast_moe
import masked
import moe
import train
import train_mask
from calibrate_mask import calibrate_ranges
from edit_weights import EXPERT_BYTES, LAYOUT, apply_patch, sha256
from prepare import load_year, partition


@dataclass
class Batch:
    inputs: np.ndarray | None
    target: np.ndarray
    base: np.ndarray
    scale: np.ndarray
    cases: tuple

    def loss(self, correction):
        active = self.scale > 0
        squared = (self.target - self.base - correction)**2
        return (squared * active).sum(1) / active.sum(1)


def examples(rows, task, stats, offset):
    if task is train:
        pc = (rows @ stats["p"].T).astype("f")
        return Batch(pc, pc, np.zeros_like(pc), np.ones_like(pc), ("complete",))
    known = np.vstack([task.scenario(c, len(rows), task.SEED + offset + i)
                       for i, c in enumerate(task.CASES)])
    full = np.tile(rows, (len(task.CASES), 1))
    if task is forecast:
        x, base, scale = forecast.inputs(full[:, :256], known, stats)
        return Batch(x, full[:, 256:], base[:, 256:], scale, task.CASES)
    base, scale = masked.condition(full, known, stats["cov"])
    return Batch(masked.features(base, known, stats), full, base, scale, task.CASES)


def load(f, shapes, audit=None):
    weights = []
    for rows, cols in shapes:
        w = np.fromfile(f, "<f4", rows * cols).reshape(rows, cols)
        if audit is not None:
            if not np.isfinite(w).all():
                raise ValueError("Nonfinite weights")
            audit["parameters"] += w.size
            audit["zero_rows"] += int((~w.any(1)).sum())
            audit["max_abs"] = max(audit["max_abs"], float(w.max()), -float(w.min()))
        weights.append(mx.array(w))
    return weights


def predict(path, task, stats, batch, audit=None):
    x = batch.inputs
    out = np.zeros_like(batch.target, dtype=float)
    with path.open("rb") as f:
        count, _, ncuts = LAYOUT[f.read(8)]
        header = path.stat().st_size - count * EXPERT_BYTES
        f.seek(header - 4 * ncuts)
        cuts = np.fromfile(f, "<f4", ncuts)
        gate = forecast_moe if task is forecast else moe
        routes = gate.route(x, cuts) if ncuts else np.zeros(len(x), int)
        for i in range(count):
            use = routes == i
            w = load(f, task.SHAPES, audit)
            data = mx.array(x[use])
            if task is train:
                args = data, mx.array(stats["sigma"]), w
                z, decoded = moe.forward(*args, moe.bounds(cuts, i)) if ncuts else train.forward(*args)
                batch.base[use, :64] = np.array(z)
                out[use] = np.array(decoded) - batch.base[use]
            else:
                out[use] = np.array(train_mask.forward(w, data)) * batch.scale[use]
            del w
        if f.read(1) or not np.isfinite(out).all():
            raise ValueError("Invalid network result")
    return out


def fit(batch, correction, codec):
    active = batch.scale > 0
    weight = active / active.sum(1, keepdims=True)
    cross = (weight * correction * (batch.target - batch.base)).sum(0)
    energy = (weight * correction**2).sum(0)
    global_gain = np.clip(cross.sum() / energy.sum(), 0, 2)
    groups = 128 if codec else 32
    energy = energy.reshape(-1, groups).sum(0)
    cross = cross.reshape(-1, groups).sum(0)
    penalty = .25 * energy.mean()
    grouped = np.clip((cross + penalty) / (energy + penalty), 0, 2)
    return {"global": np.full(128, global_gain, dtype="f"),
            "grouped": np.tile(grouped, 128 // groups).astype("f")}


def calibrate(path, task, stats, hold, gain):
    if task is train:
        return []
    if task is masked:
        with path.open("rb") as f:
            f.seek(-EXPERT_BYTES, 2)
            w = load(f, task.SHAPES)
        w[-1] = w[-1] * mx.array(gain[:, None])
        bands = calibrate_ranges(stats, stats["cov"], w, hold, train_mask.forward)
    else:
        batch = examples(hold, task, stats, 100)
        error = batch.target - batch.base - predict(path, task, stats, batch) * gain
        residual = np.abs(error / batch.scale).reshape(len(task.CASES), -1, 128)
        bands = np.quantile(residual, .9, axis=1, method="higher")
    return bands.astype("f").tolist()


def comparison(batch, before, after):
    a, b = (batch.loss(c).reshape(len(batch.cases), -1) for c in (before, after))
    cases = {k: [float(x.mean()), float(y.mean())] for k, x, y in zip(batch.cases, a, b)}
    a, b = a.mean(0), b.mean(0)
    draw = np.random.default_rng(42).integers(len(a), size=(5000, len(a)))
    gain = 100 * (1 - b[draw].mean(1) / a[draw].mean(1))
    return dict(banks=len(a), original_mse=float(a.mean()), edited_mse=float(b.mean()),
                reduction_pct=float(100 * (1 - b.mean() / a.mean())),
                bootstrap95_pct=np.percentile(gain, [2.5, 97.5]).tolist(), cases=cases)


def check_sources(years):
    for line in SOURCE.read_text().splitlines():
        digest, file = line.split()
        if int(Path(file).stem[:4]) in years and sha256(Path(file)) != digest:
            raise ValueError(f"FDIC source changed: {file}")


def held_out():
    check_sources(range(2021, 2026))
    raw = {y: load_year(y)[:2] for y in range(2021, 2026)}
    panel, windows = {}, {}
    for year, bucket in [(2023, 9), (2024, 8), (2025, 9)]:
        certs, rows = raw[year]
        keep = np.array([partition(i) == bucket for i in certs])
        panel[year] = rows[keep]
        years = [raw[y] for y in range(year - 2, year + 1)]
        common = np.intersect1d(certs[keep], np.intersect1d(years[0][0], years[1][0]))
        windows[year] = np.hstack([x[np.searchsorted(c, common)] for c, x in years])
    return panel, windows


def frozen_stats(path):
    with path.open("rb") as f:
        magic = f.read(8)
        _, bands, _ = LAYOUT[magic]
        width, inputs = (384, 256) if bands == 6 else (128, 128)
        stats = {k: np.fromfile(f, "<f4", width) for k in ("scale", "mean", "std")}
        stats["p"] = np.fromfile(f, "<f4", inputs**2).reshape(inputs, inputs)
        stats["sigma"] = np.fromfile(f, "<f4", inputs)
        if bands:
            stats["cov"] = np.fromfile(f, "<f4", width**2).reshape(width, width)
    return stats


def experiment(path, task, panel):
    print(path, "fitting", flush=True)
    original = checksum_path(path).read_text().split()[0]
    if sha256(path) != original:
        raise ValueError(path)
    stats = frozen_stats(path)
    valid = forecast.standard(panel[2024], stats)
    if task is masked:
        select, hold = (valid[i] for i in masked.validation_split({"valid": valid}))
    elif task is forecast:
        select, hold = forecast_moe.validation_split(valid)
    else:
        select, hold = np.random.default_rng(train.SEED).permutation(valid), None
    fit_rows, check_rows = np.array_split(select, 2)
    audit = dict(parameters=0, zero_rows=0, max_abs=0.)
    batch = examples(fit_rows, task, stats, 3000)
    corrections = predict(path, task, stats, batch, audit)
    candidates = fit(batch, corrections, task is train)
    check = examples(check_rows, task, stats, 4000)
    ref = predict(path, task, stats, check)
    losses = {k: float(check.loss(ref * g).mean()) for k, g in candidates.items()}
    choice = min(losses, key=losses.get)
    losses["original"] = float(check.loss(ref).mean())
    gain = candidates[choice]
    patch = dict(original_sha256=original, audit=audit, fit_banks=len(fit_rows),
                 check_banks=len(check_rows), check_mse=losses, choice=choice,
                 gain=gain.tolist(), bands=calibrate(path, task, stats, hold, gain))
    print(path, choice, losses, flush=True)
    edited = apply_patch(path, patch)
    patch["edited_sha256"] = sha256(edited)
    for year, seed in [(2025, 1000), (2023, 5000)]:
        batch = examples(forecast.standard(panel[year], stats), task, stats, seed)
        before = predict(path, task, stats, batch)
        after = predict(edited, task, stats, batch)
        np.testing.assert_allclose(after, before * gain, atol=1e-5, rtol=1e-4)
        score = comparison(batch, before, after)
        print(path, year, score["reduction_pct"], score["bootstrap95_pct"], flush=True)
        patch[str(year)] = score
    return patch


def main():
    panel, windows = held_out()
    results = {}
    for task, files in [(train, ("model", "model3b")), (masked, ("masked",)),
                        (forecast, ("forecast", "forecast_control", "forecast3b"))]:
        for name in files:
            path = Path(name + ".bin")
            results[path.name] = experiment(path, task, windows if task is forecast else panel)
            mx.clear_cache()
    Path("edits/weight-edits.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
