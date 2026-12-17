from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
import subprocess
import tempfile

import mlx.core as mx
import numpy as np

from paths import EXAMPLES, RECORDS, checksum_path
from fetch import FIELDS
from forecast import CASES, MAGIC as DENSE_MAGIC, SEED, SHAPES, STATS, inputs, scenario, standard
from forecast_moe import (BAND_COUNT, CONTROL, COUNTS, CUT_COUNT, EXPERT_BYTES, EXPERTS, MAGIC,
                          MODEL, buckets, examples, fit_cuts, route, stats_bytes, validation_split)
from prepare import transform
from train_forecast3b import BASE, digest, forward, write_json
from verify_forecast import check_panel, csv_rows, reduction, reject

MODELS = {"dense": BASE, "moe": MODEL, "control": CONTROL}


def check_training(panel, stats, record):
    original = json.loads((RECORDS / "training_forecast.json").read_text())
    check_panel(panel, original, stats)
    assert record["base_sha256"] == original["model_sha256"]
    assert record["source_manifest_sha256"] == original["source_manifest_sha256"]
    assert record["active_parameters"] == sum(a*b for a, b in SHAPES) == 200_000_000
    assert record["parameters"] == EXPERTS * record["active_parameters"] == 3_000_000_000
    assert tuple(record["counts"]) == COUNTS
    recent = standard(panel["train"][panel["train_year"] == 2023], stats)
    assert len(recent) == record["windows"]
    cuts = np.array(record["cuts"], dtype="f")
    experts = record["moe"]["experts"]
    assert len(experts) == len({e["sha256"] for e in experts}) == EXPERTS
    for epoch in range(len(record["rates"])):
        x, _ = examples(recent, stats, SEED + 3000 + 10*epoch, ("sparse", "single_year"))
        if epoch == 0:
            np.testing.assert_array_equal(cuts, fit_cuts(x))
        counts = np.bincount(route(x, cuts), minlength=EXPERTS)
        assert (counts > 0).all()
        np.testing.assert_array_equal(counts, [e["epochs"][epoch]["rows"] for e in experts])
        assert len(x) == record["control"]["experts"][0]["epochs"][epoch]["rows"]
    return cuts


def checked_weights(f, base, expected):
    base.seek(-EXPERT_BYTES, 2)
    sha = hashlib.sha256()
    changes, weights = [], []
    for a, b in SHAPES:
        w = np.fromfile(f, "<f4", a*b).reshape(a, b)
        assert np.isfinite(w).all()
        sha.update(w)
        if expected:
            changes.append(int(np.count_nonzero(w.ravel() != np.fromfile(base, "<f4", a*b))))
        weights.append(mx.array(w))
    if expected:
        assert sha.hexdigest() == expected and min(changes) > 0
    return weights, changes


def reference(name, stats, record, cuts, x, validation, calibration):
    path = MODELS[name]
    info = record.get(name)
    expected = info["sha256"] if info else record["base_sha256"]
    assert digest(path) == expected == checksum_path(path).read_text().split()[0]
    routed = name == "moe"
    header = (MAGIC if routed else DENSE_MAGIC) + stats_bytes(stats)
    output = np.empty((len(x), 128), dtype="f")
    groups = route(x, cuts) if routed else np.zeros(len(x), int)
    changes = []
    with path.open("rb") as f, BASE.open("rb") as base:
        assert f.read(len(header)) == header
        bands = np.fromfile(f, "<f4", BAND_COUNT).reshape(len(CASES), 128)
        assert (np.isfinite(bands) & (bands > 0)).all()
        if routed:
            np.testing.assert_array_equal(np.fromfile(f, "<f4", CUT_COUNT), cuts)
        for i in range(EXPERTS if routed else 1):
            sha = info["experts"][i]["sha256"] if info else None
            weights, changed = checked_weights(f, base, sha)
            changes.append(changed)
            rows = np.flatnonzero(groups == i)
            for start in range(0, len(rows), 768):
                idx = rows[start:start+768]
                output[idx] = np.array(forward(weights, mx.array(x[idx])))
            del weights
            mx.clear_cache()
        assert not f.read(1)
    split = len(validation)
    end = split + len(calibration)
    score = float(((output[:split] - validation)**2).mean())
    if info:
        assert info["selected_epoch"] == 1 + np.argmin(info["validation_mse"])
        np.testing.assert_allclose(score, min(info["validation_mse"]), atol=2e-5)
    residual = np.abs(output[split:end] - calibration).reshape(len(CASES), -1, 128)
    np.testing.assert_allclose(bands, np.quantile(residual, .9, axis=1, method="higher"), atol=2e-5)
    print(name, "verified weights, calibration and validation", score, flush=True)
    return output[end:], bands, dict(validation_scaled_mse=score, changed_per_matrix=changes)


def cli(path, lines, intervals=True):
    mode = "forecast-intervals" if intervals else "forecast"
    result = subprocess.run(["./ledger", mode, path], input=lines, text=True,
                            stdout=subprocess.PIPE, check=True)
    data = np.loadtxt(result.stdout.splitlines(), delimiter=",", ndmin=2)
    assert data.shape == (len(lines.splitlines()), 384 if intervals else 128)
    assert np.isfinite(data).all()
    print(path, mode, len(data), "rows", flush=True)
    return data


def check_cli(stats, lines, expected):
    reject("forecast", "?," * 255 + "?", MODEL)
    reject("forecast", "1," * 383 + "1", MODEL)
    reject("impute", "1," * 127 + "1", MODEL)
    header = 8 + len(stats_bytes(stats)) + 4 * BAND_COUNT
    with tempfile.NamedTemporaryFile() as bad, MODEL.open("rb") as f:
        bad.write(f.read(header))
        bad.flush()
        reject("forecast", lines, bad.name)
        bad.write(bytes(4 * CUT_COUNT))
        bad.truncate(MODEL.stat().st_size)
        bad.flush()
        reject("forecast", lines, bad.name)
    np.testing.assert_array_equal(cli(MODEL, lines, False), expected)


def metrics(error, point, low, high, target):
    fields = {}
    for i in (96, 99, 112, 114, 127):
        fields[FIELDS[i % 32]] = float(1000 * np.median(np.abs(point[:, i] - target[:, i])))
    return dict(mse=float(error.mean()), coverage_pct=float(100 * ((low <= target) & (target <= high)).mean()),
                median_width_usd=float(1000 * np.median(high - low)), december_median_abs_error_usd=fields)


def compare(errors):
    return {f"vs_{k}": reduction(errors["moe"], errors[k]) for k in ("dense", "control")}


def write_example(predictions, actual):
    with (EXAMPLES / "forecast3b.csv").open("w") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["quarter", "field", "dense_usd", "moe_usd", "control_usd", "actual_usd"])
        for i in range(128):
            values = [predictions[k][0, i] for k in MODELS] + [actual[i]]
            writer.writerow([i//32 + 1, FIELDS[i%32], *(f"{v*1000:.2f}" for v in values)])


def verify():
    panel = np.load("forecast.npz")
    stats = {k: panel[k] for k in STATS}
    record = json.loads((RECORDS / "training_forecast3b.json").read_text())
    published = json.loads((RECORDS / "evaluation_forecast.json").read_text())
    cuts = check_training(panel, stats, record)
    select, hold = validation_split(standard(panel["valid"], stats))
    vx, vy = examples(select, stats, SEED)
    cx, cy = examples(hold, stats, SEED + 100)
    raw = panel["test"]
    n = len(raw)
    assert n == published["test_banks"] == 431
    primary = n * len(CASES)
    masks = [scenario(c, n, SEED + 1000 + i) for i, c in enumerate(CASES)]
    masks.extend(scenario("sparse", n, SEED + 2000 + i) for i in range(5))
    known = np.vstack(masks)
    rows = np.tile(standard(raw, stats), (len(masks), 1))
    x, base, sd = inputs(np.where(known, rows[:, :256], np.nan), known, stats)
    target = rows[:, 256:]
    routes = route(x[:primary], cuts)
    counts = np.bincount(routes, minlength=EXPERTS)
    assert (counts > 0).all()
    order = np.argsort(routes, kind="stable")
    history = np.tile(raw[:, :256], (len(CASES), 1))
    lines = csv_rows(history[order], known[order])
    report = dict(banks=n, example_cert=int(panel["test_cert"][0]), expert_rows=counts.tolist(),
                  models={}, cases={}, repeated_sparse={})
    stacked = np.vstack((vx, cx, x))
    predictions, errors, repeats = {}, {}, {}
    target_stats = [stats[k][256:] for k in STATS[:3]]
    with ThreadPoolExecutor(max_workers=3) as pool:
        jobs = {k: pool.submit(cli, path, lines) for k, path in MODELS.items()}
        for name in MODELS:
            correction, bands, checks = reference(name, stats, record, cuts, stacked, vy, cy)
            expected = base[:, 256:] + sd * correction
            repeated = ((expected[primary:] - target[primary:])**2).mean(1).reshape(5, n)
            repeats[name] = repeated.mean(0)
            report["repeated_sparse"][name] = repeated.mean(1).tolist()
            predictions[name] = jobs[name].result()[np.argsort(order)]
            point, low, high = np.split(predictions[name], 3, axis=1)
            assert (low <= point).all() and (point <= high).all()
            radius = sd[:primary] * bands[buckets(known[:primary])]
            differences = []
            for values, sign in [(point, 0), (low, -1), (high, 1)]:
                diff = transform(values, *target_stats) - (expected[:primary] + sign * radius)
                differences.append(float(np.abs(diff).max()))
            checks["max_abs_parity_diff"] = max(differences)
            assert max(differences) < 2e-4
            report["models"][name] = checks
            errors[name] = ((transform(point, *target_stats) - target[:primary])**2).mean(1)
    for i, case in enumerate(CASES):
        index = slice(i*n, (i+1)*n)
        scores = {k: metrics(errors[k][index], *np.split(v[index], 3, axis=1), raw[:, 256:])
                  for k, v in predictions.items()}
        np.testing.assert_allclose(scores["dense"]["mse"], published["cases"][case]["model_mse"], atol=1e-9)
        scores.update(compare({k: a[index] for k, a in errors.items()}))
        report["cases"][case] = scores
        print(case, scores["vs_dense"], flush=True)
    np.testing.assert_allclose(report["repeated_sparse"]["dense"],
                               published["random_mask_repeats"]["model_mse_by_draw"], atol=1e-6)
    report["repeated_sparse"].update(compare(repeats))
    probe = order[np.cumsum(np.r_[0, counts[:-1]])]
    probe = np.r_[probe, probe[0]]
    check_cli(stats, csv_rows(history[probe], known[probe]), predictions["moe"][probe, :128])
    assert csv_rows(history[:1], known[:1]) == (EXAMPLES / "history.csv").read_text()
    write_example(predictions, raw[0, 256:])
    write_json((RECORDS / "evaluation_forecast3b.json"), report)


if __name__ == "__main__":
    verify()
