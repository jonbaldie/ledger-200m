import csv
import json
import math
from pathlib import Path
import subprocess
import tempfile

import mlx.core as mx
import numpy as np

from paths import EXAMPLES, RECORDS, SOURCE, checksum_path
from fetch import FIELDS
from forecast import CASES, MAGIC, SEED, SHAPES, STATS, inputs, scenario, standard
from prepare import load_year, partition, transform
from train_forecast import MODEL, calibrate, digest, forward
from verify_mask import csv_rows, reduction


def check_panel(panel, record, stats):
    assert digest(SOURCE) == str(panel["source"]) == record["source_manifest_sha256"]
    for line in SOURCE.read_text().splitlines():
        expected, path = line.split()
        assert digest(Path(path)) == expected
    train, valid, test = (panel[s + "_cert"] for s in ("train", "valid", "test"))
    assert all(partition(c) < 8 for c in set(train))
    assert all(partition(c) == 8 for c in valid) and all(partition(c) == 9 for c in test)
    assert len(test) == len(set(test)) and len(valid) == len(set(valid))
    years, rows = panel["train_year"], panel["train"]
    assert len(rows) == len(train) == record["train"]
    assert set(years) == set(range(2012, 2024))
    assert (years == 2023).sum() == record["recent_rows"]
    for year in range(2010, 2026):
        certs, amounts, _ = load_year(year)
        lookup = dict(zip(certs, amounts))
        for offset in range(3):
            target = year + 2 - offset
            if not 2012 <= target <= 2025:
                continue
            if target <= 2023:
                keep = years == target
                ids, triples = train[keep], rows[keep]
            elif target == 2024:
                ids, triples = valid, panel["valid"]
            else:
                ids, triples = test, panel["test"]
            assert len(ids) == len(set(ids))
            np.testing.assert_array_equal(triples[:, offset*128:(offset+1)*128],
                                          [lookup[c] for c in ids])
    x = standard(rows, stats)
    np.testing.assert_allclose(x.mean(0), 0, atol=1e-5)
    np.testing.assert_allclose(x.std(0), 1, atol=1e-5)
    cov = x.T @ x / len(rows) + 1e-4 * np.eye(384)
    np.testing.assert_array_equal(stats["cov"], cov.astype("f"))
    return len(set(train))


def read_model(record, stats):
    assert digest(MODEL) == record["model_sha256"] == checksum_path(MODEL).read_text().split()[0]
    assert sum(a*b for a, b in SHAPES) == record["parameters"] == 200_000_000
    weights, changes = [], []
    mx.random.seed(SEED)
    with MODEL.open("rb") as f:
        assert f.read(8) == MAGIC
        for name in STATS:
            item = stats[name]
            np.testing.assert_array_equal(np.fromfile(f, "<f4", item.size), item.ravel())
        bands = np.fromfile(f, "<f4", 6*128).reshape(6, 128)
        assert np.isfinite(bands).all() and (bands > 0).all()
        for a, b in SHAPES:
            w = np.fromfile(f, "<f4", a*b).reshape(a, b)
            assert np.isfinite(w).all()
            weights.append(mx.array(w))
            initial = mx.random.normal((a, b)) / math.sqrt(b)
            changes.append(mx.mean(mx.abs(weights[-1] - initial)).item())
        assert min(changes) > 0 and not f.read(1)
    return weights, bands, changes


def run(mode, lines):
    result = subprocess.run(["./ledger", mode, MODEL], text=True, input=lines,
                            check=True, stdout=subprocess.PIPE)
    data = np.loadtxt(result.stdout.splitlines(), delimiter=",", ndmin=2)
    width = 384 if mode == "forecast-intervals" else 128
    assert data.shape == (len(lines.splitlines()), width) and np.isfinite(data).all()
    return data


def reject(mode, line, model=MODEL):
    result = subprocess.run(["./ledger", mode, model], text=True, input=line, capture_output=True)
    assert result.returncode == 1 and not result.stdout and result.stderr


def check_cli():
    zero = "0" + ",?" * 255
    latest = "?," * 255 + "0"
    result = run("forecast", zero + "\r\n" + latest)
    assert not np.array_equal(result[0], result[1])
    for bad in ["", "?,"*255 + "?", "1,"*255, "1,"*256 + "?", "?"*16384,
                "nan", "1e999", "??", "1\x00", "?0"]:
        reject("forecast", bad if "," in bad or not bad else bad + ",1"*255)
    reject("forecast", "1," * 383 + "1")
    reject("impute", "1," * 127 + "1")
    with tempfile.NamedTemporaryFile() as f:
        f.write(MAGIC)
        f.flush()
        reject("forecast-intervals", zero, f.name)


def invert(x, stats, sl):
    scale, mean, std = (stats[k][sl] for k in STATS[:3])
    return scale * np.sinh(x * std + mean)


def evaluate(raw, known, stats, weights, band):
    history = raw[:, :256]
    future = raw[:, 256:]
    target_stats = [stats[k][256:] for k in STATS[:3]]
    hist = transform(history, *(stats[k][:256] for k in STATS[:3]))
    x, base, sd = inputs(np.where(known, hist, np.nan), known, stats)
    for a, b in zip((x, base, sd), inputs(hist, known, stats)):
        np.testing.assert_array_equal(a, b)
    assert np.isfinite(x).all() and (sd > 0).all()
    reference = base[:, 256:] + sd * np.array(forward(weights, mx.array(x)))
    lines = csv_rows(history, known)
    point, low, high = np.split(run("forecast-intervals", lines), 3, axis=1)
    np.testing.assert_array_equal(run("forecast", csv_rows(history[:2], known[:2])), point[:2])
    assert (low <= point).all() and (point <= high).all()
    parity = []
    for values, sign in [(point, 0), (low, -1), (high, 1)]:
        expected = reference + sign * sd * band
        actual = transform(values, *target_stats)
        np.testing.assert_allclose(actual, expected, atol=2e-4, rtol=0)
        parity.append(float(np.max(np.abs(actual - expected))))
    target = transform(future, *target_stats)
    z = transform(point, *target_stats)
    error = ((z - target)**2).mean(1)
    copy = invert(base[:, 128:256], stats, slice(128, 256))
    conditional = invert(base[:, 256:], stats, slice(256, 384))
    covered = (low <= future) & (future <= high)
    fields = {}
    for i in (96, 99, 112, 114, 127):
        mae = {name: float(1000 * np.median(np.abs(v[:, i] - future[:, i])))
               for name, v in [("model", point), ("conditional", conditional), ("copy", copy)]}
        fields[FIELDS[i % 32]] = dict(median_absolute_error_usd=mae,
                                      coverage_pct=float(100 * covered[:, i].mean()),
                                      median_width_usd=float(1000 * np.median(high[:, i] - low[:, i])))
    report = dict(model_mse=float(error.mean()), max_abs_parity_diff=max(parity),
                  vs_conditional=reduction(error, ((base[:, 256:] - target)**2).mean(1)),
                  vs_copy=reduction(error, ((transform(copy, *target_stats) - target)**2).mean(1)),
                  coverage_pct=float(100 * covered.mean()), december=fields)
    return report, error, (point, low, high)


def sparse_repeats(rows, stats, weights):
    standardized = standard(rows, stats)
    history, future = standardized[:, :256], standardized[:, 256:]

    def errors(known):
        x, base, sd = inputs(history, known, stats)
        residual = future - base[:, 256:]
        correction = np.array(forward(weights, mx.array(x)))
        return ((residual - sd * correction)**2).mean(1), (residual**2).mean(1)

    paired, latest, matched, conditional = [], [], [], []
    for seed in range(SEED + 2000, SEED + 2005):
        known = scenario("sparse", len(rows), seed)
        neural, linear = errors(known)
        paired.append(neural)
        conditional.append(linear)
        current = known.copy()
        current[:, :128] = False
        latest.append(errors(current)[0])
        current[:, 128:] |= known[:, :128]
        rng = np.random.default_rng(seed + 100)
        for row, deficit in zip(current[:, 128:], known.sum(1) - current.sum(1)):
            row[rng.choice(np.flatnonzero(~row), size=deficit, replace=False)] = True
        np.testing.assert_array_equal(known.sum(1), current.sum(1))
        matched.append(errors(current)[0])
    error = np.mean(paired, axis=0)
    return dict(model_mse_by_draw=np.mean(paired, axis=1).tolist(),
                latest_mse_by_draw=np.mean(latest, axis=1).tolist(),
                matched_latest_mse_by_draw=np.mean(matched, axis=1).tolist(),
                conditional_mse_by_draw=np.mean(conditional, axis=1).tolist(),
                vs_latest=reduction(error, np.mean(latest, axis=0)),
                vs_matched_latest=reduction(error, np.mean(matched, axis=0)),
                vs_conditional=reduction(error, np.mean(conditional, axis=0)))


def example(raw, known, outputs):
    (EXAMPLES / "history.csv").write_text(csv_rows(raw[:1, :256], known[:1]))
    with (EXAMPLES / "forecast.csv").open("w") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["quarter", "field", "forecast_usd", "lower_usd", "upper_usd", "actual_usd"])
        for i, values in enumerate(zip(*(v[0] for v in outputs), raw[0, 256:])):
            writer.writerow([1 + i // 32, FIELDS[i % 32], *(f"{v*1000:.2f}" for v in values)])


def verify():
    panel = np.load("forecast.npz")
    stats = {k: panel[k] for k in STATS}
    record = json.loads((RECORDS / "training_forecast.json").read_text())
    train_banks = check_panel(panel, record, stats)
    weights, bands, changes = read_model(record, stats)
    valid = standard(panel["valid"], stats)
    select, hold = np.array_split(np.random.default_rng(SEED).permutation(len(valid)), 2)
    assert len(select) == record["validation"] and len(hold) == record["calibration"]
    np.testing.assert_allclose(calibrate(weights, valid[hold], stats), bands, atol=1e-5)
    check_cli()
    raw = panel["test"]
    report = dict(train_banks=train_banks, test_banks=len(raw), example_cert=int(panel["test_cert"][0]),
                  mean_absolute_weight_change=changes, cases={})
    errors = {}
    for i, case in enumerate(CASES):
        known = scenario(case, len(raw), SEED + 1000 + i)
        result, errors[case], outputs = evaluate(raw, known, stats, weights, bands[i])
        report["cases"][case] = result
        print(case, result["model_mse"], result["vs_conditional"], result["coverage_pct"], flush=True)
        if case == "paired":
            example(raw, known, outputs)
    report["random_mask_repeats"] = sparse_repeats(raw, stats, weights)
    report["paired_vs_latest"] = reduction(errors["paired"], errors["latest"])
    report["complete_vs_latest_full"] = reduction(errors["complete"], errors["latest_full"])
    (RECORDS / "evaluation_forecast.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    verify()
