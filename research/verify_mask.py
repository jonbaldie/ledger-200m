import csv
import json
import math
from pathlib import Path
import subprocess
import tempfile

import mlx.core as mx
import numpy as np

from paths import EXAMPLES, RECORDS, checksum_path
from calibrate_mask import bucket
from fetch import FIELDS
from masked import (CASES, MAGIC, SEED, SHAPES, STATS, condition, covariance, features,
                    scenario, standard, validation_split)
from prepare import load_year, transform
from train_mask import MODEL, digest, forward


def read_model(panel, record):
    assert digest(MODEL) == record["model_sha256"] == checksum_path(MODEL).read_text().split()[0]
    assert digest(Path("panel.npz")) == record["panel_sha256"]
    assert sum(a*b for a, b in SHAPES) == record["parameters"] == 200_000_000
    cov = covariance(standard(panel, "train"))
    weights, changes = [], []
    mx.random.seed(SEED)
    with MODEL.open("rb") as f:
        assert f.read(8) == MAGIC
        for item in [*(panel[k] for k in STATS), cov]:
            np.testing.assert_array_equal(np.fromfile(f, "<f4", item.size), item.ravel())
        bands = np.fromfile(f, "<f4", 5*128).reshape(5, 128)
        assert np.isfinite(bands).all() and (bands > 0).all()
        for a, b in SHAPES:
            w = np.fromfile(f, "<f4", a*b).reshape(a, b)
            assert np.isfinite(w).all()
            weights.append(mx.array(w))
            initial = mx.random.normal((a, b)) / math.sqrt(b)
            changes.append(float(mx.mean(mx.abs(weights[-1] - initial)).item()))
        assert min(changes) > 0 and not f.read(1)
    return weights, cov, bands, changes


def csv_rows(raw, known):
    return "".join(",".join(format(v, ".17g") if k else "?" for v, k in zip(row, mask))
                   + "\n" for row, mask in zip(raw, known))


def run(mode, lines):
    result = subprocess.run(["./ledger", mode, MODEL], text=True, input=lines,
                            check=True, stdout=subprocess.PIPE)
    data = np.loadtxt(result.stdout.splitlines(), delimiter=",", ndmin=2)
    width = 384 if mode == "intervals" else 128
    assert data.shape == (len(lines.splitlines()), width) and np.isfinite(data).all()
    return data


def reject(mode, line, model=MODEL):
    result = subprocess.run(["./ledger", mode, model], text=True, input=line, capture_output=True)
    assert result.returncode == 1 and not result.stdout and result.stderr


def check_cli(raw):
    all_known = csv_rows(raw[:1], np.ones((1, 128), bool))
    np.testing.assert_array_equal(run("intervals", all_known), np.tile(raw[:1], (1, 3)))
    edge = np.ones((3, 128), bool)
    edge[0, -4:] = False
    edge[1, :-1] = False
    edge[2, :32] = False
    for block in np.split(run("intervals", csv_rows(raw[:3], edge)), 3, axis=1):
        np.testing.assert_array_equal(block[edge], raw[:3][edge])
    for bad in ["", "?,"*127 + "?", "1,"*127, "1,"*128 + "?", "?"*16384,
                "nan", "1e999", "??", "1\x00", "?0"]:
        reject("impute", bad if "," in bad or not bad else bad + ",1"*127)
    reject("impute", all_known, "model.bin")
    reject("encode", all_known)
    reject("encode", "?," + "1,"*126 + "1", "model.bin")
    with tempfile.NamedTemporaryFile() as f:
        f.write(MAGIC)
        f.flush()
        reject("intervals", all_known, f.name)


def per_row(values, hidden):
    return np.where(hidden, values, 0).sum(1) / hidden.sum(1)


def reduction(errors, baseline):
    idx = np.random.default_rng(42).integers(len(errors), size=(5000, len(errors)))
    gains = 100 * (1 - errors[idx].mean(1) / baseline[idx].mean(1))
    return dict(baseline_mse=float(baseline.mean()),
                reduction_pct=float(100 * (1 - errors.mean() / baseline.mean())),
                paired_95_pct=np.percentile(gains, [2.5, 97.5]).tolist(),
                banks_better=int((errors < baseline).sum()))


def evaluate(case, known, raw, panel, weights, cov, bands):
    stats = [panel[k] for k in STATS[:3]]
    x = transform(raw, *stats)
    hidden = ~known
    base, sd = condition(np.where(known, x, np.nan), known, cov)
    assert np.isfinite(base).all() and (sd[hidden] > 0).all()
    correction = np.array(forward(weights, mx.array(features(base, known, panel))))
    reference = base + sd * correction
    radius = sd * bands[[bucket(k) for k in known]]
    lines = csv_rows(raw, known)
    pred, low, high = np.split(run("intervals", lines), 3, axis=1)
    assert (low <= pred).all() and (pred <= high).all()
    differences = []
    for values, expected in [(pred, reference), (low, reference - radius), (high, reference + radius)]:
        np.testing.assert_array_equal(values[known], raw[known])
        actual = transform(values, *stats)
        np.testing.assert_allclose(actual, expected, atol=2e-4, rtol=0)
        differences.append(float(np.max(np.abs(actual - expected))))
    np.testing.assert_array_equal(run("impute", csv_rows(raw[:2], known[:2])), pred[:2])
    z = transform(pred, *stats)
    errors = per_row((x - z)**2, hidden)
    report = dict(hidden=int(hidden.sum()), mean_mse=float(per_row(x**2, hidden).mean()),
                  model_mse=float(errors.mean()), max_abs_parity_diff=max(differences),
                  vs_conditional=reduction(errors, per_row((x - base)**2, hidden)),
                  coverage_pct=float(100 * ((low <= raw) & (raw <= high))[hidden].mean()),
                  median_width_usd=float(np.median(high[hidden] - low[hidden]) * 1000))
    if case == "q4":
        carry = raw.copy()
        carry[:, 96:] = raw[:, 64:96]
        report["vs_q3_copy"] = reduction(errors, per_row((x - transform(carry, *stats))**2, hidden))
    if case in ("triple", "q4"):
        report["example"] = {key: dict(reported_usd=float(raw[0, i]*1000),
                                       estimate_usd=float(pred[0, i]*1000),
                                       interval_usd=[float(low[0, i]*1000), float(high[0, i]*1000)],
                                       median_abs_error_usd=float(np.median(abs(raw[:, i]-pred[:, i]))*1000))
                             for key, i in [("net_loans", 99), ("interest_income", 120), ("net_income", 127)]}
    return report


def example(raw):
    known = scenario("triple", 1, SEED)
    lines = csv_rows(raw, known)
    (EXAMPLES / "partial.csv").write_text(lines)
    pred, low, high = np.split(run("intervals", lines)[0], 3)
    with (EXAMPLES / "completion.csv").open("w") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["quarter", "field", "source", "value_usd", "lower_usd", "upper_usd", "actual_usd"])
        for i, (v, lo, hi) in enumerate(zip(pred, low, high)):
            source = "supplied" if known[0, i] else "estimated"
            writer.writerow([1 + i // 32, FIELDS[i % 32], source,
                             *(f"{a*1000:.2f}" for a in (v, lo, hi, raw[0, i]))])


def verify():
    panel = np.load("panel.npz")
    record = json.loads((RECORDS / "training_mask.json").read_text())
    select, calibration = validation_split(panel)
    assert not set(select) & set(calibration)
    assert len(select) == record["validation"] and len(calibration) == record["calibration"]
    assert not set(panel["valid_cert"]) & set(panel["test_cert"])
    certs, amounts, _ = load_year(2025)
    raw = panel["test"]
    np.testing.assert_array_equal(raw, amounts[np.isin(certs, panel["test_cert"])])
    weights, cov, bands, changes = read_model(panel, record)
    check_cli(raw)
    report = dict(test_banks=len(raw), example_cert=int(panel["test_cert"][0]),
                  mean_absolute_weight_change=changes, cases={})
    for i, case in enumerate(CASES):
        known = scenario(case, len(raw), SEED + 1000 + i)
        result = evaluate(case, known, raw, panel, weights, cov, bands)
        report["cases"][case] = result
        print(case, result["model_mse"], result["vs_conditional"], result["coverage_pct"], flush=True)
    (RECORDS / "evaluation_mask.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    example(raw[:1])


if __name__ == "__main__":
    verify()
