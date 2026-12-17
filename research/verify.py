import hashlib
import io
import json
import subprocess
import tempfile

import mlx.core as mx
import numpy as np

from paths import EXAMPLES, RECORDS, checksum_path
from fetch import FIELDS
from prepare import load_year, transform
from train import SHAPES, forward, initial


def read_model(panel):
    with open("model.bin", "rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == checksum_path("model.bin").read_text().split()[0]
        f.seek(0)
        assert f.read(8) == b"LEDGER01"
        for name in ("scale", "mean", "std", "p", "sigma"):
            ref = panel[name]
            np.testing.assert_array_equal(np.fromfile(f, "<f4", ref.size), ref.ravel())
        weights = [mx.array(np.fromfile(f, "<f4", a * b).reshape(a, b)) for a, b in SHAPES]
        assert not f.read(1) and sum(w.size for w in weights) == 200_000_000
    return weights


def run(mode, x, model="model.bin"):
    buf = io.StringIO()
    np.savetxt(buf, x, delimiter=",", fmt="%.17g")
    result = subprocess.run(["./ledger", mode, model], text=True, check=True,
                            input=buf.getvalue(), stdout=subprocess.PIPE)
    y = np.loadtxt(io.StringIO(result.stdout), delimiter=",", ndmin=2)
    assert y.shape == (len(x), 64 if mode == "encode" else 128) and np.isfinite(y).all()
    return y


def reject_bad_input():
    for line in ["", "0,1", "nan" + ",0"*127, "0,"*128 + "0", "1e999" + ",0"*127]:
        r = subprocess.run(["./ledger", "encode", "model.bin"], input=line, text=True,
                           capture_output=True)
        assert r.returncode == 1 and r.stderr and not r.stdout
    with tempfile.NamedTemporaryFile() as f:
        f.write(b"LEDGER01")
        f.flush()
        r = subprocess.run(["./ledger", "encode", f.name], input=b"0", capture_output=True)
        assert r.returncode == 1 and b"Invalid" in r.stderr and not r.stdout


def score(x, pred, linear, raw, amounts):
    per_bank = np.mean(np.square(pred - x), axis=1)
    baseline = np.mean(np.square(linear - x), axis=1)
    indices = np.random.default_rng(42).integers(len(x), size=(5000, len(x)))
    gain = 100 * (1 - per_bank[indices].mean(1) / baseline[indices].mean(1))
    delta = np.abs(amounts - raw).reshape(-1, 32)
    pct = 100 * delta / raw.reshape(-1, 32)[:, :1]
    by_field = {name: np.percentile(pct[:, i], [50, 95]).tolist()
                for i, name in enumerate(FIELDS)}
    income = FIELDS.index("NETINC")
    nonzero = raw[:, 96 + income] != 0
    income_pct = 100 * np.abs(amounts[nonzero, 96 + income] / raw[nonzero, 96 + income] - 1)
    return dict(test_banks=len(x), mean_mse=float((x**2).mean()),
                annual_income_nonzero_count=int(nonzero.sum()),
                annual_income_abs_pct_error_p50_p95=np.percentile(income_pct, [50, 95]).tolist(),
                pca_mse=float(baseline.mean()), model_mse=float(per_bank.mean()),
                pca_reduction_percent=float(100 * (1 - per_bank.mean() / baseline.mean())),
                paired_bootstrap_95_pct=np.percentile(gain, [2.5, 97.5]).tolist(),
                banks_better_than_pca=int((per_bank < baseline).sum()),
                field_abs_error_as_pct_of_assets_p50_p95=by_field)


def verify():
    panel = np.load("panel.npz")
    certs, values, _ = load_year(2025)
    raw = panel["test"]
    np.testing.assert_array_equal(values[np.isin(certs, panel["test_cert"])], raw)
    weights = read_model(panel)
    changes = [mx.mean(mx.abs(w - w0)).item() for w, w0 in zip(weights, initial())]
    assert min(changes) > 0
    stats = [panel[k] for k in ("scale", "mean", "std")]
    p, sigma = panel["p"], mx.array(panel["sigma"])
    x = transform(raw, *stats)
    c = x @ p.T
    z, d = forward(mx.array(c, dtype=mx.float32), sigma, weights)
    reference = np.array(d) @ p
    code = run("encode", raw)
    amounts = run("decode", code)
    pred = transform(amounts, *stats)
    np.testing.assert_allclose(run("reconstruct", raw[:3]), amounts[:3], rtol=1e-11, atol=1e-8)
    np.testing.assert_allclose(code, np.array(z), rtol=0, atol=2e-4)
    np.testing.assert_allclose(pred, reference, rtol=0, atol=2e-4)
    reject_bad_input()
    report = score(x, pred, c[:, :64] @ p[:64], raw, amounts)
    report.update(max_abs_latent_diff=float(np.max(np.abs(code - np.array(z)))),
                  max_abs_standardized_diff=float(np.max(np.abs(pred - reference))),
                  mean_absolute_weight_change=changes)
    assert report["model_mse"] < report["mean_mse"]
    (RECORDS / "evaluation.json").write_text(json.dumps(report, indent=2) + "\n")
    np.savetxt(EXAMPLES / "example.csv", raw[:1], delimiter=",", fmt="%.17g")
    print("Verified", len(x), "C round trips, example CERT", panel["test_cert"][0])


if __name__ == "__main__":
    verify()
