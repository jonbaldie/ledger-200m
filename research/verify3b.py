import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

import mlx.core as mx
import numpy as np

from paths import RECORDS, checksum_path
from moe import (BASE_HEADER, EXPERT_BYTES, EXPERTS, HEADER, MAGIC, MODEL, STATS,
                 bounds, digest, fit_cuts, forward, read_weights, route, scores)
from prepare import load_year, transform
from train import SHAPES, network
from verify import run, score


def compare(x, pred, other):
    mse = ((pred - x)**2).mean(1)
    baseline = ((other - x)**2).mean(1)
    sample = np.random.default_rng(42).integers(len(x), size=(5000, len(x)))
    gain = 100 * (1 - mse[sample].mean(1) / baseline[sample].mean(1))
    return dict(baseline_mse=float(baseline.mean()),
                reduction_percent=float(100 * (1 - mse.mean() / baseline.mean())),
                paired_bootstrap_95_pct=np.percentile(gain, [2.5, 97.5]).tolist(),
                banks_better=int((mse < baseline).sum()))


def check_matrices(f, base, expected_hash):
    h = hashlib.sha256()
    changes = []
    base.seek(BASE_HEADER)
    for rows, cols in SHAPES:
        a = np.fromfile(f, "<f4", rows * cols)
        h.update(a)
        b = np.fromfile(base, "<f4", rows * cols)
        changes.append(int(np.count_nonzero(a != b)))
        assert np.isfinite(a).all()
    assert h.hexdigest() == expected_hash and min(changes) > 0
    return changes


def probes(cuts):
    near = np.column_stack([np.nextafter(cuts, np.float32(-np.inf)), cuts,
                            np.nextafter(cuts, np.float32(np.inf))])
    code = np.zeros((near.size, 64), dtype="f")
    code[:, 0] = near.ravel()
    expected = np.arange(len(cuts))[:, None] + [0, 1, 1]
    np.testing.assert_array_equal(route(code, cuts), expected.ravel())
    return code


def reference(panel, training, cuts, c, gate, probe):
    sigma = mx.array(panel["sigma"])
    latent = np.empty((len(c), 64))
    decoded = np.empty_like(c)
    rotated = np.empty_like(c)
    boundary = np.empty((len(probe), 128))
    changes = []
    with MODEL.open("rb") as f, open("model.bin", "rb") as base:
        assert f.read(8) == MAGIC
        for name in STATS:
            a = panel[name]
            np.testing.assert_array_equal(np.fromfile(f, "<f4", a.size), a.ravel())
        np.testing.assert_array_equal(np.fromfile(f, "<f4", len(cuts)), cuts)
        for i, expert in enumerate(training["experts"]):
            assert expert["index"] == i
            start = HEADER + i * EXPERT_BYTES
            assert f.tell() == start
            changes.append(check_matrices(f, base, expert["sha256"]))
            f.seek(start)
            w = read_weights(f)
            group = gate == i
            z, d = forward(mx.array(c[group]), sigma, w, bounds(cuts, i))
            latent[group], decoded[group] = np.array(z), np.array(d)
            other = (i - 7) % EXPERTS
            group = gate == other
            _, d = forward(mx.array(c[group]), sigma, w, bounds(cuts, other))
            rotated[group] = np.array(d)
            group = route(probe, cuts) == i
            v = mx.array(probe[group])
            y = 0.05 * network(v / sigma[:64], w[4:])
            boundary[group] = np.array(y) + np.pad(probe[group], ((0, 0), (0, 64)))
            del w, z, d, y
        assert not f.read(1)
    return latent, decoded @ panel["p"], rotated @ panel["p"], boundary @ panel["p"], changes


def check_encode_boundaries(probe, cuts, panel, stats):
    c = np.zeros((len(probe), 128))
    c[:, 0] = probe[:, 0]
    x = c @ panel["p"].astype("d")
    raw = stats[0] * np.sinh(x * stats[2] + stats[1])
    projected = transform(raw, *stats) @ panel["p"].T
    expected = route(projected, cuts)
    assert np.array_equal(np.unique(expected), np.arange(EXPERTS))
    actual = run("encode", raw, MODEL)
    np.testing.assert_array_equal(route(actual, cuts), expected)


def check_rejection():
    with MODEL.open("rb") as f:
        header = f.read(HEADER)
    with tempfile.NamedTemporaryFile() as bad:
        for size, data in [(HEADER, header), (MODEL.stat().st_size, header[:-4] + header[-8:-4])]:
            bad.seek(0)
            bad.write(data)
            bad.truncate(size)
            bad.flush()
            result = subprocess.run(["./ledger", "decode", bad.name], input=",".join(["0"]*64),
                                    text=True, capture_output=True)
            assert result.returncode == 1 and "Invalid" in result.stderr and not result.stdout


def verify():
    training = json.loads((RECORDS / "training3b.json").read_text())
    assert digest(MODEL) == training["model_sha256"] == checksum_path(MODEL).read_text().split()[0]
    assert digest(Path("model.bin")) == training["base_sha256"]
    assert digest(Path("panel.npz")) == training["panel_sha256"]
    assert MODEL.stat().st_size == HEADER + 3_000_000_000 * 4
    assert len(training["experts"]) == EXPERTS
    assert len(set(e["sha256"] for e in training["experts"])) == EXPERTS
    panel = np.load("panel.npz")
    train = scores(panel, "train")
    cuts = fit_cuts(train)
    np.testing.assert_array_equal(training["cuts"], cuts)
    for key, rows in [("train", train), ("valid", scores(panel, "valid"))]:
        counts = np.bincount(route(rows, cuts), minlength=EXPERTS)
        np.testing.assert_array_equal(counts, [e[key] for e in training["experts"]])
    certs, amounts, _ = load_year(2025)
    np.testing.assert_array_equal(panel["test"], amounts[np.isin(certs, panel["test_cert"])])
    c = scores(panel, "test")
    order = np.argsort(route(c, cuts), kind="stable")
    raw, c = panel["test"][order], c[order]
    gate = route(c, cuts)
    assert len(np.unique(gate)) == EXPERTS
    stats = [panel[k] for k in STATS[:3]]
    x = transform(raw, *stats)
    probe = probes(cuts)
    latent, decoded, rotated, boundary, changes = reference(panel, training, cuts, c, gate, probe)
    print("Verified all expert weights. Running C.", flush=True)
    code = run("encode", raw, MODEL)
    np.testing.assert_array_equal(route(code, cuts), gate)
    restored = run("decode", code, MODEL)
    pred = transform(restored, *stats)
    np.testing.assert_allclose(code, latent, atol=2e-4, rtol=0)
    np.testing.assert_allclose(pred, decoded, atol=2e-4, rtol=0)
    actual = transform(run("decode", probe, MODEL), *stats)
    np.testing.assert_allclose(actual, boundary, atol=2e-4, rtol=0)
    sample = [0, -1, len(raw)//2, 0]
    np.testing.assert_array_equal(run("reconstruct", raw[sample], MODEL), restored[sample])
    check_encode_boundaries(probe, cuts, panel, stats)
    check_rejection()
    dense = transform(run("reconstruct", raw), *stats)
    report = score(x, pred, x @ panel["p"][:64].T @ panel["p"][:64], raw, restored)
    report.update(vs_ledger200=compare(x, pred, dense), vs_rotated=compare(x, decoded, rotated),
                  mlx_mse=float(np.mean((decoded - x)**2)),
                  route_counts=np.bincount(gate).tolist(), changed_weights_by_matrix=changes,
                  max_abs_latent_diff=float(np.max(np.abs(code - latent))),
                  max_abs_standardized_diff=float(np.max(np.abs(pred - decoded))),
                  boundary_cases=len(probe), max_abs_boundary_diff=float(np.max(np.abs(actual - boundary))))
    (RECORDS / "evaluation3b.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(report["model_mse"], report["vs_ledger200"], report["vs_rotated"])


if __name__ == "__main__":
    verify()
