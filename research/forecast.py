import hashlib
from pathlib import Path

import numpy as np

from paths import SOURCE
from fetch import DATES
from masked import TRIPLE, condition, features
from prepare import load_year, partition, transform

MAGIC = b"LEDGERF1"
DIMS = (512, 5000, 9808, 5000, 64, 5000, 9808, 5000, 128)
SHAPES = list(zip(DIMS[1:], DIMS))
STATS = ("scale", "mean", "std", "p", "sigma", "cov")
SEED = 1739
CASES = ("paired", "latest", "sparse", "complete", "latest_full", "partial")
LATEST = [i + 128 for i in TRIPLE]


def windows():
    past = []
    for year in range(2010, 2026):
        certs, rows, _ = load_year(year)
        past.append((certs, rows))
        if len(past) < 3:
            continue
        common = np.intersect1d(np.intersect1d(past[0][0], past[1][0]), certs)
        buckets = np.array([partition(c) for c in common])
        keep = buckets < 8 if year <= 2023 else buckets == {2024: 8, 2025: 9}[year]
        ids = common[keep]
        yield year, ids, np.hstack([x[np.searchsorted(c, ids)] for c, x in past])
        past.pop(0)


def prepare_forecast():
    source = SOURCE.read_bytes()
    files = [line.split() for line in source.decode().splitlines()]
    if [path for _, path in files] != [f"raw/{date}.csv" for date in DATES]:
        raise ValueError("Incomplete source manifest")
    for expected, path in files:
        if hashlib.sha256(Path(path).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Source changed: {path}")
    data = {}
    train, years, banks = [], [], []
    for year, certs, rows in windows():
        print(year, len(certs), flush=True)
        if year <= 2023:
            train.append(rows)
            years.extend([year] * len(rows))
            banks.append(certs)
        else:
            split = "valid" if year == 2024 else "test"
            data[split], data[split + "_cert"] = rows, certs
    data["source"] = hashlib.sha256(source).hexdigest()
    data["train_year"] = np.array(years)
    data["train_cert"] = np.concatenate(banks)
    ids = [set(data[s + "_cert"]) for s in ("train", "valid", "test")]
    assert sum(map(len, ids)) == len(set.union(*ids))
    data["train"] = rows = np.vstack(train)
    data["scale"] = np.maximum(10, np.median(np.abs(rows), axis=0) / 10).astype("f")
    y = np.arcsinh(rows / data["scale"])
    data["mean"], data["std"] = y.mean(0).astype("f"), y.std(0).astype("f")
    x = standard(rows, data)
    cov = x.T @ x / len(x)
    data["cov"] = (cov + 1e-4 * np.eye(384)).astype("f")
    np.linalg.cholesky(data["cov"])
    var, axes = np.linalg.eigh(cov[:256, :256])
    data["p"] = axes.T[::-1].astype("f")
    data["sigma"] = np.sqrt(np.maximum(var[::-1], 1e-5)).astype("f")
    np.savez("forecast.npz", **data)
    print("Training examples", len(rows), "unique banks", *map(len, ids))


def standard(rows, data):
    return transform(rows, *(data[key] for key in STATS[:3]))


def inputs(history, known, stats):
    x = np.pad(history, ((0, 0), (0, 128)))
    observed = np.pad(known, ((0, 0), (0, 128)))
    base, sd = condition(x, observed, stats["cov"])
    return features(base[:, :256], known, stats), base, sd[:, 256:]


def mask(case, rng):
    known = np.zeros(256, bool)
    if case == "paired":
        known[TRIPLE + LATEST] = True
    elif case == "latest":
        known[LATEST] = True
    elif case == "sparse":
        for start in (0, 128):
            known[start + rng.choice(128, rng.integers(1, 17), replace=False)] = True
    elif case == "single_year":
        start = rng.choice([0, 128], p=[.2, .8])
        known[start + rng.choice(128, rng.integers(1, 33), replace=False)] = True
    elif case == "complete":
        known[:] = True
    elif case == "latest_full":
        known[128:] = True
    elif case == "partial":
        known[rng.choice(256, rng.integers(33, 256), replace=False)] = True
    else:
        raise ValueError(case)
    return known


def scenario(case, n, seed):
    rng = np.random.default_rng(seed)
    return np.stack([mask(case, rng) for _ in range(n)])


def training_masks(n, rng, group):
    cases = rng.choice((*CASES, "single_year"), (n + group - 1) // group,
                       p=[.2, .10, .35, .05, .05, .15, .10])
    return np.repeat([mask(c, rng) for c in cases], group, axis=0)[:n]


if __name__ == "__main__":
    prepare_forecast()
