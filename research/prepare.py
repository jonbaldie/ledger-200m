import csv
import hashlib
import json

import numpy as np

from paths import RECORDS
from fetch import DATES, FIELDS, RAW


def load_year(year):
    quarters = []
    total = 0
    for date in (d for d in DATES if d.startswith(str(year))):
        records = {}
        seen = set()
        with (RAW / f"{date}.csv").open() as f:
            for row in csv.DictReader(f):
                cert = int(row["CERT"])
                if cert in seen or row["REPDTE"] != date:
                    raise ValueError(f"Bad key {cert} at {date}")
                seen.add(cert)
                if all(row[k] for k in FIELDS):
                    records[cert] = [float(row[k]) for k in FIELDS]
        total += len(seen)
        quarters.append(records)
    certs = sorted(set.intersection(*(set(q) for q in quarters)))
    amounts = np.array([[q[c] for q in quarters] for c in certs])
    if not len(certs) or not np.isfinite(amounts).all():
        raise ValueError(f"No usable panel for {year}")
    return np.array(certs), amounts.reshape(-1, 128), total


def partition(cert):
    return int(hashlib.sha256(str(cert).encode()).hexdigest(), 16) % 10


def transform(raw, scale, mean, std):
    return (np.arcsinh(raw / scale) - mean) / std


def fit(train):
    scale = np.maximum(10, np.median(np.abs(train), axis=0) / 10)
    y = np.arcsinh(train / scale)
    mean, std = y.mean(0), y.std(0)
    x = (y - mean) / std
    var, axes = np.linalg.eigh(x.T @ x / len(x))
    return tuple(a.astype("f") for a in
                 (scale, mean, std, axes.T[::-1], np.sqrt(np.maximum(var[::-1], 1e-6))))


def prepare():
    train, ids, counts, splits = [], set(), {}, {}
    for year in range(2010, 2026):
        cert, raw, n = load_year(year)
        group = np.array([partition(c) for c in cert])
        if year < 2024:
            keep = group < 8
            train.append(raw[keep])
            ids.update(cert[keep])
        else:
            name, bucket = {2024: ("valid", 8), 2025: ("test", 9)}[year]
            keep = group == bucket
            splits[name] = raw[keep]
            splits[name + "_cert"] = cert[keep]
        counts[year] = dict(reports=n, complete=len(cert), used=int(keep.sum()))
    valid, test = map(set, (splits["valid_cert"], splits["test_cert"]))
    assert not (ids & valid or ids & test or valid & test)
    train = np.concatenate(train)
    scale, mean, std, p, sigma = fit(train)
    splits.update(train=train, scale=scale, mean=mean, std=std, p=p, sigma=sigma)
    np.savez("panel.npz", **splits)
    x = transform(splits["valid"], scale, mean, std)
    summary = dict(years=counts, train_banks=len(ids), train_years=len(train),
                   validation_banks=len(valid), test_banks=len(test),
                   valid_mean_mse=float((x**2).mean()),
                   valid_pca_mse=float(((x - x @ p[:64].T @ p[:64])**2).mean()))
    (RECORDS / "panel.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(summary)


if __name__ == "__main__":
    prepare()
