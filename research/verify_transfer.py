import csv
import json
from pathlib import Path

import numpy as np

from paths import RECORDS
from edit_weights import sha256
from fetch import FIELDS, RAW, fetch
from forecast import CASES, SEED, STATS, inputs, scenario
from forecast_moe import route
from prepare import load_year, partition, transform
from study_weights import Batch, check_sources, comparison, frozen_stats
from verify_forecast3b import MODELS, cli, csv_rows

DATES = ("20260331", "20260630", "20260930")
RESULT = RECORDS / "transfer.json"


def quarter(date):
    data = {}
    with (RAW / (date + ".csv")).open() as f:
        for row in csv.DictReader(f):
            cert = int(row["CERT"])
            if row["REPDTE"] != date or cert in data:
                raise ValueError("Bad report key")
            if all(row[k] for k in FIELDS):
                data[cert] = [float(row[k]) for k in FIELDS]
    return data


def reports():
    years = [load_year(year)[:2] for year in (2024, 2025)]
    quarters = [quarter(d) for d in DATES]
    ids = set.intersection(*(set(certs) for certs, _ in years), *map(set, quarters))
    ids = sorted(cert for cert in ids if partition(cert) == 9)
    history = np.hstack([x[np.searchsorted(c, ids)] for c, x in years])
    target = np.hstack([[q[i] for i in ids] for q in quarters])
    return history, target


def ordered_inputs(history, stats):
    known = np.vstack([scenario(c, len(history), SEED + 6000 + i)
                       for i, c in enumerate(CASES)])
    rows = np.tile(history, (len(CASES), 1))
    standard = transform(rows, *(stats[k][:256] for k in STATS[:3]))
    x, _, _ = inputs(standard, known, stats)
    cuts = np.array(json.loads((RECORDS / "training_forecast3b.json").read_text())["cuts"], dtype="f")
    routes = route(x, cuts)
    order = np.argsort(routes, kind="stable")
    return csv_rows(rows[order], known[order]), np.argsort(order)


def main():
    check_sources((2024, 2025))
    hashes = {date: fetch(date).split()[0] for date in DATES}
    if RESULT.exists() and hashes != json.loads(RESULT.read_text())["source"]:
        raise ValueError("The 2026 reports have changed")
    report = dict(source=hashes, models={})
    history, actual = reports()
    stats = frozen_stats(MODELS["dense"])
    lines, undo = ordered_inputs(history, stats)
    target_stats = [stats[k][256:352] for k in STATS[:3]]
    raw = np.tile(actual, (len(CASES), 1))
    target = transform(raw, *target_stats)
    batch = Batch(None, target, np.zeros_like(target), np.ones_like(target), CASES)
    patches = json.loads((RECORDS / "weight-edits.json").read_text())
    for path in MODELS.values():
        outputs, coverage = [], []
        for parent, key in [(Path("."), "original_sha256"), (Path("edits"), "edited_sha256")]:
            model = parent / path.name
            if sha256(model) != patches[path.name][key]:
                raise ValueError(model)
            value, low, high = np.split(cli(model, lines)[undo], 3, axis=1)
            if not ((low <= value) & (value <= high)).all():
                raise ValueError("Invalid interval")
            coverage.append(float(((low[:, :96] <= raw) & (raw <= high[:, :96])).mean()))
            outputs.append(transform(value[:, :96], *target_stats))
        result = comparison(batch, *outputs)
        result["coverage"] = coverage
        report["models"][path.name] = result
        print(path, result, flush=True)
    (Path("edits") / RESULT.name).write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
