from pathlib import Path

import numpy as np

from forecast import CASES, LATEST, SEED, SHAPES, STATS, TRIPLE, inputs, scenario

MODEL = Path("forecast3b.bin")
CONTROL = Path("forecast_control.bin")
MAGIC = b"LEDGERF3"
COUNTS = (3, 2, 4, 2, 2, 2)
EXPERTS = sum(COUNTS)
EXPERT_BYTES = 4 * sum(a * b for a, b in SHAPES)
CUT_COUNT = EXPERTS - len(COUNTS)
BAND_COUNT = len(CASES) * 128


def stats_bytes(stats):
    return b"".join(stats[k].astype("<f4").tobytes() for k in STATS)


def buckets(known):
    counts = known.sum(1)
    paired = (counts == 6) & known[:, TRIPLE + LATEST].all(1)
    latest = (counts == 3) & known[:, LATEST].all(1)
    full_latest = (counts == 128) & known[:, 128:].all(1)
    return np.select([paired, latest, counts <= 32, counts == 256, full_latest],
                     [0, 1, 2, 3, 4], default=5)


def fit_cuts(x):
    groups = buckets(x[:, 256:] > 0)
    cuts = []
    for group, count in enumerate(COUNTS):
        scores = x[groups == group, 0]
        thresholds = np.quantile(scores, np.arange(1, count) / count).astype("f")
        if not (np.diff(np.r_[-6., thresholds, 6.]) > 0).all():
            raise ValueError(f"Degenerate routing group {group}")
        cuts.extend(thresholds)
    return np.array(cuts, dtype="<f4")


def route(x, cuts):
    groups = buckets(x[:, 256:] > 0)
    result = np.empty(len(x), dtype=int)
    start = 0
    for group, count in enumerate(COUNTS):
        select = groups == group
        thresholds = cuts[start - group:start - group + count - 1]
        result[select] = start + np.searchsorted(thresholds, x[select, 0], side="right")
        start += count
    return result


def examples(rows, stats, seed, extra=()):
    cases = CASES + extra
    known = np.vstack([scenario(c, len(rows), seed + i) for i, c in enumerate(cases)])
    history = np.tile(rows[:, :256], (len(cases), 1))
    x, base, sd = inputs(history, known, stats)
    residual = np.tile(rows[:, 256:], (len(cases), 1)) - base[:, 256:]
    return x, (residual / sd).astype("f")


def validation_split(valid):
    order = np.random.default_rng(SEED).permutation(len(valid))
    return np.array_split(valid[order], 2)
