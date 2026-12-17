import mlx.core as mx
import numpy as np

from masked import SEED, TRIPLE, condition, features, scenario, visible


def calibration_masks(n):
    yield scenario("triple", n, SEED)
    for quarter in range(4):
        yield np.tile(visible("quarter", None, quarter), (n, 1))
    for field in range(32):
        yield np.tile(visible("field", None, field), (n, 1))
    yield scenario("sparse", n, SEED + 200)
    for i in range(4):
        yield scenario("random", n, SEED + 300 + i)


def bucket(known):
    if known.sum() == 3 and known[TRIPLE].all():
        return 0
    mask = (~known).reshape(4, 32)
    if mask.sum() == 32 and mask.all(axis=1).any():
        return 1
    if mask.sum() == 4 and mask.all(axis=0).any():
        return 2
    return 3 if known.sum() <= 16 else 4


def calibrate_ranges(panel, cov, weights, calibration, forward):
    samples = [[] for _ in range(5)]
    for known in calibration_masks(len(calibration)):
        base, sd = condition(calibration, known, cov)
        correction = np.array(forward(weights, mx.array(features(base, known, panel))))
        residual = np.divide(calibration - base, sd, out=np.zeros_like(base), where=~known)
        error = np.where(known, np.nan, np.abs(residual - correction))
        groups = np.array([bucket(row) for row in known])
        for i in np.unique(groups):
            samples[i].append(error[groups == i])
    bands = np.ones((5, 128))
    for band, group in zip(bands, samples):
        errors = np.concatenate(group)
        active = np.isfinite(errors).any(axis=0)
        band[active] = np.nanquantile(errors[:, active], 0.9, axis=0, method="higher")
    return bands
