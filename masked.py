import numpy as np

from prepare import transform

DIMS = (256, 5000, 9872, 5000, 64, 5000, 9872, 5000, 128)
SHAPES = list(zip(DIMS[1:], DIMS))
MAGIC = b"LEDGERM1"
STATS = ("scale", "mean", "std", "p", "sigma")
TRIPLE = [96, 112, 114]
SEED = 861
CASES = ("random", "q4", "field", "triple", "sparse", "single")


def standard(panel, split):
    return transform(panel[split], *(panel[k] for k in STATS[:3]))


def covariance(train):
    return (train.T @ train / len(train) + 1e-5 * np.eye(128)).astype("f")


def validation_split(panel):
    order = np.random.default_rng(SEED).permutation(len(panel["valid"]))
    return np.array_split(order, [len(order) // 2])


def visible(case, rng, index=None):
    known = np.ones(128, bool)
    if case == "quarter" or case == "q4":
        q = 3 if case == "q4" else index
        known.reshape(4, 32)[q] = False
    elif case == "field":
        known[index::32] = False
    elif case == "single":
        known[index] = False
    elif case == "triple":
        known[:] = False
        known[TRIPLE] = True
    elif case in ("random", "sparse"):
        n = rng.integers(1, 17) if case == "sparse" else rng.integers(17, 126)
        known[rng.choice(128, 128 - n, replace=False)] = False
    else:
        raise ValueError(case)
    return known


def scenario(case, n, seed):
    rng = np.random.default_rng(seed)
    count = {"single": 128, "quarter": 4, "field": 32}.get(case, 1)
    return np.stack([visible(case, rng, i % count) for i in range(n)])


def training_masks(n, rng, group=16):
    masks = []
    for _ in range((n + group - 1) // group):
        kind = rng.choice(["random", "quarter", "field", "triple", "sparse", "single"],
                          p=[.35, .20, .15, .10, .15, .05])
        size = {"single": 128, "quarter": 4, "field": 32}.get(kind, 1)
        masks.append(visible(kind, rng, rng.integers(size)))
    return np.repeat(masks, group, axis=0)[:n]


def condition(x, known, cov):
    base = np.where(known, x, 0.)
    sd = np.zeros_like(base)
    groups = {}
    for i, key in enumerate(np.packbits(known, axis=1)):
        groups.setdefault(key.tobytes(), []).append(i)
    for rows in groups.values():
        k = known[rows[0]]
        c = cov[np.ix_(k, ~k)].astype("d")
        beta = np.linalg.solve(cov[np.ix_(k, k)].astype("d"), c)
        base[np.ix_(rows, ~k)] = base[np.ix_(rows, k)] @ beta
        sd[np.ix_(rows, ~k)] = np.sqrt(cov.diagonal()[~k] - (c * beta).sum(0))
    return base, sd


def features(base, known, panel):
    pc = (base @ panel["p"].T) / panel["sigma"]
    return np.column_stack((np.clip(pc, -6, 6), 2 * known - 1)).astype("f")
