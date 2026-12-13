import numpy as np


def _circular_blocks(T, b, rng):
    k = -(-T // b)
    return np.concatenate([np.arange(s, s + b) % T for s in rng.integers(0, T, k)])[:T]


def circular_block_ci(x, b=5, n=2000, seed=0):
    """95% CI of the mean from a circular block bootstrap."""
    x = np.asarray(x)
    rng = np.random.default_rng(seed)
    m = [x[_circular_blocks(len(x), b, rng)].mean() for _ in range(n)]
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def circular_block_ic_ci(z, r, b=5, n=1000, seed=0):
    """95% CI of the Spearman correlation from a circular block bootstrap."""
    from scipy.stats import spearmanr
    z, r = np.asarray(z), np.asarray(r)
    rng = np.random.default_rng(seed)
    v = []
    for _ in range(n):
        ii = _circular_blocks(len(z), b, rng)
        v.append(spearmanr(z[ii], r[ii]).correlation)
    return np.percentile(v, [2.5, 97.5])
