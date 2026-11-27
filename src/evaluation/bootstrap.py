# Bootstrap confidence intervals for evaluation metrics.
# Utterances are the resampling unit. Only numpy is required.

import numpy as np


def _rng(seed):
    return np.random.default_rng(seed)


def bootstrap_ci(values, n_boot=10000, alpha=0.05, seed=0):
    """Percentile CI for the mean of per-utterance values.

    Returns (mean, low, high).
    """
    x = np.asarray(values, dtype=float)
    if x.size == 0:
        raise ValueError("values is empty")
    idx = _rng(seed).integers(0, x.size, size=(n_boot, x.size))
    means = x[idx].mean(axis=1)
    lo, hi = np.percentile(means, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(x.mean()), float(lo), float(hi)


def ratio_bootstrap_ci(errors, ref_lengths, n_boot=10000, alpha=0.05, seed=0):
    """Percentile CI for a corpus-level rate: sum(errors) / sum(ref_lengths).

    Use this for corpus WER, where long utterances carry more weight than
    short ones. Returns (rate, low, high).
    """
    e = np.asarray(errors, dtype=float)
    n = np.asarray(ref_lengths, dtype=float)
    if e.shape != n.shape or e.size == 0:
        raise ValueError("errors and ref_lengths must be non-empty and the same length")
    if n.sum() == 0:
        raise ValueError("total reference length is zero")
    idx = _rng(seed).integers(0, e.size, size=(n_boot, e.size))
    num = e[idx].sum(axis=1)
    den = n[idx].sum(axis=1)
    ok = den > 0
    rates = num[ok] / den[ok]
    lo, hi = np.percentile(rates, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(e.sum() / n.sum()), float(lo), float(hi)


def paired_bootstrap_diff(a, b, n_boot=10000, alpha=0.05, seed=0):
    """Percentile CI for mean(a - b) over matched utterances.

    a and b must be aligned by utterance. Returns (diff, low, high, p_two_sided),
    where p is the share of resamples on the opposite side of zero, doubled.
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.shape != b.shape or a.size == 0:
        raise ValueError("a and b must be non-empty and the same length")
    d = a - b
    idx = _rng(seed).integers(0, d.size, size=(n_boot, d.size))
    means = d[idx].mean(axis=1)
    lo, hi = np.percentile(means, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    p = 2 * min((means <= 0).mean(), (means >= 0).mean())
    return float(d.mean()), float(lo), float(hi), float(min(p, 1.0))
