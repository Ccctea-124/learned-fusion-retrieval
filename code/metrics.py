"""Metrics and the paired bootstrap.

Binary relevance throughout: a document is relevant to a query or it is not.
"""
import numpy as np


def ndcg_at_k(ranked, relevant, k=10):
    """nDCG@k with binary gains.

    The ideal DCG assumes min(|relevant|, k) hits at the top, which is what the
    standard implementation does and therefore what the published numbers mean.
    """
    dcg = 0.0
    for i, doc in enumerate(ranked[:k]):
        if doc in relevant:
            dcg += 1.0 / np.log2(i + 2)
    ideal = sum(1.0 / np.log2(i + 2) for i in range(min(len(relevant), k)))
    return dcg / ideal if ideal > 0 else 0.0


def recall_at_k(ranked, relevant, k):
    if not relevant:
        return 0.0
    return len(set(ranked[:k]) & relevant) / len(relevant)


def mrr_at_k(ranked, relevant, k=10):
    for i, doc in enumerate(ranked[:k]):
        if doc in relevant:
            return 1.0 / (i + 1)
    return 0.0


def paired_bootstrap(diff, draws=5000, seed=0):
    """CI for the mean of a per-query difference.

    Resampling queries, not documents, because the query is the unit that was
    sampled. Returns the mean, the interval, and the number of ties.
    """
    diff = np.asarray(diff, dtype=np.float64)
    n = len(diff)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(draws, n))
    means = diff[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {
        "mean": float(diff.mean()),
        "lo": float(lo),
        "hi": float(hi),
        "ties": int(np.sum(np.abs(diff) < 1e-12)),
        "n": n,
    }


def mean_ci(values, draws=5000, seed=0):
    """CI for an absolute mean, resampling queries."""
    values = np.asarray(values, dtype=np.float64)
    n = len(values)
    rng = np.random.default_rng(seed)
    means = values[rng.integers(0, n, size=(draws, n))].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(values.mean()), float(lo), float(hi)


def smallest_detectable_difference(diff, alpha_z=1.96):
    """Half-width of the 95% interval implied by the observed spread.

    Quoted in the report so that a difference smaller than this is not read as a
    finding. It uses the observed spread of the paired difference, so it is an
    estimate, not a guarantee.
    """
    diff = np.asarray(diff, dtype=np.float64)
    return float(alpha_z * diff.std(ddof=1) / np.sqrt(len(diff)))
