"""Truncated SVD and principal-component analysis."""

import numpy as np


def _matrix(data):
    a = np.asarray(data, dtype=float)
    if a.ndim != 2 or not a.size or not np.isfinite(a).all():
        raise ValueError("expected a finite nonempty matrix")
    return a


def _validate_rank(rank, limit, minimum):
    if not isinstance(rank, (int, np.integer)) or not minimum <= rank <= limit:
        raise ValueError(f"rank must be an integer between {minimum} and {limit}")


def svd_approximation(data, rank):
    """Return the rank-truncated Frobenius-optimal approximation of a matrix."""
    a = _matrix(data)
    _validate_rank(rank, min(a.shape), 0)
    u, singular, rows = np.linalg.svd(a, full_matrices=False)
    return (u[:, :rank] * singular[:rank]) @ rows[:rank]


def pca(data, rank):
    """Return column mean, component rows, scores, and explained-variance ratios.

    Rows of data are observations; columns are centered but not standardized.
    Constant data has no defined total variance and is rejected.
    """
    a = _matrix(data)
    if a.shape[0] < 2:
        raise ValueError("PCA needs at least two observations")
    _validate_rank(rank, min(a.shape[0] - 1, a.shape[1]), 1)
    mean = a.mean(axis=0)
    u, singular, rows = np.linalg.svd(a - mean, full_matrices=False)
    if not singular[0]:
        raise ValueError("PCA requires nonzero variance")
    power = (singular / singular[0]) ** 2
    return mean, rows[:rank], u[:, :rank] * singular[:rank], power[:rank] / power.sum()
