"""Least-squares fitting with a reduced QR factorization."""

import numpy as np


def qr_fit(design, observations):
    """Minimize the residual 2-norm for a finite, full-column-rank real design.

    Return coefficients in column order. Rank-deficient or underdetermined
    designs are rejected rather than silently regularized.
    """
    a = np.asarray(design, dtype=float)
    b = np.asarray(observations, dtype=float)
    if a.ndim != 2 or not 0 < a.shape[1] <= a.shape[0] or b.shape != (a.shape[0],):
        raise ValueError("expected a tall design and a matching observation vector")
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("inputs must be finite")
    if np.linalg.matrix_rank(a) < a.shape[1]:
        raise ValueError("design is rank deficient")
    q, r = np.linalg.qr(a, mode="reduced")
    return np.linalg.solve(r, q.T @ b)
