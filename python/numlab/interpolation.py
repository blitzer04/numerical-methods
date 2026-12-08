"""Barycentric polynomial interpolation without a Vandermonde solve."""

import numpy as np


def barycentric(nodes, values, points):
    """Evaluate the interpolating polynomial at real points of any shape.

    Exact node queries return the given ordinates. The normalized weights
    limit scaling issues for small, moderately spaced node sets.
    """
    x = np.asarray(nodes, dtype=float)
    y = np.asarray(values, dtype=float)
    p = np.asarray(points, dtype=float)
    if x.ndim != 1 or x.shape != y.shape or x.size == 0:
        raise ValueError("expected matching nonempty node and ordinate vectors")
    if not all(np.isfinite(a).all() for a in (x, y, p)):
        raise ValueError("inputs must be finite")
    if np.unique(x).size != x.size:
        raise ValueError("nodes must be distinct")
    pair = x[:, None] - x
    np.fill_diagonal(pair, 1)
    logarithms = -np.log(np.abs(pair)).sum(axis=1)
    weights = np.prod(np.sign(pair), axis=1) * np.exp(logarithms - logarithms.max())
    gaps = p.ravel()[:, None] - x
    hits = gaps == 0
    exact = hits.any(axis=1)
    out = np.empty(p.size)
    out[exact] = y[hits[exact].argmax(axis=1)]
    terms = weights / gaps[~exact]
    out[~exact] = (terms @ y) / terms.sum(axis=1)
    return out.reshape(p.shape)
