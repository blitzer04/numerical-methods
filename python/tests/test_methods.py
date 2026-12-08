import numpy as np
import pytest

from numlab.interpolation import barycentric
from numlab.least_squares import qr_fit
from numlab.low_rank import pca, svd_approximation


def test_qr_fit_matches_reference_for_synthetic_readings():
    t = np.linspace(-2, 3, 13)
    design = np.column_stack((np.ones_like(t), t, t**2))
    readings = 1.2 - 0.4 * t + 0.8 * t**2 + 0.03 * np.sin(7 * t)
    coefficients = qr_fit(design, readings)
    np.testing.assert_allclose(coefficients, np.linalg.lstsq(design, readings, rcond=None)[0])
    np.testing.assert_allclose(design.T @ (design @ coefficients - readings), 0, atol=1e-12)


def test_qr_fit_rejects_singular_design():
    with pytest.raises(ValueError, match="rank deficient"):
        qr_fit([[1, 2], [2, 4], [3, 6]], [1, 2, 3])


def test_barycentric_matches_polynomial_and_exact_nodes():
    def polynomial(t):
        return t**3 - 2 * t + 0.5

    nodes = np.array([-1.2, -0.5, 0.8, 1.4])
    queries = np.linspace(-1, 1, 12).reshape(3, 4)
    np.testing.assert_array_equal(barycentric(nodes, polynomial(nodes), nodes), polynomial(nodes))
    np.testing.assert_allclose(barycentric(nodes, polynomial(nodes), queries), polynomial(queries))


def test_barycentric_rejects_duplicate_nodes():
    with pytest.raises(ValueError, match="distinct"):
        barycentric([1, 1], [0, 5], 1)


def test_svd_approximation_has_known_tail_error():
    matrix = np.diag([9, 4, 2, 1])[:, [2, 3, 1, 0]]
    residual = matrix - svd_approximation(matrix, 2)
    assert np.linalg.norm(residual) == pytest.approx(np.sqrt(5))
    np.testing.assert_array_equal(svd_approximation(matrix, 0), np.zeros_like(matrix))
    with pytest.raises(ValueError, match="rank"):
        svd_approximation(matrix, 5)


def test_pca_centers_and_recovers_a_line():
    mean = np.array([2.0, -0.4, 1.5])
    readings = mean + np.arange(-2, 3)[:, None] * np.array([0.8, 0.24, -1.2])
    center, axes, scores, share = pca(readings, 1)
    np.testing.assert_allclose(center, mean)
    np.testing.assert_allclose(center + scores @ axes, readings, atol=1e-14)
    np.testing.assert_allclose(axes @ axes.T, [[1]])
    np.testing.assert_allclose(share, [1])
    with pytest.raises(ValueError, match="nonzero variance"):
        pca(np.zeros((4, 3)), 1)
