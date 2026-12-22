"""Tests for the 5-point periodic Laplacian.

These are pure-numerics checks: the operator must be mass-neutral, exact on
quadratics, and second-order accurate on a smooth periodic function.
"""

import numpy as np
import pytest

from rdsolver import laplacian, make_grid


def test_laplacian_sum_is_zero():
    """On a periodic grid the Laplacian sums to zero (mass neutrality)."""
    rng = np.random.default_rng(0)
    f = rng.standard_normal((48, 48))
    assert abs(laplacian(f, dx=0.1).sum()) < 1e-9


def test_laplacian_exact_on_quadratic():
    """The stencil reproduces lap(x^2 + y^2) == 4 exactly (interior points).

    Quadratics are in the null space of the truncation error, so away from the
    periodic wrap the discrete result equals the analytic value 4 to machine
    precision. This exactness is what makes the 4*D*t spreading law hold.
    """
    n = 32
    X, Y, dx = make_grid(n, length=float(n))  # dx = 1
    f = X**2 + Y**2
    lap = laplacian(f, dx)
    # Exclude the single wrap row/column where the non-periodic quadratic jumps.
    interior = lap[1:-1, 1:-1]
    assert np.allclose(interior, 4.0, atol=1e-9)


def test_laplacian_matches_analytic_sine():
    """Discrete Laplacian of sin(2 pi x) sin(2 pi y) matches -8 pi^2 f."""
    n = 256
    X, Y, dx = make_grid(n, length=1.0)
    f = np.sin(2 * np.pi * X) * np.sin(2 * np.pi * Y)
    analytic = -8.0 * np.pi**2 * f
    err = np.max(np.abs(laplacian(f, dx) - analytic))
    # At n=256 the O(dx^2) error is a small fraction of the ~80 amplitude.
    assert err < 5e-3


def test_laplacian_second_order_convergence():
    """Refining the grid drops the error like O(dx^2): order ~ 2."""
    resolutions = [32, 64, 128, 256]
    errors = []
    for n in resolutions:
        X, Y, dx = make_grid(n, length=1.0)
        f = np.sin(2 * np.pi * X) * np.sin(2 * np.pi * Y)
        analytic = -8.0 * np.pi**2 * f
        errors.append(np.max(np.abs(laplacian(f, dx) - analytic)))

    errors = np.array(errors)
    dxs = 1.0 / np.array(resolutions, dtype=float)
    # Slope of log(err) vs log(dx) is the convergence order.
    order = np.polyfit(np.log(dxs), np.log(errors), 1)[0]
    assert order == pytest.approx(2.0, abs=0.1)

    # Each halving of dx should quarter the error.
    ratios = errors[:-1] / errors[1:]
    assert np.all(ratios > 3.8)


@pytest.mark.parametrize("dtype", [np.uint8, np.int8, bool])
def test_laplacian_of_integer_field_does_not_overflow(dtype):
    """Integer and boolean fields give the same result as their float copy."""
    f = np.random.default_rng(0).integers(0, 256, (6, 8)).astype(dtype)
    assert np.array_equal(laplacian(f), laplacian(f.astype(float)))
