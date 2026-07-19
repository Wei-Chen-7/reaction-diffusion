"""Physics validation of the pure-diffusion core.

These are the load-bearing tests of the project: mass conservation, the
``<r^2>(t) = <r^2>(0) + 4 D t`` spreading law, agreement with the closed-form
Gaussian solution, and the explicit-scheme stability bound.
"""

import numpy as np
import pytest

from rdsolver import (
    diffuse,
    diffuse_step,
    diffusion_number,
    gaussian_2d,
    gaussian_reference,
    make_grid,
    second_moment,
)


def test_mass_is_conserved():
    """Total field sum is conserved to < 1e-9 over many periodic steps."""
    X, Y, dx = make_grid(64, length=1.0)
    f0 = gaussian_2d(X, Y, 0.5, 0.5, sigma=0.06) + 0.3
    D, nu, steps = 0.1, 0.2, 2000
    dt = nu * dx * dx / D
    f = diffuse(f0, D, dt, steps, dx)
    assert abs(f.sum() - f0.sum()) < 1e-9


def test_gaussian_spreading_slope_is_4D():
    r"""<r^2> grows linearly with slope 4 D (the 2-D spreading law).

    The 5-point stencil is exact on quadratics, so on the discrete grid this
    slope holds to a tiny fraction of a percent while the packet stays away
    from the boundary -- far tighter than the "few percent" target.
    """
    n, L = 128, 1.0
    X, Y, dx = make_grid(n, L)
    D = 0.05
    dt = 0.2 * dx * dx / D
    sigma0 = 0.04

    f = gaussian_2d(X, Y, 0.5, 0.5, sigma0)
    times, msd = [], []
    t = 0.0
    for step in range(401):
        if step % 40 == 0:
            times.append(t)
            msd.append(second_moment(f, X, Y))
        f = diffuse_step(f, D, dt, dx)
        t += dt

    slope = np.polyfit(times, msd, 1)[0]
    assert slope == pytest.approx(4.0 * D, rel=0.01)


def test_matches_gaussian_reference():
    """Numerical field matches the closed-form diffusing Gaussian."""
    n, L = 128, 1.0
    X, Y, dx = make_grid(n, L)
    D, sigma0 = 0.05, 0.05
    dt = 0.2 * dx * dx / D
    steps = 300

    f = diffuse(gaussian_2d(X, Y, 0.5, 0.5, sigma0), D, dt, steps, dx)
    ref = gaussian_reference(X, Y, 0.5, 0.5, sigma0, D, steps * dt)

    rel_linf = np.max(np.abs(f - ref)) / ref.max()
    assert rel_linf < 5e-3


def test_diffusion_number_helper():
    """The diffusion-number helper returns D dt / dx^2."""
    assert diffusion_number(0.5, 0.1, dx=0.2) == pytest.approx(0.5 * 0.1 / 0.04)


def test_stable_scheme_stays_bounded():
    """At D dt / dx^2 = 0.2 (< 1/4) a noisy field stays bounded."""
    X, Y, dx = make_grid(64, 1.0)
    rng = np.random.default_rng(0)
    f0 = rng.standard_normal((64, 64))
    D = 1.0
    dt = 0.2 * dx * dx / D
    f = diffuse(f0, D, dt, 2000, dx)
    assert np.isfinite(f).all()
    # Diffusion can only smooth, so the peak amplitude cannot grow.
    assert np.max(np.abs(f)) <= np.max(np.abs(f0)) + 1e-9


def test_unstable_scheme_blows_up():
    """At D dt / dx^2 = 0.30 (> 1/4) the explicit scheme diverges."""
    X, Y, dx = make_grid(64, 1.0)
    rng = np.random.default_rng(0)
    f0 = rng.standard_normal((64, 64))
    D = 1.0
    dt = 0.30 * dx * dx / D
    f = diffuse(f0, D, dt, 400, dx)
    # Runaway grid-scale oscillation: amplitude explodes far beyond O(1).
    assert np.max(np.abs(f)) > 1e6
