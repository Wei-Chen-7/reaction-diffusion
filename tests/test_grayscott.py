"""Tests for the Gray-Scott stepper.

Exact morphology is qualitative, so these checks are framed to be robust:
the trivial state is a fixed point, the fields stay finite and bounded, a
non-trivial pattern emerges from a near-uniform start, and two presets give
statistically distinguishable textures under fixed seeds.
"""

import numpy as np
import pytest

import rdsolver as rd
from rdsolver import GrayScott, get_preset, gray_scott_rhs, seed_state


def test_public_api_is_complete():
    """The advertised public API is importable from the top-level package."""
    for name in (
        "laplacian",
        "make_grid",
        "diffuse",
        "second_moment",
        "GrayScott",
        "gray_scott_step",
        "gray_scott_rhs",
        "seed_state",
        "get_preset",
        "PRESETS",
    ):
        assert hasattr(rd, name), name


def _coverage(v, thr=0.2):
    """Fraction of the domain occupied by well-developed pattern (v > thr)."""
    return float((v > thr).mean())


def test_trivial_state_is_a_fixed_point():
    """u = 1, v = 0 everywhere is an exact steady state (rhs == 0)."""
    u = np.ones((16, 16))
    v = np.zeros((16, 16))
    du, dv = gray_scott_rhs(u, v, F=0.035, k=0.065)
    assert np.allclose(du, 0.0, atol=1e-15)
    assert np.allclose(dv, 0.0, atol=1e-15)


def test_uniform_state_stays_uniform():
    """A spatially uniform state has zero Laplacian and evolves as pure ODE."""
    gs = GrayScott(n=16, F=0.035, k=0.065, noise=0.0, seed_size=0)
    gs.run(50)
    # No seed, no noise -> field remains perfectly uniform (no spatial variance).
    assert gs.u.std() < 1e-12
    assert gs.v.std() < 1e-12


def test_fields_stay_finite_and_bounded():
    """Throughout a run, u and v remain finite and within sane [0, 1] bounds."""
    p = get_preset("stripes")
    gs = GrayScott(n=64, F=p.F, k=p.k, seed_size=16, noise=0.02, seed=0)
    for _ in range(8):
        gs.run(500)
        assert np.isfinite(gs.u).all() and np.isfinite(gs.v).all()
        assert gs.u.min() > -0.01 and gs.u.max() < 1.01
        assert gs.v.min() > -0.01 and gs.v.max() < 1.0


def test_pattern_emerges_from_near_uniform_start():
    """A near-uniform field develops substantial spatial structure."""
    p = get_preset("stripes")
    gs = GrayScott(n=64, F=p.F, k=p.k, seed_size=8, noise=0.01, seed=0)
    std0, cover0 = gs.v.std(), _coverage(gs.v)
    gs.run(4000)
    std1, cover1 = gs.v.std(), _coverage(gs.v)

    # Structure grows from a tiny seed to a domain-filling pattern.
    assert std0 < 0.05
    assert std1 > 0.10
    assert std1 > 3 * std0
    assert cover1 > 0.30 > cover0


def test_presets_yield_distinguishable_textures():
    """Spots vs stripes differ clearly in coverage under the same seed."""
    steps, n = 4000, 64
    results = {}
    for name in ("spots", "stripes"):
        p = get_preset(name)
        gs = GrayScott(n=n, F=p.F, k=p.k, seed_size=16, noise=0.02, seed=0)
        gs.run(steps)
        results[name] = _coverage(gs.v)

    # Stripes fill roughly half the domain; spots leave most of it empty.
    assert results["stripes"] > 2 * results["spots"]
    assert results["stripes"] > 0.35
    assert results["spots"] < 0.25


def test_seed_state_shape_and_values():
    """The seeded initial condition has the documented structure."""
    u, v = seed_state(40, seed_size=10, noise=0.0, seed=0)
    assert u.shape == v.shape == (40, 40)
    # Background is the trivial state.
    assert u[0, 0] == pytest.approx(1.0)
    assert v[0, 0] == pytest.approx(0.0)
    # Centre carries the seed.
    assert u[20, 20] == pytest.approx(0.5)
    assert v[20, 20] == pytest.approx(0.25)


def test_seed_state_is_deterministic():
    """Same seed reproduces the same noisy initial condition exactly."""
    a = seed_state(32, seed=7)
    b = seed_state(32, seed=7)
    assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])


def test_seed_larger_than_grid_covers_whole_grid():
    """An oversized seed fills the grid instead of wrapping into a corner."""
    u, v = seed_state(16, seed_size=20, noise=0.0)
    assert np.all(u == 0.5) and np.all(v == 0.25)
