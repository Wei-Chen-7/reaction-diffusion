"""``rdsolver`` -- a vectorized 2-D reaction-diffusion solver.

A small, tested NumPy package built around a 5-point periodic Laplacian and
explicit forward-Euler time stepping. The pure-diffusion core is validated
against closed-form heat-equation results (mass conservation, the
``<r^2> = <r^2>_0 + 4 D t`` spreading law, ``O(dx^2)`` Laplacian accuracy, and
the ``D dt / dx^2 <= 1/4`` stability bound) before any reaction terms are added.
"""

from __future__ import annotations

from .laplacian import laplacian, make_grid
from .diffusion import (
    diffuse,
    diffuse_step,
    diffusion_number,
    gaussian_2d,
    gaussian_reference,
    center_of_mass,
    second_moment,
)
from .grayscott import (
    GrayScott,
    gray_scott_rhs,
    gray_scott_step,
    seed_state,
)
from .presets import PRESETS, Preset, get_preset, preset_names

__version__ = "0.1.0"

__all__ = [
    "__version__",
    # laplacian / grid
    "laplacian",
    "make_grid",
    # diffusion core
    "diffuse",
    "diffuse_step",
    "diffusion_number",
    "gaussian_2d",
    "gaussian_reference",
    "center_of_mass",
    "second_moment",
    # gray-scott
    "GrayScott",
    "gray_scott_rhs",
    "gray_scott_step",
    "seed_state",
    # presets
    "PRESETS",
    "Preset",
    "get_preset",
    "preset_names",
]
