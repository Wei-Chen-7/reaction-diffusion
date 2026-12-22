"""Discrete Laplacian on a periodic 2-D grid.

The reaction-diffusion solver is built on a single spatial operator: the
5-point finite-difference Laplacian with periodic (toroidal) boundaries.
Keeping it in its own module makes the numerics easy to test in isolation
and reuse across the pure-diffusion and Gray-Scott steppers.
"""

from __future__ import annotations

import numpy as np

__all__ = ["laplacian", "make_grid"]


def laplacian(f: np.ndarray, dx: float = 1.0) -> np.ndarray:
    r"""Return the 5-point discrete Laplacian of ``f`` with periodic boundaries.

    The stencil approximates :math:`\nabla^2 f` as

    .. math::

        \nabla^2 f \approx \frac{f_{i+1,j} + f_{i-1,j}
            + f_{i,j+1} + f_{i,j-1} - 4 f_{i,j}}{\Delta x^2},

    which is second-order accurate, :math:`O(\Delta x^2)`. Periodicity is
    implemented with :func:`numpy.roll`, so the grid wraps around like a torus
    and no boundary special-casing is needed. The operation is fully
    vectorized -- there are no per-cell Python loops.

    Parameters
    ----------
    f : numpy.ndarray
        2-D array of field values on a uniform grid. Integer and boolean
        input is converted to float first, so narrow types cannot overflow.
    dx : float, optional
        Grid spacing (assumed equal in both directions). Default ``1.0``.

    Returns
    -------
    numpy.ndarray
        The discrete Laplacian, same shape as ``f``.

    Notes
    -----
    Two exact properties follow from the periodic stencil and are exercised by
    the test suite:

    * **Mass neutrality.** ``laplacian(f).sum()`` is analytically zero because
      each rolled neighbour is a permutation of ``f`` and therefore has the
      same sum; forward-Euler diffusion inherits this, conserving total mass.
    * **Exactness on quadratics.** The stencil reproduces the Laplacian of any
      quadratic exactly, e.g. ``lap(x**2 + y**2) == 4`` everywhere, which is
      what makes the diffusive spreading law ``<r^2>(t) = <r^2>(0) + 4 D t``
      hold to machine precision away from the boundary.
    """
    f = np.asanyarray(f)
    if f.dtype.kind in "biu":
        # Summing neighbours in e.g. uint8 or bool would silently wrap around.
        f = f.astype(float)
    return (
        np.roll(f, 1, axis=0)
        + np.roll(f, -1, axis=0)
        + np.roll(f, 1, axis=1)
        + np.roll(f, -1, axis=1)
        - 4.0 * f
    ) / (dx * dx)


def make_grid(n: int, length: float = 1.0):
    """Build periodic coordinate arrays for an ``n`` x ``n`` grid.

    Parameters
    ----------
    n : int
        Number of grid points per side.
    length : float, optional
        Physical size of the (square) domain. Default ``1.0``.

    Returns
    -------
    X, Y : numpy.ndarray
        Meshgrid coordinate arrays with ``indexing="ij"``, each of shape
        ``(n, n)`` and spanning ``[0, length)``.
    dx : float
        Grid spacing ``length / n``. Because the last point is excluded the
        grid is genuinely periodic: ``x = 0`` and ``x = length`` coincide.
    """
    dx = length / n
    coords = np.arange(n) * dx
    X, Y = np.meshgrid(coords, coords, indexing="ij")
    return X, Y, dx
