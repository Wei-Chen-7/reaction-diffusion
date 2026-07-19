"""Pure diffusion: explicit stepper, analytic reference, and moment tools.

This module is the validated core of the project. Before adding any reaction
terms we make sure the diffusion operator behaves exactly like the heat
equation it is supposed to discretize:

* mass is conserved on the periodic grid,
* a Gaussian spreads with its second moment growing as ``<r^2> = <r^2>_0 + 4 D t``,
* the discrete Laplacian converges to the analytic one at ``O(dx^2)``,
* the explicit scheme is stable when ``D dt / dx^2 <= 1/4``.

The Gray-Scott stepper reuses the same :func:`~rdsolver.laplacian.laplacian`.
"""

from __future__ import annotations

import numpy as np

from .laplacian import laplacian

__all__ = [
    "diffuse_step",
    "diffuse",
    "gaussian_2d",
    "gaussian_reference",
    "center_of_mass",
    "second_moment",
    "diffusion_number",
]


def diffusion_number(D: float, dt: float, dx: float = 1.0) -> float:
    r"""Return the dimensionless diffusion number :math:`D\,\Delta t/\Delta x^2`.

    The explicit forward-Euler scheme for 2-D diffusion is stable only when
    this number does not exceed ``1/4``. It is a convenience for choosing time
    steps and for the stability tests.
    """
    return D * dt / (dx * dx)


def diffuse_step(f: np.ndarray, D: float, dt: float, dx: float = 1.0) -> np.ndarray:
    r"""Advance the diffusion equation one explicit forward-Euler step.

    Integrates :math:`\partial_t f = D\,\nabla^2 f` as

    .. math:: f^{n+1} = f^n + D\,\Delta t\,\nabla^2 f^n .

    Parameters
    ----------
    f : numpy.ndarray
        Current field.
    D : float
        Diffusion coefficient.
    dt : float
        Time step.
    dx : float, optional
        Grid spacing. Default ``1.0``.

    Returns
    -------
    numpy.ndarray
        The field after one step (a new array; ``f`` is not modified).
    """
    return f + D * dt * laplacian(f, dx)


def diffuse(
    f0: np.ndarray,
    D: float,
    dt: float,
    steps: int,
    dx: float = 1.0,
    record_every: int | None = None,
):
    """Integrate pure diffusion for ``steps`` explicit steps.

    Parameters
    ----------
    f0 : numpy.ndarray
        Initial field. It is copied, not modified in place.
    D, dt, dx : float
        Diffusion coefficient, time step, grid spacing.
    steps : int
        Number of forward-Euler steps.
    record_every : int or None, optional
        If given, also return a list of snapshots taken every
        ``record_every`` steps (including the initial field). If ``None``
        (default) only the final field is returned.

    Returns
    -------
    numpy.ndarray
        The final field, if ``record_every`` is ``None``.
    (numpy.ndarray, list of numpy.ndarray)
        The final field and the recorded snapshots otherwise.
    """
    f = f0.astype(float, copy=True)
    frames = [f.copy()] if record_every else None
    for n in range(1, steps + 1):
        f = diffuse_step(f, D, dt, dx)
        if record_every and n % record_every == 0:
            frames.append(f.copy())
    if record_every:
        return f, frames
    return f


def gaussian_2d(
    X: np.ndarray,
    Y: np.ndarray,
    x0: float,
    y0: float,
    sigma: float,
    amplitude: float = 1.0,
) -> np.ndarray:
    r"""Evaluate an isotropic 2-D Gaussian on the coordinate grid.

    .. math:: f = A\,\exp\!\left(-\frac{(x-x_0)^2 + (y-y_0)^2}{2\sigma^2}\right)

    Used as a smooth, localized initial condition for the spreading test.
    """
    r2 = (X - x0) ** 2 + (Y - y0) ** 2
    return amplitude * np.exp(-r2 / (2.0 * sigma**2))


def gaussian_reference(
    X: np.ndarray,
    Y: np.ndarray,
    x0: float,
    y0: float,
    sigma0: float,
    D: float,
    t: float,
    amplitude0: float = 1.0,
) -> np.ndarray:
    r"""Closed-form solution of 2-D diffusion for a Gaussian initial condition.

    A Gaussian stays Gaussian under diffusion. Its variance grows in each
    direction as :math:`\sigma^2(t) = \sigma_0^2 + 2 D t`, and, because the
    integral (total mass) is conserved, its amplitude falls as
    :math:`A(t) = A_0\,\sigma_0^2 / \sigma^2(t)`. This is the analytic
    reference the numerical stepper is checked against.

    Parameters
    ----------
    X, Y : numpy.ndarray
        Coordinate grids.
    x0, y0 : float
        Centre of the initial Gaussian.
    sigma0 : float
        Initial standard deviation (per direction).
    D : float
        Diffusion coefficient.
    t : float
        Elapsed time.
    amplitude0 : float, optional
        Initial peak amplitude. Default ``1.0``.

    Returns
    -------
    numpy.ndarray
        The exact field at time ``t`` (valid while the packet is far from the
        periodic boundary).
    """
    var = sigma0**2 + 2.0 * D * t
    amplitude = amplitude0 * (sigma0**2) / var
    r2 = (X - x0) ** 2 + (Y - y0) ** 2
    return amplitude * np.exp(-r2 / (2.0 * var))


def center_of_mass(f: np.ndarray, X: np.ndarray, Y: np.ndarray):
    """Return the mass-weighted centroid ``(x_c, y_c)`` of a non-negative field."""
    mass = f.sum()
    xc = (f * X).sum() / mass
    yc = (f * Y).sum() / mass
    return xc, yc


def second_moment(f: np.ndarray, X: np.ndarray, Y: np.ndarray) -> float:
    r"""Return the mean squared radius :math:`\langle r^2\rangle` about the centroid.

    .. math:: \langle r^2\rangle = \frac{\sum f\,[(x-x_c)^2 + (y-y_c)^2]}{\sum f}

    For a field diffusing on the periodic grid this grows exactly linearly,
    :math:`\langle r^2\rangle(t) = \langle r^2\rangle(0) + 4 D t`, as long as the
    field remains negligible at the domain boundary. The coordinates should be
    supplied so that the packet sits near the centre of the domain, keeping the
    distance-from-centroid free of wrap-around ambiguity.
    """
    mass = f.sum()
    xc = (f * X).sum() / mass
    yc = (f * Y).sum() / mass
    r2 = (X - xc) ** 2 + (Y - yc) ** 2
    return float((f * r2).sum() / mass)
