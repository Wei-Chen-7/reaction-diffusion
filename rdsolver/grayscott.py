"""The Gray-Scott reaction-diffusion model.

Two chemical species ``u`` and ``v`` diffuse and react on the same periodic
grid used by the diffusion core:

.. math::

    \\partial_t u = D_u \\nabla^2 u - u v^2 + F (1 - u)

    \\partial_t v = D_v \\nabla^2 v + u v^2 - (F + k) v

``u`` is fed in at rate ``F`` (toward the ``u = 1`` state) and ``v`` is removed
at rate ``F + k``. The nonlinear term ``u v^2`` converts ``u`` into ``v``: one
``v`` plus two more ``v`` (autocatalysis). The uniform "trivial" state
``u = 1, v = 0`` is linearly stable, so weak noise decays; but for suitable
``(F, k)`` a large enough local seed takes over, and the system settles into
stationary or slowly evolving spatial patterns (spots, stripes,
self-replicating spots, ...).

Everything here is vectorized NumPy operating on the whole grid at once; the
integrator is the same explicit forward-Euler scheme validated for pure
diffusion.
"""

from __future__ import annotations

import numpy as np

from .laplacian import laplacian

__all__ = ["gray_scott_rhs", "gray_scott_step", "seed_state", "GrayScott"]

# Typical, stable diffusion coefficients for the unit-spacing/unit-step
# formulation used throughout this project. Both give diffusion numbers
# (D dt / dx^2) comfortably below the 1/4 explicit-stability bound.
DU_DEFAULT = 0.16
DV_DEFAULT = 0.08


def gray_scott_rhs(u, v, F, k, Du=DU_DEFAULT, Dv=DV_DEFAULT, dx=1.0):
    """Return the time derivatives ``(du/dt, dv/dt)`` of the Gray-Scott system.

    Pure function of the fields and parameters -- handy for testing the
    reaction terms independently of the time integrator.
    """
    reaction = u * v * v
    du = Du * laplacian(u, dx) - reaction + F * (1.0 - u)
    dv = Dv * laplacian(v, dx) + reaction - (F + k) * v
    return du, dv


def gray_scott_step(u, v, F, k, Du=DU_DEFAULT, Dv=DV_DEFAULT, dt=1.0, dx=1.0):
    """Advance the Gray-Scott fields one explicit forward-Euler step.

    Returns new ``(u, v)`` arrays; the inputs are not modified.
    """
    du, dv = gray_scott_rhs(u, v, F, k, Du, Dv, dx)
    return u + dt * du, v + dt * dv


def seed_state(n: int, seed_size: int = 20, noise: float = 0.02, seed: int = 0):
    """Build the standard Gray-Scott initial condition.

    The whole grid starts in the trivial state ``u = 1, v = 0``. A small square
    patch of side ``seed_size`` at the centre is switched to ``u = 0.5,
    v = 0.25``, and a little reproducible noise is added everywhere to break the
    perfect symmetry so that a pattern can nucleate.

    Parameters
    ----------
    n : int
        Grid size (``n`` x ``n``).
    seed_size : int, optional
        Side length in cells of the central seeded square. Default ``20``. A
        square larger than the grid covers the whole grid.
    noise : float, optional
        Standard deviation of the Gaussian noise added to both fields, which
        are then clipped to ``[0, 1]``. Default ``0.02``.
    seed : int, optional
        Seed for the deterministic RNG so patterns reproduce exactly.

    Returns
    -------
    u, v : numpy.ndarray
        Initial fields of shape ``(n, n)``.
    """
    rng = np.random.default_rng(seed)
    u = np.ones((n, n))
    v = np.zeros((n, n))

    lo = n // 2 - seed_size // 2
    hi = lo + seed_size
    lo = max(lo, 0)  # a negative start would index from the far edge
    u[lo:hi, lo:hi] = 0.5
    v[lo:hi, lo:hi] = 0.25

    if noise:
        u += noise * rng.standard_normal((n, n))
        v += noise * rng.standard_normal((n, n))
        np.clip(u, 0.0, 1.0, out=u)
        np.clip(v, 0.0, 1.0, out=v)

    return u, v


class GrayScott:
    """Stateful Gray-Scott simulation on a periodic grid.

    Wraps the pure stepper with the standard seeded initial condition and a
    convenient :meth:`run` loop that can record frames for animation.

    Parameters
    ----------
    n : int, optional
        Grid size. Default ``256``.
    F, k : float
        Feed and kill rates -- the two parameters that select the morphology.
    Du, Dv : float, optional
        Diffusion coefficients. Defaults ``0.16`` and ``0.08``.
    dt, dx : float, optional
        Time step and grid spacing. Defaults ``1.0``.
    seed_size, noise, seed : optional
        Passed to :func:`seed_state` to build the initial condition.

    Attributes
    ----------
    u, v : numpy.ndarray
        Current fields.
    steps_taken : int
        Number of steps advanced so far.
    """

    def __init__(
        self,
        n: int = 256,
        F: float = 0.035,
        k: float = 0.065,
        Du: float = DU_DEFAULT,
        Dv: float = DV_DEFAULT,
        dt: float = 1.0,
        dx: float = 1.0,
        seed_size: int = 20,
        noise: float = 0.02,
        seed: int = 0,
    ):
        self.n = n
        self.F = F
        self.k = k
        self.Du = Du
        self.Dv = Dv
        self.dt = dt
        self.dx = dx
        self.u, self.v = seed_state(n, seed_size=seed_size, noise=noise, seed=seed)
        self.steps_taken = 0

    def step(self):
        """Advance the simulation a single time step (in place)."""
        self.u, self.v = gray_scott_step(
            self.u, self.v, self.F, self.k, self.Du, self.Dv, self.dt, self.dx
        )
        self.steps_taken += 1
        return self

    def run(self, steps: int, record_every: int | None = None):
        """Advance ``steps`` time steps.

        Parameters
        ----------
        steps : int
            Number of steps to take.
        record_every : int or None, optional
            If given, return a list of ``v`` snapshots captured every
            ``record_every`` steps (including the current state before
            stepping). Otherwise return ``self``.

        Returns
        -------
        GrayScott or list of numpy.ndarray
        """
        if record_every is None:
            for _ in range(steps):
                self.step()
            return self

        frames = [self.v.copy()]
        for n in range(1, steps + 1):
            self.step()
            if n % record_every == 0:
                frames.append(self.v.copy())
        return frames
