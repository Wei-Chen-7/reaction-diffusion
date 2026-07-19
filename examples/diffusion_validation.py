"""Validate the diffusion core and save the evidence as a figure.

Runs headless (Agg). From the project root::

    python examples/diffusion_validation.py

Produces ``figures/diffusion_validation.png`` -- a three-panel figure showing

1. the diffusing Gaussian at several times,
2. its mean-squared radius growing linearly with fitted slope vs the exact 4 D,
3. the O(dx^2) convergence of the discrete Laplacian.

The numbers printed here are the ones quoted in the README.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from rdsolver import (
    diffuse_step,
    gaussian_2d,
    laplacian,
    make_grid,
    second_moment,
)

FIG_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "figures")


def spreading_data():
    """Diffuse a Gaussian and record <r^2>(t); return times, msd, snapshots, D."""
    n, L = 200, 1.0
    X, Y, dx = make_grid(n, L)
    D = 0.05
    dt = 0.2 * dx * dx / D
    f = gaussian_2d(X, Y, 0.5, 0.5, sigma=0.04)

    times, msd, snaps, snap_times = [], [], [], []
    snap_at = {0, 200, 500, 900}
    t = 0.0
    for step in range(901):
        if step % 30 == 0:
            times.append(t)
            msd.append(second_moment(f, X, Y))
        if step in snap_at:
            snaps.append(f.copy())
            snap_times.append(t)
        f = diffuse_step(f, D, dt, dx)
        t += dt
    return np.array(times), np.array(msd), snaps, snap_times, D


def convergence_data():
    """Return grid spacings and max Laplacian error for sin(2 pi x) sin(2 pi y)."""
    resolutions = [16, 32, 64, 128, 256]
    dxs, errors = [], []
    for n in resolutions:
        X, Y, dx = make_grid(n, 1.0)
        f = np.sin(2 * np.pi * X) * np.sin(2 * np.pi * Y)
        analytic = -8.0 * np.pi**2 * f
        dxs.append(dx)
        errors.append(np.max(np.abs(laplacian(f, dx) - analytic)))
    return np.array(dxs), np.array(errors)


def main():
    os.makedirs(FIG_DIR, exist_ok=True)

    times, msd, snaps, snap_times, D = spreading_data()
    slope, intercept = np.polyfit(times, msd, 1)
    dxs, errors = convergence_data()
    order = np.polyfit(np.log(dxs), np.log(errors), 1)[0]

    print(f"fitted spreading slope = {slope:.6f}  (exact 4 D = {4 * D:.6f}, "
          f"rel. error {abs(slope - 4 * D) / (4 * D):.2e})")
    print(f"Laplacian convergence order = {order:.3f}")

    fig, axes = plt.subplots(1, 3, figsize=(13, 4))

    # Panel 1: the diffusing Gaussian (final snapshot) with time stamp.
    axes[0].imshow(snaps[-1], cmap="magma", origin="lower")
    axes[0].set_title(f"diffusing Gaussian (t = {snap_times[-1]:.3f})")
    axes[0].set_xticks([])
    axes[0].set_yticks([])

    # Panel 2: <r^2> vs t with the linear fit.
    axes[1].plot(times, msd, "o", ms=4, label="measured", color="#3b6ea5")
    axes[1].plot(times, slope * times + intercept, "-", color="#d1495b",
                 label=f"fit: slope={slope:.4f}")
    axes[1].plot(times, 4 * D * times + intercept, "--", color="k",
                 label=f"exact 4D={4 * D:.4f}")
    axes[1].set_xlabel("time t")
    axes[1].set_ylabel(r"$\langle r^2 \rangle$")
    axes[1].set_title("mean-squared radius grows as 4 D t")
    axes[1].legend(fontsize=9)

    # Panel 3: O(dx^2) convergence on log-log axes.
    axes[2].loglog(dxs, errors, "o-", color="#3b6ea5", label="max error")
    ref = errors[-1] * (dxs / dxs[-1]) ** 2
    axes[2].loglog(dxs, ref, "--", color="k", label=r"$\propto \Delta x^2$")
    axes[2].set_xlabel(r"grid spacing $\Delta x$")
    axes[2].set_ylabel("max Laplacian error")
    axes[2].set_title(f"Laplacian accuracy (order {order:.2f})")
    axes[2].legend(fontsize=9)

    fig.tight_layout()
    out = os.path.join(FIG_DIR, "diffusion_validation.png")
    fig.savefig(out, dpi=130)
    plt.close(fig)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
