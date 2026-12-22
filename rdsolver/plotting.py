"""Headless plotting helpers for fields, montages, and GIFs.

Matplotlib's non-interactive ``Agg`` backend is selected on import so the
examples render identically on a laptop or in CI with no display. Nothing here
is needed by the solver itself -- it is purely for turning fields into figures.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")  # headless: must precede pyplot import

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

__all__ = ["field_to_rgba", "save_field", "save_montage", "save_gif"]

DEFAULT_CMAP = "magma"


def _normalize(field: np.ndarray, vmin=None, vmax=None) -> np.ndarray:
    """Scale ``field`` to ``[0, 1]`` for colormapping."""
    vmin = float(np.min(field)) if vmin is None else vmin
    vmax = float(np.max(field)) if vmax is None else vmax
    if vmax <= vmin:
        return np.zeros_like(field, dtype=float)
    return np.clip((field - vmin) / (vmax - vmin), 0.0, 1.0)


def field_to_rgba(field: np.ndarray, cmap: str = DEFAULT_CMAP, vmin=None, vmax=None):
    """Map a 2-D field to an 8-bit RGBA image using a matplotlib colormap.

    Returns a ``(H, W, 4)`` ``uint8`` array -- the form Pillow wants for GIF
    frames.
    """
    norm = _normalize(field, vmin, vmax)
    rgba = matplotlib.colormaps[cmap](norm, bytes=True)
    return rgba


def save_field(
    field: np.ndarray,
    path: str,
    cmap: str = DEFAULT_CMAP,
    title: str | None = None,
    dpi: int = 130,
):
    """Render a single field to an image file.

    Parameters
    ----------
    field : numpy.ndarray
        2-D field to display.
    path : str
        Output path (extension picks the format, e.g. ``.png``).
    cmap : str, optional
        Matplotlib colormap name.
    title : str, optional
        Optional title drawn above the panel.
    dpi : int, optional
        Output resolution.
    """
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.imshow(field, cmap=cmap, interpolation="nearest", origin="lower")
    ax.set_xticks([])
    ax.set_yticks([])
    if title:
        ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def save_montage(
    fields,
    titles,
    path: str,
    cmap: str = DEFAULT_CMAP,
    ncols: int = 3,
    dpi: int = 130,
):
    """Render several fields as a labelled grid (gallery montage).

    Parameters
    ----------
    fields : sequence of numpy.ndarray
        Fields to display, one per panel.
    titles : sequence of str
        Panel titles, same length as ``fields``.
    path : str
        Output image path.
    cmap : str, optional
        Colormap name.
    ncols : int, optional
        Number of columns in the grid.
    dpi : int, optional
        Output resolution.
    """
    n = len(fields)
    ncols = min(ncols, n)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.2 * ncols, 3.4 * nrows))
    axes = np.atleast_1d(axes).ravel()

    for ax, field, title in zip(axes[:n], fields, titles, strict=True):
        ax.imshow(field, cmap=cmap, interpolation="nearest", origin="lower")
        ax.set_title(title, fontsize=11)
        ax.set_xticks([])
        ax.set_yticks([])
    for ax in axes[n:]:
        ax.axis("off")

    fig.tight_layout()
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def save_gif(
    frames,
    path: str,
    cmap: str = DEFAULT_CMAP,
    duration: float = 0.08,
    loop: int = 0,
    vmin=None,
    vmax=None,
):
    """Write a list of 2-D fields to an animated GIF via Pillow.

    A shared colour scale is used across frames (derived from the last frame by
    default) so the animation does not flicker as the pattern develops.

    Parameters
    ----------
    frames : sequence of numpy.ndarray
        Successive fields.
    path : str
        Output ``.gif`` path.
    cmap : str, optional
        Colormap name.
    duration : float, optional
        Seconds per frame.
    loop : int, optional
        Number of loops (``0`` means loop forever).
    vmin, vmax : float, optional
        Fixed colour limits; if omitted they are taken from the final frame.
    """
    from PIL import Image

    if vmin is None:
        vmin = float(np.min(frames[-1]))
    if vmax is None:
        vmax = float(np.max(frames[-1]))

    images = [
        Image.fromarray(field_to_rgba(f, cmap=cmap, vmin=vmin, vmax=vmax), mode="RGBA")
        for f in frames
    ]
    images[0].save(
        path,
        save_all=True,
        append_images=images[1:],
        duration=int(duration * 1000),
        loop=loop,
        disposal=2,
    )
