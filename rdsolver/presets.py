"""Named ``(F, k)`` parameter sets for distinct Gray-Scott morphologies.

The character of a Gray-Scott pattern is controlled almost entirely by the
feed rate ``F`` and kill rate ``k``. Small moves through the ``(F, k)`` plane
cross between qualitatively different regimes -- the "Pearson classes". These
presets collect a handful of reliable, visually distinct textures for the
gallery and examples. All are meant to be run with the default diffusion
coefficients ``Du = 0.16, Dv = 0.08`` and unit ``dt``/``dx``.
"""

from __future__ import annotations

from collections import namedtuple

__all__ = ["Preset", "PRESETS", "get_preset", "preset_names"]

Preset = namedtuple("Preset", ["F", "k", "description"])

#: Curated ``name -> Preset`` table. The first three are the canonical
#: spots / self-replicating-spots / stripes families; the rest add variety
#: to the gallery.
PRESETS: dict[str, Preset] = {
    "spots": Preset(
        0.035,
        0.065,
        "Isolated stationary spots on a uniform background.",
    ),
    "mitosis": Preset(
        0.0367,
        0.0649,
        "Self-replicating spots that grow and split like dividing cells.",
    ),
    "stripes": Preset(
        0.055,
        0.062,
        "Labyrinthine stripes / fingerprint-like maze.",
    ),
    "coral": Preset(
        0.0545,
        0.062,
        "Branching coral-like growth that fills the domain.",
    ),
    "bubbles": Preset(
        0.030,
        0.062,
        "Soft, merging blobs (moving solitons).",
    ),
    "waves": Preset(
        0.014,
        0.054,
        "Travelling wave fronts rather than static structure.",
    ),
}


def preset_names() -> list[str]:
    """Return the available preset names in insertion order."""
    return list(PRESETS)


def get_preset(name: str) -> Preset:
    """Look up a preset by name.

    Parameters
    ----------
    name : str
        One of :func:`preset_names`.

    Returns
    -------
    Preset
        Named tuple with fields ``F``, ``k`` and ``description``.

    Raises
    ------
    KeyError
        If ``name`` is not a known preset (the message lists valid names).
    """
    try:
        return PRESETS[name]
    except KeyError:
        raise KeyError(
            f"unknown preset {name!r}; choose from {preset_names()}"
        ) from None
