"""Tests for the named parameter presets and the package API surface."""

import pytest

import rdsolver as rd
from rdsolver import PRESETS, Preset, get_preset, preset_names


def test_required_presets_present():
    """The three canonical morphologies from the docs are available."""
    for name in ("spots", "mitosis", "stripes"):
        assert name in PRESETS
        p = get_preset(name)
        assert isinstance(p, Preset)
        assert 0.0 < p.F < 0.1 and 0.0 < p.k < 0.1
        assert p.description


def test_documented_preset_values():
    """Canonical (F, k) values match the documented morphologies."""
    assert get_preset("spots")[:2] == (0.035, 0.065)
    assert get_preset("mitosis")[:2] == (0.0367, 0.0649)
    assert get_preset("stripes")[:2] == (0.055, 0.062)


def test_preset_names_and_lookup():
    """preset_names lists every preset and each resolves."""
    names = preset_names()
    assert set(names) == set(PRESETS)
    for name in names:
        assert get_preset(name) is PRESETS[name]


def test_unknown_preset_raises():
    """Looking up an unknown preset raises a helpful KeyError."""
    with pytest.raises(KeyError):
        get_preset("not-a-real-preset")


def test_version_is_pinned():
    """The package advertises the expected version."""
    assert rd.__version__ == "0.1.0"
