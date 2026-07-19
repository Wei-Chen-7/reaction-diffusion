"""Run every preset and save a labelled montage of the resulting textures.

Runs headless (Agg). From the project root::

    python examples/gallery.py

Writes ``figures/gallery.png`` -- one panel per preset, each the final ``v``
field, so the qualitative differences between the Pearson morphologies are
visible side by side.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rdsolver import GrayScott, preset_names, get_preset
from rdsolver.plotting import save_montage

FIG_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "figures")


def main():
    os.makedirs(FIG_DIR, exist_ok=True)

    fields, titles = [], []
    for name in preset_names():
        preset = get_preset(name)
        # A generous seed helps every preset nucleate reliably.
        gs = GrayScott(n=200, F=preset.F, k=preset.k,
                       seed_size=24, noise=0.02, seed=0)
        gs.run(10000)
        fields.append(gs.v)
        titles.append(f"{name}\nF={preset.F}, k={preset.k}")
        print(f"{name:9s} final v std = {gs.v.std():.4f}")

    out = os.path.join(FIG_DIR, "gallery.png")
    save_montage(fields, titles, out, cmap="magma", ncols=3)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
