"""Animate a Gray-Scott pattern emerging and save it as a GIF.

Runs headless (Agg). From the project root::

    python examples/pattern_growth.py [preset]

Writes ``figures/turing.gif`` (the animation) and ``figures/turing.png`` (the
final frame, used as the README hero image). ``preset`` defaults to ``mitosis``
-- the self-replicating spots make a striking growth animation.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rdsolver import GrayScott, get_preset
from rdsolver.plotting import save_field, save_gif

FIG_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "figures")


def main(preset_name: str = "mitosis"):
    os.makedirs(FIG_DIR, exist_ok=True)
    preset = get_preset(preset_name)

    # A larger, longer run than the tests: 256 grid, enough steps to fill it.
    gs = GrayScott(n=256, F=preset.F, k=preset.k, seed_size=20, noise=0.02, seed=0)
    total_steps = 12000
    record_every = 240
    print(f"running '{preset_name}' (F={preset.F}, k={preset.k}) "
          f"for {total_steps} steps ...")
    frames = gs.run(total_steps, record_every=record_every)
    print(f"captured {len(frames)} frames; final v std = {gs.v.std():.4f}")

    gif_path = os.path.join(FIG_DIR, "turing.gif")
    save_gif(frames, gif_path, cmap="magma", duration=0.08)
    print(f"wrote {gif_path}")

    png_path = os.path.join(FIG_DIR, "turing.png")
    save_field(gs.v, png_path, cmap="magma",
               title=f"Gray-Scott '{preset_name}'  (F={preset.F}, k={preset.k})")
    print(f"wrote {png_path}")


if __name__ == "__main__":
    name = sys.argv[1] if len(sys.argv) > 1 else "mitosis"
    main(name)
