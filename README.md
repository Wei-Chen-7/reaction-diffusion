# reaction-diffusion

A small, vectorized 2-D reaction-diffusion solver in NumPy. It grows
[Turing patterns](https://en.wikipedia.org/wiki/Turing_pattern) with the
Gray-Scott model, but the point of the project is the layer underneath: a
diffusion core that is checked against the closed-form heat equation before any
reaction terms are added.

![Gray-Scott gallery](figures/gallery.png)

*Six presets, same solver — only the feed and kill rates change.*

## Why build it bottom-up

Reaction-diffusion code is easy to make *look* right: almost any two-species
update on a grid produces blobs, and blobs are hard to argue with. So the
solver is developed the other way around. First the pure diffusion operator is
pinned down against exact results (mass conservation, the Gaussian spreading
law, the discretization order, the stability threshold). Only once those pass
does the nonlinear Gray-Scott reaction go on top, reusing the same Laplacian and
the same explicit time step. If a pattern later looks wrong, the diffusion is
not the suspect.

## Install

```bash
git clone https://github.com/Wei-Chen-7/reaction-diffusion.git
cd reaction-diffusion
pip install -r requirements.txt
```

`rdsolver` is a plain package; with the repo root on `sys.path` (the examples
add it automatically, and `pyproject.toml` sets it for pytest) `import rdsolver`
just works.

## Quick start

```python
import rdsolver as rd

# Pure diffusion: spread a Gaussian and watch its second moment.
X, Y, dx = rd.make_grid(200, length=1.0)
f = rd.gaussian_2d(X, Y, 0.5, 0.5, sigma=0.04)
f = rd.diffuse(f, D=0.05, dt=0.2 * dx**2 / 0.05, steps=500, dx=dx)

# Gray-Scott: grow a Turing pattern from a named preset.
p = rd.get_preset("stripes")            # (F=0.055, k=0.062)
gs = rd.GrayScott(n=256, F=p.F, k=p.k, seed=0)
gs.run(10_000)                          # gs.v now holds the pattern
```

## The diffusion core

The whole solver rests on one operator: the 5-point discrete Laplacian with
periodic (toroidal) boundaries, implemented with `np.roll` and no Python loops.

$$\nabla^2 f \approx \frac{f_{i+1,j} + f_{i-1,j} + f_{i,j+1} + f_{i,j-1} - 4f_{i,j}}{\Delta x^2}$$

Time stepping is explicit forward Euler, $f^{n+1} = f^n + D\,\Delta t\,\nabla^2 f^n$.
Two exact algebraic facts about this stencil on a periodic grid drive most of
the validation:

- each rolled neighbour is a permutation of `f`, so `laplacian(f).sum() == 0`
  analytically — diffusion therefore conserves total mass;
- the stencil is **exact on quadratics** (`lap(x² + y²) == 4`), which makes the
  spreading law below hold on the grid, not just in the continuum.

### What is validated

![diffusion validation](figures/diffusion_validation.png)

**Mass conservation.** With periodic boundaries the total field sum is
conserved. Over 2000 steps the measured drift is `~1e-13` — far below the
`1e-9` the test asserts.

**Gaussian spreading, ⟨r²⟩ = ⟨r²⟩₀ + 4 D t.** A narrow Gaussian stays Gaussian
and its mean-squared radius grows linearly with slope exactly `4D` in 2-D.
Because the stencil is exact on quadratics, the discrete forward-Euler update
gives `⟨r²⟩ₙ₊₁ = ⟨r²⟩ₙ + 4 D Δt` identically while the packet stays clear of
the boundary. Fitting ⟨r²⟩ against t (D = 0.05):

| quantity | value |
|---|---|
| fitted slope | `0.200000` |
| exact `4D` | `0.200000` |
| relative error | `2.4e-6` |

**Laplacian accuracy is O(Δx²).** For `sin(2πx) sin(2πy)` the analytic
Laplacian is `-8π² f`. Refining the grid quarters the error at every halving of
Δx — second order, as the fitted slope of 1.998 confirms:

| N | Δx | max error |
|---:|---:|---:|
| 16 | 0.0625 | 1.01e+0 |
| 32 | 0.0313 | 2.53e-1 |
| 64 | 0.0156 | 6.34e-2 |
| 128 | 0.0078 | 1.59e-2 |
| 256 | 0.0039 | 3.96e-3 |

**Stability threshold.** The explicit scheme is stable only when the diffusion
number `D Δt / Δx² ≤ 1/4`. A noisy field run at `0.2` stays bounded and simply
smooths out; the same field at `0.30` develops runaway grid-scale oscillations
and blows up to `~1e57` within 400 steps. Both behaviours are asserted in the
tests.

Reproduce the figure and the numbers above with:

```bash
python examples/diffusion_validation.py
```

## Gray-Scott reaction-diffusion

With diffusion trusted, the Gray-Scott model adds two reactions to two
diffusing species `u` and `v`:

$$\frac{\partial u}{\partial t} = D_u \nabla^2 u - u v^2 + F(1 - u)$$

$$\frac{\partial v}{\partial t} = D_v \nabla^2 v + u v^2 - (F + k)\,v$$

`u` is fed in at rate `F` toward the state `u = 1`; `v` is removed at rate
`F + k`. The nonlinear term `u v²` is autocatalytic — `v` converts `u` into more
`v` — and it is what lets a tiny seed take over. The uniform state `u = 1, v = 0`
is an exact steady state (the tests check `rhs == 0` there), and it is linearly
*stable*: near it `v` simply decays at rate `F + k`, so weak noise alone dies
out. Patterns need a finite seed, strong enough for `u v²` to outrun that decay;
for the right `(F, k)` the seed then spreads and settles into stationary or
slowly evolving **Turing-type patterns**. Their structure relies on the two
species diffusing at different rates (`Du = 0.16`, `Dv = 0.08` here — the
activator `v` diffuses slower than the substrate `u`).

The initial condition is `u = 1, v = 0` everywhere with a small central square
switched to `u = 0.5, v = 0.25` plus a little seeded noise to break symmetry.
Everything uses `Δx = 1`, `Δt = 1`, giving diffusion numbers `0.16` and `0.08`,
both comfortably under the `1/4` stability bound. That bound is for pure
diffusion; the reaction terms use up part of the margin, and more of it as `Δt`
grows. With `Du`, `Dv` and `Δx` at their defaults and only `Δt` raised, `stripes`
runs fine at `Du Δt / Δx² = 0.20` (`Δt = 1.25`) but blows up at `0.24`
(`Δt = 1.5`).

### Presets

Character is set almost entirely by the feed and kill rates. `rdsolver.PRESETS`
collects a few reliable, visually distinct points in the `(F, k)` plane:

| preset | F | k | morphology |
|---|---|---|---|
| `spots` | 0.035 | 0.065 | isolated stationary spots |
| `mitosis` | 0.0367 | 0.0649 | self-replicating spots that grow and divide |
| `stripes` | 0.055 | 0.062 | labyrinthine stripes / fingerprints |
| `coral` | 0.0545 | 0.062 | branching coral-like growth |
| `bubbles` | 0.030 | 0.062 | dense packed blobs |
| `waves` | 0.014 | 0.054 | travelling fronts rather than static structure |

`spots` and `mitosis` sit near the boundary of the pattern-forming region: from
a small seed they can either take over or die back to the uniform state, which
is why the tests drive pattern-emergence checks with the robust `stripes`
preset and use a larger seed for the gallery.

### Watch one emerge

```bash
python examples/pattern_growth.py mitosis   # -> figures/turing.gif
python examples/gallery.py                  # -> figures/gallery.png
```

![Turing pattern growing](figures/turing.gif)

*`mitosis` (F = 0.0367, k = 0.0649): self-replicating spots spreading from a
central seed.*

## Tests

```bash
python -m pytest -q
```

27 tests, dominated by the exact pure-diffusion checks (mass, spreading,
Laplacian order, stability) plus the robust Gray-Scott pattern-emergence and
preset-distinguishability checks. Everything runs on small grids in a few
seconds; the longer, prettier runs live in `examples/`. All randomness uses a
seeded generator, so the tests and the committed figures reproduce exactly.

## Layout

```
rdsolver/
  laplacian.py    # 5-point periodic Laplacian + coordinate grid
  diffusion.py    # forward-Euler diffusion, analytic Gaussian reference, moments
  grayscott.py    # two-species Gray-Scott stepper + seeded initial condition
  presets.py      # named (F, k) morphology presets
  plotting.py     # headless (Agg) field / montage / GIF helpers
tests/            # pytest: physics validation + pattern emergence
examples/         # headless scripts that write figures/
figures/          # committed outputs
```

## License

MIT — see [LICENSE](LICENSE).
