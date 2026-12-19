# 1D quantum mechanics with PhysicsNeMo

Solving the 1D Schrödinger equation with neural networks built on
[NVIDIA PhysicsNeMo](https://github.com/NVIDIA/physicsnemo), starting from one
particle and working up to many.

## Setup

Needs [uv](https://docs.astral.sh/uv/). From the project folder:

```powershell
uv sync
```

This creates `.venv` and installs everything, including PyTorch for CUDA 13.0
(a multi-gigabyte download the first time).

## Use

```powershell
uv run python scripts/01_harmonic_oscillator.py   # run a script
uv run pytest                                     # run the tests
uv add some-package                               # add a dependency
```

Use `uv add`, not `uv pip install`. `uv pip` installs into whichever environment
is active, which may belong to another project.

## Layout

| Path | Contents |
|---|---|
| `src/quantum1d/` | Reusable code, imported as `quantum1d` |
| `scripts/` | One numbered script per experiment |
| `tests/` | Checks against exact answers |
| `results/` | Generated plots (not tracked by git) |

| Module | Contents |
|---|---|
| `potentials.py` | Potential energies V(x) |
| `finite_difference.py` | Reference solutions on a grid |
| `equations.py` | The Schrödinger equation for PhysicsNeMo |
| `wavefunction.py` | The network, and its normalisation and energy |
| `training.py` | The training loop |
| `plotting.py` | Shared plots |

## Roadmap

- [x] One particle in a harmonic trap
- [ ] Two interacting particles: bosons and fermions
- [ ] Random sampling (variational Monte Carlo) instead of a grid
- [ ] Three or more fermions, using a determinant
- [ ] Interacting many-particle systems

Units: ħ = m = 1, and ω = 1 for the harmonic trap.
