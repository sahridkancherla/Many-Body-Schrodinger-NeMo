# NeMo-Schrodinger

Neural networks that solve the 1D Schrödinger equation, built with
[NVIDIA PhysicsNeMo](https://github.com/NVIDIA/physicsnemo). The main model is a
Fourier Neural Operator (FNO) that takes a potential V(x) and predicts its ground
state ψ(x) in one pass, without retraining for each new potential.

This is stage one, covering a single particle; interacting particles come next.

## Results

The FNO was trained on 2,000 random potentials solved with finite differences, then
tested on 400 it had never seen. The baseline predicts the average training ψ for
every potential.

| Unseen potentials | Median overlap | Worst overlap | Median energy error | Worst energy error |
|---|---|---|---|---|
| **FNO** | 0.999996 | 0.996 | 0.00005 | 0.009 |
| Baseline | 0.908 | 0.195 | 0.35 | 3.7 |

An overlap of 1 is a perfect match. The FNO's median energy error is about 0.008% of
the ground-state energy.

![FNO and finite-difference wavefunctions for a typical unseen potential, the worst one, and a double well](docs/many_potentials.png)

**Where it fails:** the model is less reliable on potentials unlike its training data.
For two wells at x = ±b, the energy error grows from 0.5% at b = 1.5 to 10% at b = 2
and 22% at b = 2.5.

## Setup

Needs [uv](https://docs.astral.sh/uv/). From the project folder:

```powershell
uv sync
```

This creates `.venv` and installs everything, including PyTorch for CUDA 13.0
(a multi-gigabyte download the first time).

## Use

```powershell
uv run python scripts/01_harmonic_oscillator.py   # one potential, one network
uv run python scripts/02_many_potentials.py       # train and test the FNO
uv run python scripts/03_double_well.py           # test it on double wells
uv run python scripts/04_results_figure.py        # make the figure above
uv run pytest                                     # run the tests
```

Run script 02 before 03 and 04, which use the model it saves. It uses an NVIDIA GPU
by default; add `--device cpu` to run without one.

## Layout

| Path | Contents |
|---|---|
| `src/quantum1d/` | Reusable code, imported as `quantum1d` |
| `scripts/` | One numbered script per experiment |
| `tests/` | Checks against exact answers |
| `docs/` | The figure in this README |
| `data/`, `results/` | Generated files (not tracked by git) |

| Module | Contents |
|---|---|
| `finite_difference.py` | Reference solutions on a grid |
| `potentials.py` | Harmonic trap and double well |
| `random_potentials.py` | Random potentials and their ground states |
| `operator_model.py` | The FNO that maps V(x) to ψ(x) |
| `wavefunction.py` | Networks for a single potential, and their energy |
| `equations.py` | The Schrödinger equation for PhysicsNeMo |
| `training.py` | Training for a single potential |
| `plotting.py` | Shared plots |

Units: ħ = m = 1, and ω = 1 for the harmonic trap.
