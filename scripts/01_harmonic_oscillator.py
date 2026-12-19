"""
One particle in a 1D trap, solved with finite differences and a neural network.

We want the lowest energy E in the Schrodinger equation

    -1/2 psi''(x) + V(x) psi(x) = E psi(x)

For the harmonic trap, V(x) = x^2 / 2, the exact answer is E = 0.5.

Finite differences are the better method for one particle. But a grid with 1000
points per particle needs 1000^N points for N particles, which is hopeless
beyond a few. The network does not need a full grid, so it can grow further.

Run from the project folder:
    uv run python scripts/01_harmonic_oscillator.py
    uv run python scripts/01_harmonic_oscillator.py --model box --grad-method autodiff
"""

import argparse
from pathlib import Path

import numpy as np
import torch

from quantum1d import finite_difference, plotting, potentials
from quantum1d.training import train_ground_state
from quantum1d.wavefunction import BoxWavefunction, make_grid, normalised_state, FNOBox

# ---------------------------------------------------------------- settings
POTENTIAL = potentials.harmonic  # try potentials.double_well
HALF_WIDTH = 6.0  # the box runs from -6 to 6; psi is practically zero at the edges
N_STEPS = 4000
DEVICE = "cpu"  # faster than the GPU for a network this small
N_POINTS = 256
RESULTS = Path(__file__).resolve().parents[1] / "results"
MODELS = {"box": BoxWavefunction, "fno": FNOBox}  # names for --model


def parse_args():
    parser = argparse.ArgumentParser(
        description="Find the ground state of one particle in a 1D trap.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--model", choices=MODELS, default="fno", help="network that represents psi"
    )
    parser.add_argument(
        "--grad-method",
        choices=["finite_difference", "autodiff"],
        default="finite_difference",
        help="how to calculate derivatives; autodiff only works with --model box",
    )
    args = parser.parse_args()
    if args.model == "fno" and args.grad_method == "autodiff":
        parser.error("--model fno needs --grad-method finite_difference")
    return args


def main():
    args = parse_args()
    model_class, grad_method = MODELS[args.model], args.grad_method
    output = RESULTS / f"01_{model_class.__name__}_{grad_method}.png"

    torch.manual_seed(0)  # same random start every run

    print(f"Potential: {POTENTIAL.__name__}")
    print("Part 1: finite differences")
    x, energies, states = finite_difference.solve(POTENTIAL, HALF_WIDTH, n_points=N_POINTS)
    print("  lowest energies:", np.round(energies, 5))

    print(f"Part 2: neural network ({model_class.__name__}, {grad_method})")
    model = model_class(HALF_WIDTH).to(DEVICE)
    history = train_ground_state(
        model, POTENTIAL, n_points=N_POINTS, n_steps=N_STEPS, grad_method=grad_method
    )
    psi, energy = normalised_state(
        model, make_grid(HALF_WIDTH, len(x), DEVICE), POTENTIAL, grad_method
    )

    psi_nn, e_nn = psi.detach().cpu().numpy()[:, 0], energy.item()
    psi_fd, e_fd = states[:, 0], energies[0]

    # psi and -psi are the same physical state, so make both signs positive.
    psi_fd = psi_fd * np.sign(psi_fd.sum())
    psi_nn = psi_nn * np.sign(psi_nn.sum())
    overlap = (psi_fd * psi_nn).sum() * (x[1] - x[0])

    print("Result")
    print(f"  finite differences   E = {e_fd:.6f}")
    print(f"  neural network       E = {e_nn:.6f}")
    print(f"  overlap of the two wavefunctions = {overlap:.6f} (1 is perfect)")
    if e_nn < e_fd - 1e-3:
        print("  WARNING: energy is below the true minimum, so something is wrong.")

    output.parent.mkdir(exist_ok=True)
    plotting.compare_ground_state(x, psi_fd, psi_nn, history, e_fd).savefig(
        output, dpi=150
    )
    print(f"  plot saved to {output}")


if __name__ == "__main__":
    main()
