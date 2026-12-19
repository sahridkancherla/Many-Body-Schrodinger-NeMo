"""Make a results figure from the model saved by 02_many_potentials.py.

Run from the project folder:
    uv run python scripts/04_results_figure.py
"""

from pathlib import Path

import numpy as np
import torch

from quantum1d import finite_difference, plotting, potentials
from quantum1d.operator_model import GroundStateFNO, normalise

ROOT = Path(__file__).resolve().parents[1]
HALF_WIDTH, N_POINTS = 6.0, 256
DX = 2 * HALF_WIDTH / (N_POINTS - 1)
OUTPUT = ROOT / "docs" / "many_potentials.png"


@torch.no_grad()
def predict(model, V):
    """Network psi for a batch of potentials, with the overall sign made positive."""
    psi = normalise(model(torch.from_numpy(V).float()), DX).numpy()
    return psi * np.sign(psi.sum(-1, keepdims=True))


def main():
    model = GroundStateFNO.from_checkpoint(
        str(ROOT / "results" / "ground_state_fno.mdlus")
    )
    x = np.linspace(-HALF_WIDTH, HALF_WIDTH, N_POINTS)

    data = np.load(ROOT / "data" / "potentials_n400_seed1.npz")  # unseen potentials
    psi = predict(model, data["V"])
    overlap = (psi * data["psi"]).sum(-1) * DX
    order = np.argsort(overlap)
    cases = [
        (f"{name} unseen potential\noverlap {overlap[i]:.6f}", data["psi"][i], psi[i])
        for name, i in (("Typical", order[len(order) // 2]), ("Worst", order[0]))
    ]

    _, _, states = finite_difference.solve(potentials.double_well, HALF_WIDTH, N_POINTS)
    reference = np.abs(states[:, 0])  # a ground state never changes sign
    double = predict(model, potentials.double_well(x)[None])[0]
    cases.append(
        (
            f"Double well (b = 2)\noverlap {(double * reference).sum() * DX:.6f}",
            reference,
            double,
        )
    )

    OUTPUT.parent.mkdir(exist_ok=True)
    plotting.compare_wavefunctions(x, cases).savefig(OUTPUT, dpi=150)
    print(f"Saved {OUTPUT}")


if __name__ == "__main__":
    main()
