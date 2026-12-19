"""How far apart can two wells be before the trained FNO fails?"""

from pathlib import Path

import numpy as np
import torch

from quantum1d import finite_difference
from quantum1d.operator_model import GroundStateFNO, energy, normalise

ROOT = Path(__file__).resolve().parents[1]
HALF_WIDTH, N_POINTS = 6.0, 256
DX = 2 * HALF_WIDTH / (N_POINTS - 1)

model = GroundStateFNO.from_checkpoint(str(ROOT / "results" / "ground_state_fno.mdlus"))
x = np.linspace(-HALF_WIDTH, HALF_WIDTH, N_POINTS)

print("   b   barrier   E1 - E0    E true     E FNO   overlap")
for b in np.arange(0.5, 3.01, 0.25):
    V = 0.125 * (x**2 - b**2) ** 2  # wells at -b and b
    V = V - V.min()  # same convention as the training data
    _, energies, states = finite_difference.solve(lambda grid: V, HALF_WIDTH, N_POINTS)

    V_batch = torch.from_numpy(V).float().unsqueeze(0)  # a batch of one
    with torch.no_grad():
        psi = normalise(model(V_batch), DX)
        e_fno = energy(psi, V_batch, DX).item()
    overlap = abs((psi[0].numpy() * states[:, 0]).sum() * DX)

    print(
        f"{b:4.2f}  {b**4 / 8:7.2f}   {energies[1] - energies[0]:.5f}"
        f"   {energies[0]:.5f}   {e_fno:.5f}   {overlap:.5f}"
    )