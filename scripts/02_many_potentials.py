"""Train an FNO to turn any potential V(x) into its ground state psi(x).

Run from the project folder:
    uv run python scripts/02_many_potentials.py --n-train 10 --epochs 500   # quick check
    uv run python scripts/02_many_potentials.py                             # full run
"""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from quantum1d.operator_model import GroundStateFNO, energy, normalise
from quantum1d.random_potentials import make_dataset

ROOT = Path(__file__).resolve().parents[1]
HALF_WIDTH, N_POINTS = 6.0, 256
DX = 2 * HALF_WIDTH / (N_POINTS - 1)

def parse_args():
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument("--n-train", type=int, default=2000)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    return parser.parse_args()

def load_dataset(n, seed):
    """Load V, psi and E from data/, creating the file the first time."""
    path = ROOT / "data" / f"potentials_n{n}_seed{seed}.npz"
    if not path.exists():
        print(f"Creating {path.name}")
        path.parent.mkdir(exist_ok=True)
        _, V, psi, E = make_dataset(n, seed, HALF_WIDTH, N_POINTS)
        np.savez(path, V=V, psi=psi, E=E)
    data = np.load(path)
    return [torch.from_numpy(data[name]) for name in ("V", "psi", "E")]

@torch.no_grad()
def evaluate(model, V, psi_true, E_true):
    psi = normalise(model(V), DX)
    overlap = (psi * psi_true).sum(-1) * DX
    error = energy(psi, V, DX) - E_true
    print(f"  overlap       median {overlap.median():.6f}   worst {overlap.min():.6f}")
    print(f"  energy error  median {error.median():.6f}   worst {error.max():.6f}")


def main():
    args = parse_args()
    torch.manual_seed(0)

    V_train, psi_train, E_train = [
        t.to(args.device) for t in load_dataset(args.n_train, seed=0)
    ]
    V_test, psi_test, E_test = [t.to(args.device) for t in load_dataset(400, seed=1)]
    loader = DataLoader(
        TensorDataset(V_train, psi_train), batch_size=args.batch_size, shuffle=True
    )

    model = GroundStateFNO().to(args.device)
    optimiser = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, args.epochs)

    for epoch in range(args.epochs):
        total = 0.0
        for V, psi_true in loader:
            optimiser.zero_grad()
            psi = normalise(model(V), DX)
            loss = ((psi - psi_true)**2).sum(-1).mean() * DX
            loss.backward()
            optimiser.step()
            total += loss.item()

        schedule.step()  # once per epoch
        if epoch % 10 == 0:
            print(f"epoch {epoch:4d}   loss {total / len(loader):.2e}")

    print("Training potentials")
    evaluate(model, V_train, psi_train, E_train)
    print("Unseen potentials")
    evaluate(model, V_test, psi_test, E_test)
    print("Baseline: the average training psi for every unseen potential")
    evaluate(lambda V: psi_train.mean(0).expand_as(V), V_test, psi_test, E_test)

    (ROOT / "results").mkdir(exist_ok=True)
    model.save(str(ROOT / "results" / "ground_state_fno.mdlus"))


if __name__ == "__main__":
    main()