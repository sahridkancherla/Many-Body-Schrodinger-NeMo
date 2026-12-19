"""Generate random potentials and their ground states to train and test FNO on many problems."""

import numpy as np
import matplotlib.pyplot as plt

from quantum1d import finite_difference as fd

def random_potentials(x, rng):
    omega, centre = rng.uniform(0.8, 1.3), rng.uniform(-1, 1)
    V = 0.5 * omega**2 * (x - centre)**2

    for _ in range(rng.integers(1, 4)):
        height, position, width = rng.uniform(-3, 3), rng.uniform(-3, 3), rng.uniform(0.5, 1.5)
        V = V + height * np.exp(-((x - position) ** 2) / (2 * width**2))
    return V - V.min()

def make_dataset(n, seed, half_width=6.0, n_points=256):
    """Return x, V, psi and E for n random potentials."""
    rng = np.random.default_rng(seed)
    x = np.linspace(-half_width, half_width, n_points)
    V = np.zeros((n, n_points), dtype=np.float32)
    psi = np.zeros((n, n_points), dtype=np.float32)
    E = np.zeros(n, dtype=np.float32)

    for i in range(n):
        random_potential = random_potentials(x, rng)
        _, energies, states = fd.solve(lambda grid: random_potential, half_width, n_points)

        ground = states[:, 0]
        if ground.sum() < 0:  # psi and -psi are the same state, so pick one
            ground = -ground

        V[i], psi[i], E[i] = random_potential, ground, energies[0]

    return x, V, psi, E

if __name__ == "__main__":
    x, V, psi, E = make_dataset(5, seed=42)

    fig, (top, bottom) = plt.subplots(2, 1, sharex=True)
    for i in range(5):
        top.plot(x, V[i])
        bottom.plot(x, psi[i])
    top.set(ylabel="V(x)", ylim=(0, 10))
    bottom.set(xlabel="x", ylabel="ψ(x)")
    plt.show()
