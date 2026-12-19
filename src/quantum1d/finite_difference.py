"""Reference solutions from finite differences: accurate, but few particles only."""

import numpy as np


def solve(potential, half_width=6.0, n_points=1001, n_states=3):
    """Find the lowest states of one particle in a box from -half_width to half_width.

    Returns
    -------
    x : array of shape (n_points,)
    energies : array of shape (n_states,), lowest first
    states : array of shape (n_points, n_states), one normalised psi per column
    """
    x = np.linspace(-half_width, half_width, n_points)
    dx = x[1] - x[0]
    # psi''(x) is approximately (psi[i-1] - 2 psi[i] + psi[i+1]) / dx^2, so the
    # Hamiltonian is a matrix with three non-zero diagonals.
    off_diagonal = np.full(n_points - 1, -0.5 / dx**2)
    hamiltonian = (
        np.diag(1.0 / dx**2 + potential(x))
        + np.diag(off_diagonal, 1)
        + np.diag(off_diagonal, -1)
    )
    energies, states = np.linalg.eigh(hamiltonian)  # sorted from lowest energy up
    states = states / np.sqrt(dx)  # so that the integral of psi^2 is 1
    return x, energies[:n_states], states[:, :n_states]
