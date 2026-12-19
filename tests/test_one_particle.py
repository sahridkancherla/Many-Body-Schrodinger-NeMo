"""Check the one-particle code against answers we know exactly."""

import math

import numpy as np
import pytest
import torch

from quantum1d import finite_difference, potentials
from quantum1d.training import train_ground_state
from quantum1d.wavefunction import BoxWavefunction, FNOBox, make_grid, normalised_state


def test_finite_difference_energies():
    _, energies, _ = finite_difference.solve(potentials.harmonic)
    np.testing.assert_allclose(energies, [0.5, 1.5, 2.5], atol=1e-3)


def test_finite_difference_states_are_orthonormal():
    x, _, states = finite_difference.solve(potentials.harmonic)
    np.testing.assert_allclose(
        states.T @ states * (x[1] - x[0]), np.eye(3), atol=1e-10
    )


def test_energy_of_exact_ground_state():
    """The exact psi must give E = 0.5, even when it starts unnormalised.

    This catches the bug where the norm leaks into the derivative.
    """

    def exact(x):
        return 3.0 * torch.exp(-(x**2) / 2)

    psi, energy = normalised_state(exact, make_grid(6.0, 1001), potentials.harmonic)
    assert energy.item() == pytest.approx(0.5, abs=1e-4)
    assert psi.max().item() == pytest.approx(math.pi**-0.25, abs=1e-4)


def test_energy_never_below_ground_state():
    """The variational principle, for networks with random weights."""
    for seed in range(5):
        torch.manual_seed(seed)
        _, energy = normalised_state(
            BoxWavefunction(), make_grid(6.0, 1001), potentials.harmonic
        )
        assert energy.item() >= 0.5


def test_short_training_finds_ground_state():
    torch.manual_seed(0)
    model = BoxWavefunction()
    train_ground_state(model, potentials.harmonic, n_steps=500, verbose=False)
    _, energy = normalised_state(model, make_grid(6.0, 1001), potentials.harmonic)
    assert energy.item() == pytest.approx(0.5, abs=0.01)

@pytest.mark.parametrize("model_class", [BoxWavefunction, FNOBox])
def test_finite_difference_training(model_class):
    torch.manual_seed(0)
    model = model_class()
    method = "finite_difference"
    train_ground_state(
        model, potentials.harmonic, n_steps=500, grad_method=method, verbose=False
    )
    _, energy = normalised_state(model, make_grid(6.0, 256), potentials.harmonic, method)
    _, reference, _ = finite_difference.solve(potentials.harmonic, n_points=256)
    assert energy.item() == pytest.approx(reference[0], abs=0.01)


def test_fno_rejects_autodiff():
    with pytest.raises(ValueError, match="mixes grid points"):
        normalised_state(FNOBox(), make_grid(6.0, 256), potentials.harmonic, "autodiff")