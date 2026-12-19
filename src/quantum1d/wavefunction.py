"""The neural-network wavefunction, and how to measure its energy."""

import torch
from physicsnemo.models.mlp import FullyConnected
from physicsnemo.models.fno import FNO


class BoxWavefunction(torch.nn.Module):
    """An unnormalised psi(x) that is zero at the edges of the box."""

    def __init__(self, half_width=6.0, num_layers=3, layer_size=64):
        super().__init__()
        self.half_width = half_width
        self.net = FullyConnected(
            in_features=1,
            out_features=1,
            num_layers=num_layers,
            layer_size=layer_size,
            activation_fn="tanh",  # smooth, so its second derivative is well behaved
        )

    def forward(self, x):
        scaled = x / self.half_width
        return self.net(scaled) * (1 - scaled**2)

class FNOBox(torch.nn.Module):
    """An unnormalised psi on a whole grid, zero at the edges of the box."""
    pointwise = False # psi at one point depends on every x, so no autodiff
    def __init__(self, half_width=6.0):
        super().__init__()
        self.half_width = half_width
        self.net = FNO(
            in_channels=1,
            out_channels=1,
            dimension=1,
            latent_channels=12,
            num_fno_layers=3,
            num_fno_modes=8,
            padding=8,
            decoder_layers=1,
            decoder_layer_size=32,
            activation_fn="tanh",
            coord_features=False, # because x is already the input
        )

    def forward(self, x):
        scaled = x  / self.half_width
        field = scaled.T.unsqueeze(0) # (N, 1) -> (1, 1, N) as required for FNO
        return self.net(field)[0].T * (1 - scaled**2)


def make_grid(half_width, n_points, device="cpu"):
    """Evenly spaced points of shape (n_points, 1), ready for derivatives."""
    x = torch.linspace(-half_width, half_width, n_points, device=device)
    return x.unsqueeze(1).requires_grad_(True)


def normalised_state(model, x, potential, grad_method="autodiff"):
    """Return psi (normalised) and its energy on the evenly spaced points x."""
    if grad_method == "autodiff" and not getattr(model, "pointwise", True):
        raise ValueError(
            f"{type(model).__name__} mixes grid points, so autodiff gives the wrong "
            "dpsi/dx. Use grad_method='finite_difference'."
        )
    dx = (x[1] - x[0]).detach()

    # The norm uses every point, so without detach() the derivative d/dx below
    # would wrongly include the norm, giving energies below the true minimum.
    norm = torch.sqrt((model(x.detach()) ** 2).sum() * dx)
    psi = model(x) / norm

    if grad_method == "autodiff":
        dpsi = torch.autograd.grad(psi.sum(), x, create_graph=True)[0]
    elif grad_method == "finite_difference":
        dpsi = (psi[1:] - psi[:-1]) / dx  # slopes between points: one fewer value
    else:
        raise ValueError(f"Unknown grad_method: {grad_method!r}")

    kinetic = (0.5 * dpsi**2).sum() * dx
    potential_energy = (potential(x) * psi**2).sum() * dx
    return psi, kinetic + potential_energy