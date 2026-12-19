"""The neural-network wavefunction, and how to measure its energy."""

import torch
from physicsnemo.models.mlp import FullyConnected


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


def make_grid(half_width, n_points, device="cpu"):
    """Evenly spaced points of shape (n_points, 1), ready for derivatives."""
    x = torch.linspace(-half_width, half_width, n_points, device=device)
    return x.unsqueeze(1).requires_grad_(True)


def normalised_state(model, x, potential):
    """Return psi (normalised) and its energy on the evenly spaced points x."""
    dx = (x[1] - x[0]).detach()

    # The norm uses every point, so without detach() the derivative d/dx below
    # would wrongly include the norm, giving energies below the true minimum.
    norm = torch.sqrt((model(x.detach()) ** 2).sum() * dx)
    psi = model(x) / norm

    dpsi = torch.autograd.grad(psi.sum(), x, create_graph=True)[0]
    energy = (0.5 * dpsi**2 + potential(x) * psi**2).sum() * dx
    return psi, energy
