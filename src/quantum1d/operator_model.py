import physicsnemo
import torch
from physicsnemo.models.fno import FNO

class GroundStateFNO(physicsnemo.Module):
    def __init__(self, latent_channels=32, num_fno_layers=4, num_fno_modes=16):
        super().__init__()
        self.net = FNO(
            in_channels=1, out_channels=1, dimension=1, padding=8, 
            latent_channels=latent_channels,
            num_fno_layers=num_fno_layers,
            num_fno_modes=num_fno_modes,
        )

    def forward(self, V):
        psi = self.net((V.clamp(max=20) / 10).unsqueeze(1)).squeeze(1)
        x = torch.linspace(-1, 1, V.shape[-1], device=V.device)
        return psi * (1 - x**2)


def normalise(psi, dx):
    """Scale each psi so that the integral of psi^2 is 1."""

    return psi / torch.sqrt((psi**2).sum(-1, keepdim=True) * dx)

def energy(psi, V, dx):
    """Energy of each psi in the batch. psi must already be normalised."""
    dpsi = (psi[:, 1:] - psi[:, :-1]) / dx
    return ((0.5 * dpsi**2).sum(-1) + (V * psi**2).sum(-1)) * dx