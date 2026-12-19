"""Training a wavefunction to find the ground state."""

import numpy as np
import torch
from physicsnemo.sym.eq.phy_informer import PhysicsInformer

from quantum1d.equations import Schrodinger1D
from quantum1d.wavefunction import make_grid, normalised_state


def train_ground_state(
    model, potential, n_points=256, n_steps=4000, learning_rate=2e-3, grad_method="autodiff", verbose=True
):
    """Train model in place. Returns its history as rows of (step, energy)."""
    device = next(model.parameters()).device
    x = make_grid(model.half_width, n_points, device)
    informer = PhysicsInformer(
        required_outputs=["schrodinger"],
        equations=Schrodinger1D(),
        grad_method=grad_method,
        fd_dx=2 * model.half_width / (n_points - 1),
        device=device,
    )
    optimiser = torch.optim.Adam(model.parameters(), lr=learning_rate)
    # Shrink the learning rate smoothly so training settles at the end.
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimiser, n_steps, eta_min=learning_rate / 100
    )


    history = []
    
    for step in range(n_steps + 1):
        optimiser.zero_grad()
        psi, energy = normalised_state(model, x, potential, grad_method)

        inputs = {"psi": psi, "V": potential(x), "E": energy.expand_as(psi)}
        if grad_method == "autodiff":
            inputs["coordinates"] = x
        else:  # grid methods expect (batch, channel, points)
            inputs = {name: f.T.unsqueeze(0) for name, f in inputs.items()}
        residual = informer.forward(inputs)["schrodinger"]
        equation_error = (residual**2).mean()

        # Every wavefunction has energy >= the ground state's (the variational
        # principle), so pushing the energy down steers us to the ground state.
        # The equation error is an extra check that we have a true solution.
        loss = energy + equation_error
        loss.backward()
        optimiser.step()
        schedule.step()

        if step % 50 == 0:
            history.append((step, energy.item()))
        if verbose and step % 500 == 0:
            print(
                f"  step {step:5d}   E = {energy.item():.6f}"
                f"   equation error = {equation_error.item():.1e}"
            )
    return np.array(history)
    
