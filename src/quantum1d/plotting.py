"""Plots shared by the scripts. Each function returns a figure to save."""

import matplotlib
import numpy as np
from matplotlib.figure import Figure

INK, MUTED, GRID, AXIS, BLUE = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#257de0"
matplotlib.rcParams["font.sans-serif"] = ["Segoe UI", "DejaVu Sans"]


def _style(ax):
    ax.title.set_color(INK)
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(AXIS)
    ax.tick_params(colors=MUTED, length=0)
    ax.xaxis.label.set_color(MUTED)
    ax.yaxis.label.set_color(MUTED)


def compare_ground_state(x, psi_reference, psi_network, history, reference_energy):
    """Wavefunctions, their difference, and the energy error during training."""
    fig = Figure(figsize=(13, 4), layout="constrained")
    left, middle, right = fig.subplots(1, 3)

    every = max(1, len(x) // 25)
    left.plot(x, psi_reference, color=MUTED, lw=2, label="Finite differences")
    left.plot(
        x[::every], psi_network[::every], "o", color=BLUE, ms=7, mec="white", mew=1.5,
        label="Neural network",
    )
    left.set(title="Ground-state wavefunction", xlabel="x", ylabel="ψ(x)")
    left.set_ylim(top=1.3 * np.max(psi_reference))  # leave room for the legend
    left.legend(frameon=False, loc="upper left", labelcolor=INK)

    middle.plot(x, psi_network - psi_reference, color=BLUE, lw=2)
    middle.set(
        title="Wavefunction error", xlabel="x", ylabel="network − finite differences"
    )
    middle.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))

    right.semilogy(
        history[:, 0], np.abs(history[:, 1] - reference_energy), color=BLUE, lw=2
    )
    right.set(
        title="Energy error during training", xlabel="training step",
        ylabel="|E − finite differences|",
    )

    for ax in (left, middle, right):
        _style(ax)
    return fig


def compare_wavefunctions(x, cases):
    """One panel per case. Each case is (title, psi_reference, psi_network)."""
    fig = Figure(figsize=(4.3 * len(cases), 3.8), layout="constrained")
    axes = fig.subplots(1, len(cases), sharey=True, squeeze=False)[0]
    every = max(1, len(x) // 40)
    for ax, (title, psi_reference, psi_network) in zip(axes, cases):
        ax.plot(x, psi_reference, color=MUTED, lw=2, label="Finite differences")
        ax.plot(
            x[::every], psi_network[::every], "o", color=BLUE, ms=6, mec="white", mew=1,
            label="FNO",
        )
        ax.set(title=title, xlabel="x")
        _style(ax)
    top = max(np.max(reference) for _, reference, _ in cases)
    axes[0].set_ylim(top=1.35 * top)  # leave room for the legend
    axes[0].set_ylabel("ψ(x)")
    axes[0].legend(frameon=False, loc="upper left", labelcolor=INK)
    return fig
