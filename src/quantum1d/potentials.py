"""Potential energies V(x) for one particle.

These work on both NumPy arrays and PyTorch tensors. To add one, write a
function that takes x and returns V(x) with the same shape.
"""


def harmonic(x):
    """Harmonic trap. Exact energies: 0.5, 1.5, 2.5, ..."""
    return 0.5 * x**2


def double_well(x):
    """Two wells at x = -2 and x = 2, separated by a barrier of height 2."""
    return 0.125 * (x**2 - 4) ** 2
