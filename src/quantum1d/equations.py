"""The Schrodinger equation, written symbolically for PhysicsNeMo."""

from physicsnemo.sym.eq.pde import PDE
from sympy import Function, Rational, Symbol


class Schrodinger1D(PDE):
    """-1/2 psi'' + V psi - E psi, which is zero when psi and E are a solution.

    PhysicsInformer supports at most three coordinates (x, y, z), so this
    approach stops at three particles in 1D.
    """

    def __init__(self):
        self.dim = 1
        x = Symbol("x")
        psi, V, E = Function("psi")(x), Function("V")(x), Function("E")(x)
        self.equations = {
            "schrodinger": -Rational(1, 2) * psi.diff(x, 2) + V * psi - E * psi
        }
