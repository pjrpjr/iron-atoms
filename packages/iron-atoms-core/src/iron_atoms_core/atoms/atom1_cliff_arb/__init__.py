"""Atom 1 (`atom1_cliff_arb`): Piecewise nonlinear cliff solver & optimal dispatch kernel."""
from __future__ import annotations

from .atom_kernel import CliffArbitrageAtom, execute

__all__ = ["CliffArbitrageAtom", "execute"]
