"""Unified registry of all 8 Iron Atoms mathematical micro-kernels."""
from __future__ import annotations

from typing import Any, Callable, Dict, Mapping

from . import (
    atom1_cliff_arb,
    atom2_active_interrogator,
    atom3_native_superopt,
    atom4_stochastic_regime_core,
    atom5_formal_symbolic_core,
    atom6_graph_ot_core,
    atom7_causal_bandit_core,
    atom8_streaming_spectral_core,
)

ATOM_REGISTRY: Dict[str, Callable[[Dict[str, Any]], Dict[str, Any]]] = {
    "atom1_cliff_arb": atom1_cliff_arb.execute,
    "atom2_active_interrogator": atom2_active_interrogator.execute,
    "atom3_native_superopt": atom3_native_superopt.execute,
    "atom4_stochastic_regime_core": atom4_stochastic_regime_core.execute,
    "atom5_formal_symbolic_core": atom5_formal_symbolic_core.execute,
    "atom6_graph_ot_core": atom6_graph_ot_core.execute,
    "atom7_causal_bandit_core": atom7_causal_bandit_core.execute,
    "atom8_streaming_spectral_core": atom8_streaming_spectral_core.execute,
}

ATOM_ALIASES: Dict[str, str] = {
    "atom1": "atom1_cliff_arb",
    "atom2": "atom2_active_interrogator",
    "atom3": "atom3_native_superopt",
    "atom4": "atom4_stochastic_regime_core",
    "atom5": "atom5_formal_symbolic_core",
    "atom6": "atom6_graph_ot_core",
    "atom7": "atom7_causal_bandit_core",
    "atom8": "atom8_streaming_spectral_core",
}


def list_atoms() -> list[str]:
    """Return canonical sorted list of all registered L1 mathematical atoms."""
    return list(ATOM_REGISTRY.keys())


def resolve_atom_id(atom_id: str) -> str:
    """Resolve canonical name or short alias (`atom1`..`atom8`)."""
    key = str(atom_id or "").strip()
    canonical = ATOM_ALIASES.get(key, key)
    if canonical not in ATOM_REGISTRY:
        raise KeyError(f"Unknown atom_id {atom_id!r}; expected one of {sorted(ATOM_REGISTRY)}")
    return canonical


def execute_atom(atom_id: str, payload: Mapping[str, Any]) -> Dict[str, Any]:
    """Execute any registered L1 mathematical atom via the unified ABI."""
    canonical = resolve_atom_id(atom_id)
    return ATOM_REGISTRY[canonical](dict(payload))


__all__ = [
    "ATOM_ALIASES",
    "ATOM_REGISTRY",
    "atom1_cliff_arb",
    "atom2_active_interrogator",
    "atom3_native_superopt",
    "atom4_stochastic_regime_core",
    "atom5_formal_symbolic_core",
    "atom6_graph_ot_core",
    "atom7_causal_bandit_core",
    "atom8_streaming_spectral_core",
    "execute_atom",
    "list_atoms",
    "resolve_atom_id",
]
