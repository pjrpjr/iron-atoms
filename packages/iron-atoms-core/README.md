# `iron-atoms-core`

Zero-dependency Python 3.12+ library bundling all **7 Iron Atoms mathematical micro-kernels**, Kernel ABI v5 & Anti-Incremental Guillotine evaluator, pure-stdlib REST/MCP client SDK, OpenAPI 3.1 & MCP tool schemas, and the verified `<64 KB` zero-import Rust/WebAssembly edge bundle.

## Installation

```bash
pip install iron-atoms-core
```

Zero third-party runtime dependencies (`dependencies = []`).

## Included Mathematical Micro-Kernels

- `iron_atoms_core.atoms.atom1_cliff_arb`: Piecewise cliff bisection, negative-price + BESS Bellman DP, reservation floor inference, Pareto freight rerouting.
- `iron_atoms_core.atoms.atom2_active_interrogator`: $L^*$ Mealy learner, Chow W-method verifier, Tarjan SCC policy paradox checker, zero-regex Pure-AST security scanner.
- `iron_atoms_core.atoms.atom3_native_superopt`: Zero-copy CPython C-API / `ctypes` / Rust `cdylib` builder, differential equivalence oracle, Pareto species racer.
- `iron_atoms_core.atoms.atom4_stochastic_regime_core`: Ville anytime-valid E-Process + CUSUM regime break detector, Parrondo exact Markov proof, Shannon volatility harvester, Hosking-Wallis PWM-GPD EVT contagion shield.
- `iron_atoms_core.atoms.atom5_formal_symbolic_core`: Exact rational RREF/nullspace/Simplex LP, polytope arbitrage audit, inductive conservation + Lean 4 proof emitter, compositional symbolic rule equivalence + SMT-LIB2 emitter.
- `iron_atoms_core.atoms.atom6_graph_ot_core`: SPFA negative-cycle arbitrage, Dinic max-flow / min-cut with SPOF sensitivity, min-cost flow, dense & Kronecker-factored Sinkhorn Optimal Transport.
- `iron_atoms_core.atoms.atom7_causal_bandit_core`: Cross-fitted Doubly-Robust AIPW/DML, Frank-Wolfe simplex Synthetic Control, Sherman-Morrison contextual pricing bandit (LinUCB/Thompson + PAVA monotone guardrail).

## Quick Example

```python
from iron_atoms_core import ATOM_REGISTRY, execute_atom

print(sorted(ATOM_REGISTRY))
res = execute_atom("atom4_stochastic_regime_core", {
    "op": "parrondo_exact_proof",
    "p_a": 0.495,
    "p_b1": 0.095,
    "p_b2": 0.745,
})
assert res["paradox_proven"] is True
```

## CLI

```bash
iron-atoms-core doctor
iron-atoms-core atoms
iron-atoms-core wasm-verify --binary-only
iron-atoms-core ast-scan path/to/python_project
```
