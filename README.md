# Iron Atoms Open-Source Release Suite

> **Live Zero-Backend Browser WASM Playground**: https://pjrpjr.github.io/iron-atoms/  
> **Live Public x402 / MCP Gateway**: `https://store-v2.206.189.67.53.sslip.io` (`Base Mainnet USDC x402 ready`)


Zero-dependency mathematical micro-kernels (`Atom 1` through `Atom 7`), a `<64 KB` zero-import Rust/WebAssembly edge runtime (`@iron-atoms/wasm-core`), a pure-stdlib Python/MCP SDK (`iron-atoms-core`), and a one-click reproducible SOTA benchmark verification harness.

## Packages

| Package | Registry Target | Runtime Dependencies | Highlights |
| :--- | :--- | :---: | :--- |
| **`iron-atoms-core`** (`packages/iron-atoms-core`) | PyPI (`Python >=3.12`) | **0** (stdlib only) | All 7 mathematical micro-kernels (`atom1`–`atom7`), Kernel ABI v5 & Guillotine, pure-stdlib REST/MCP client SDK, OpenAPI 3.1 + MCP schemas, bundled `<64 KB` WASM asset & CLI |
| **`@iron-atoms/wasm-core`** (`packages/wasm-core`) | npm (`Node >=18`, Browser, CF Workers) | **0** | `45.90 KB` (`47,002 B < 64 KB`) zero-import Rust `no_std` WASM binary, ESM wrapper, full TypeScript `.d.ts` declarations, Cloudflare Worker adapter & auditable Rust source |

## Seven Mathematical Micro-Kernels (`iron_atoms_core.atoms`)

1. **`atom1_cliff_arb`** — Piecewise nonlinear cliff bisection + Golden-section optimizer, exact negative-price + BESS Bellman DP, reservation-floor inference, and multi-objective Pareto freight rerouting.
2. **`atom2_active_interrogator`** — Rivest-Schapire $L^*$ Mealy machine learner, Chow W-method conformance verifier, iterative Tarjan SCC policy paradox model checker, and zero-regex Pure-AST Python security scanner.
3. **`atom3_native_superopt`** — Zero-copy CPython C-API / `ctypes` / Rust `cdylib` native compiler, differential equivalence oracle, and Pareto species racer with pluggable cloud execution.
4. **`atom4_stochastic_regime_core`** — Anytime-valid Ville two-sample E-Process + causal CUSUM regime break detector, exact Markov chain Parrondo paradox proof + Shannon volatility harvester, and Hosking-Wallis PWM-GPD EVT contagion shield.
5. **`atom5_formal_symbolic_core`** — Exact arbitrary-precision `Fraction` RREF / nullspace / two-phase Bareiss Simplex LP, polytope arbitrage verifier, inductive ledger conservation auditor + Lean 4 proof emitter, and compositional symbolic rule equivalence prover + SMT-LIB2 emitter.
6. **`atom6_graph_ot_core`** — SPFA negative-cycle arbitrage finder, Dinic max-flow / min-cut with residual sensitivity, successive shortest-path min-cost flow, and dense + Kronecker-factored over-relaxed Sinkhorn Optimal Transport.
7. **`atom7_causal_bandit_core`** — Cross-fitted Doubly-Robust AIPW / DML causal estimator (Cholesky ridge + IRLS propensity + EIF inference), Frank-Wolfe simplex Synthetic Control with placebo p-values, and Sherman-Morrison $O(d^2)$ contextual pricing bandit (LinUCB / Thompson + PAVA monotone guardrail).

## Quickstart

### 1. Python (`iron-atoms-core`)

Build and install from a clean source checkout (or install the release wheel directly):

```bash
python3 -m pip install --upgrade build "setuptools>=77.0.3"
python3 -m build packages/iron-atoms-core --outdir dist
pip install --no-deps ./dist/iron_atoms_core-1.0.0-py3-none-any.whl
```

```python
from iron_atoms_core import execute_atom, inspect_wasm_binary

# Atom 1: Exact negative electricity price + BESS Bellman DP
dp = execute_atom("atom1_cliff_arb", {
    "op": "dispatch_neg_price",
    "prices": [-120, -45, 25, 180, -90, -150, -30, 60, 240, 190, -75],
    "power_kw": 100.0,
    "battery_kwh": 25.0,
    "min_run_slots": 2,
    "fee_per_kwh": 0.01,
})
print("Optimal profit:", dp["optimal_profit"])

# Atom 5: Exact rational conservation & LP audit (zero float drift)
arb = execute_atom("atom5_formal_symbolic_core", {
    "op": "verify_polytope_arb",
    "legs": [
        {"name": "YES", "ask": "45/100", "bid": "44/100"},
        {"name": "NO", "ask": "50/100", "bid": "49/100"},
    ],
})
print("Arbitrage edge:", arb["best_edge"])

# Verify bundled <64KB zero-import WASM binary
print(inspect_wasm_binary()["ok"], inspect_wasm_binary()["bytes"])
```

CLI commands:
```bash
iron-atoms-core doctor
iron-atoms-core atoms
iron-atoms-core wasm-verify
iron-atoms-core ast-scan ./packages/iron-atoms-core/src
```

### 2. JavaScript / TypeScript / Edge (`@iron-atoms/wasm-core`)

```js
import { createIronAtoms } from "@iron-atoms/wasm-core";

const atoms = await createIronAtoms();
const dp = atoms.dispatchNegPrice(
  [-120, -45, 25, 180, -90, -150, -30, 60, 240, 190, -75],
  { power_kw: 100, battery_kwh: 25, min_run_slots: 2, fee_per_kwh: 0.01 },
);
console.log(dp.optimal_profit, dp.fixed_point_verified);
```

Run E2E & `.d.ts` verification in Node.js:
```bash
cd packages/wasm-core
npm test
npm pack --dry-run
```

### 3. One-Click Reproducible SOTA Benchmark Suite

Runs real head-to-head SOTA comparisons across all 7 atoms and the WASM edge runtime (zero paper-floor denominators, strict numerical/exact equivalence checks). Automatically upgrades to live `scipy`, `numpy`, `z3`, `wasmtime`, and `node` baselines when present in the environment:

```bash
python3 benchmarks/reproduce_sota_benchmarks.py --mode quick
python3 benchmarks/reproduce_sota_benchmarks.py --mode full --json-out benchmark_report.json
```

### 4. ISO C11 Atomic Kernels: ASan/UBSan 10k-Vector Parity Fuzzer & Benchmark Harness

Compiles the packaged ISO C11 kernels (`iron_atoms_core/c11/iron_atoms_c11.c`, with optional AVX2 SIMD fast-paths and zero-trust bounds/aliasing/NaN guards) under `-fsanitize=address,undefined` (with LeakSanitizer enabled), verifies 10,000 deterministic differential vectors against pure-Python baselines with zero memory errors, and measures head-to-head wall-clock speedups:

```bash
python3 benchmarks/fuzz_c11_parity.py --vectors 10000 --dual-simd-scalar
python3 benchmarks/bench_c11_vs_python.py --mode full --with-asan-fuzz
```

### 5. Security & Release Hygiene Gate

```bash
python3 scripts/release_security_audit.py --root .
```

## License

MIT — see [LICENSE](./LICENSE).
