# `@iron-atoms/wasm-core`

Zero-dependency `<64 KB` (`45.90 KB` / `47,002 B`) Rust `no_std` WebAssembly edge runtime with ESM wrapper, full TypeScript `.d.ts` declarations, and zero-backend Cloudflare Worker handler.

## Kernels Included

- **`bisectCliffs`**: Piecewise nonlinear cliff bisection + Golden-section optimizer (Atom 1).
- **`dispatchNegPrice`**: Exact fixed-point + float64 cross-checked negative-price & BESS Bellman DP (Atom 1).
- **`auditPolicyFsm`**: Iterative Tarjan SCC + symbolic policy paradox model checker (Atom 2).
- **`eprocessRegimeBreak`**: Ville anytime-valid two-sample E-Process + causal CUSUM regime break detector (Atom 4).
- **`evtContagionShield`**: Hosking-Wallis PWM-GPD EVT + multi-word POPCNT systemic contagion shield (Atom 4).

## Quickstart (Node.js / Browser / Cloudflare Workers)

```ts
import { createIronAtoms } from "@iron-atoms/wasm-core";

const atoms = await createIronAtoms();
const res = atoms.dispatchNegPrice(
  [-120, -45, 25, 180, -90, -150, -30, 60, 240, 190, -75],
  { power_kw: 100, battery_kwh: 25, min_run_slots: 2, fee_per_kwh: 0.01 },
);
console.log(res.optimal_profit, res.fixed_point_verified);
```

## Security Properties

- `0` runtime npm dependencies.
- `0` WebAssembly host imports (pure linear-memory compute).
- Explicit ABI bounds, alignment, aliasing, and NaN/Inf guards (`WasmKernelError`).
- Prototype-pollution guards on all dynamic object keys.
