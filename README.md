# Iron Atoms `v2.2.2` — Iron-Router LLM Cost Proxy, Standalone MCP Server, Dual-Rail Fiat/x402 Clearing & `<64 KB` WASM Runtime

[![Indexed on TensorBlock MCP Index](https://mcp-index.tensorblock.co/v1/servers/github-pjrpjr-iron-atoms-f5134059/badge.svg)](https://www.tensorblock.co/mcp/servers/github-pjrpjr-iron-atoms-f5134059)

> **1-Line Drop-In AI API Cost Slasher (`Iron-Router`)**: `OPENAI_BASE_URL=https://ironrouter.fastmesh.dev/v1` (zero-install hosted proxy, free-tier default or BYOK + signed savings receipts) or self-host locally at `http://127.0.0.1:8787/v1` — cut OpenAI / Claude / Gemini API spend by **60–95%** with **zero third-party dependencies**.  
> **Live Hosted Proxy Health**: https://ironrouter.fastmesh.dev/health  
> **Product Homepage**: https://pjrpjr.github.io/iron-atoms/  
> **Interactive 47 KB Rust WASM Playground**: https://pjrpjr.github.io/iron-atoms/playground.html  
> **Instant 1-Click Card / Apple Pay Checkout (No Login Wall)**: [$9 Starter (1,000 Credits)](https://www.creem.io/product/prod_dSJzhskuczwmXFNUQrBcj) · [$49/mo Pro (7,500 Credits/mo)](https://www.creem.io/product/prod_6A983quhQWiEb8d2R163H0) · [$79 Prepaid Wallet (+15%)](https://www.creem.io/product/prod_4TXd1wGn4p1yOlHy9YEfqe) · [$199 Team Scale (40,000 Credits)](https://www.creem.io/product/prod_N8uVpvCs1AFkXfw2rWkeZ) · [API Wallet](https://bazaar.fastmesh.dev/wallet)  
> **1-Click Direct Streamable HTTP MCP (Card/Apple Pay or Base Mainnet USDC x402, `$0` on failed proof)**: `https://bazaar.fastmesh.dev/x402/cards/iron_router_compile_out_spend_clearing_v1/mcp`  
> **Official MCP Registry (`v2.2.2` OCI + Streamable HTTP)**: `io.github.pjrpjr/iron-atoms` · [Glama MCP Connector](https://glama.ai/mcp/connectors/io.github.pjrpjr/iron-atoms)  
> **Multi-Arch Docker (GHCR)**: `ghcr.io/pjrpjr/iron-atoms:latest` · **Homebrew**: `brew install pjrpjr/sovereign/iron-router`

---

## 1. Flagship Compile-Out-Spend Proxy & MCP Server (`Iron-Router`)

Point **any** OpenAI-compatible SDK, coding agent, Cursor/Cline/LangChain/CrewAI client, or shell pipeline at `Iron-Router` in 1 line:

```bash
# Option A: Instant Hosted Public Proxy (zero install, free-tier or BYOK, live signed savings receipts)
export OPENAI_BASE_URL=https://ironrouter.fastmesh.dev/v1
curl -s https://ironrouter.fastmesh.dev/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"gpt-4o","messages":[{"role":"user","content":"Hello"}]}'

# Option B: Self-Host via Homebrew (macOS / Linux)
brew install pjrpjr/sovereign/iron-router
iron-router proxy --port 8787

# Option C: Multi-arch Docker (GHCR, linux/amd64 + linux/arm64)
docker run -p 8787:8787 ghcr.io/pjrpjr/iron-atoms:latest proxy --host 0.0.0.0 --port 8787

# Option D: Instant zero-install local proxy directly from GitHub Release wheel via uvx:
uvx --from https://github.com/pjrpjr/iron-atoms/releases/download/v2.2.2/iron_atoms_core-2.2.2-py3-none-any.whl \
  iron-atoms-core proxy --port 8787

# Then point any OpenAI SDK / Agent at your local Iron-Router (or hosted https://ironrouter.fastmesh.dev/v1):
export OPENAI_BASE_URL=http://127.0.0.1:8787/v1

# Run standalone zero-dependency STDIO MCP server (Claude Desktop / Cursor / Windsurf):
docker run -i --rm ghcr.io/pjrpjr/iron-atoms:latest mcp-serve

# Generate an exact-Fraction monthly/annual savings quote & Ed25519 verifiable receipt offline:
iron-router clearing-quote --model anthropic/claude-sonnet-4.6 --monthly-requests 200000 --sign
```

Test routing savings immediately without spending a single cent (`--dry-run-route`, 100% offline-capable):

```bash
iron-atoms-core proxy --dry-run-route \
  --model anthropic/claude-sonnet-4.6 \
  --prompt "Write a Python function def merge_intervals(xs): with pytest tests."
```

### How `Iron-Router` Compiles Out 60–95% of LLM Spend
- **Live + Offline-Cached Multi-Market Pricing**: Ships with a real cryptographically receipted snapshot of **455 OpenRouter LLM models** and **458 live GPU offers** (Vast.ai / RunPod / Shadeform), plus `--refresh` live HTTPS catalog refresh.
- **Atom 1 Pareto Cost-Cliff Routing (`atom1_cliff_arb`)**: Computes the exact $O(N \log N)$ 2D Pareto frontier `(min USD/1M tokens, max capability quality)` across eligible models matching context length, vision, coding, and reasoning constraints, then bisects the exact cost-explosion knee before pricing spikes 5x–20x.
- **Atom 4 Ville Anytime-Valid E-Process Circuit Breaker (`atom4_stochastic_regime_core`)**: Monitors live upstream latency and price-surge drift with strict Ville Type-I error control ($\alpha = 0.01$); trips automatically on latency spikes or HTTP 429/5xx bursts and fails over to the next Pareto-optimal model.
- **Transparent Savings Headers on Every Response**:
  - `X-Iron-Router-Selected-Model`
  - `X-Iron-Router-Saved-Pct`
  - `X-Iron-Router-Baseline-USD`
  - `X-Iron-Router-Routed-USD`
  - `X-Iron-Router-Circuit-State`
- **Strict Zero-Secret Passthrough**: Caller `Authorization` headers are forwarded solely in-memory to the pinned HTTPS upstream with redirect-blocking (`_NoRedirectHandler`), zero disk/log persistence, and automatic secret redaction on error paths.
- **Built-in Telemetry & GPU Build-vs-Buy Crossover**: Query `GET /health`, `GET /v1/models`, and `GET /v1/iron/stats` for real-time cumulative USD saved and live A100/H100/RTX-4090 spot-GPU self-hosting floors.

---

## 2. Packages

| Package | Registry Target | Runtime Dependencies | Highlights |
| :--- | :--- | :---: | :--- |
| **`iron-atoms-core`** (`packages/iron-atoms-core`) | PyPI / GitHub Release (`Python >=3.12`) | **0** (stdlib only) | **`Iron-Router`** OpenAI-compatible cost-saving proxy, all **8/8** mathematical micro-kernels (`atom1`–`atom8`), sanitized **E20 x402 Base Mainnet USDC** client SDK, Kernel ABI v5 & Guillotine, OpenAPI 3.1 + MCP schemas, bundled `<64 KB` WASM & CLI |
| **`@iron-atoms/wasm-core`** (`packages/wasm-core`) | npm (`Node >=18`, Browser, CF Workers) | **0** | `45.90 KB` (`47,002 B < 64 KB`) zero-import Rust `no_std` WASM binary, ESM wrapper, full TypeScript `.d.ts` declarations, Cloudflare Worker adapter & auditable Rust source |

---

## 3. All 8 Mathematical Micro-Kernels (`iron_atoms_core.atoms`)

1. **`atom1_cliff_arb`** — Piecewise nonlinear cliff bisection + Golden-section optimizer, exact negative-price + BESS Bellman DP, reservation-floor inference, and multi-objective Pareto freight rerouting.
2. **`atom2_active_interrogator`** — Rivest-Schapire $L^*$ Mealy machine learner, Chow W-method conformance verifier, iterative Tarjan SCC policy paradox model checker, and zero-regex Pure-AST Python security scanner.
3. **`atom3_native_superopt`** — Zero-copy CPython C-API / `ctypes` / Rust `cdylib` native compiler, differential equivalence oracle, and Pareto species racer with pluggable cloud execution.
4. **`atom4_stochastic_regime_core`** — Anytime-valid Ville two-sample E-Process + causal CUSUM regime break detector, exact Markov chain Parrondo paradox proof + Shannon volatility harvester, and Hosking-Wallis PWM-GPD EVT contagion shield.
5. **`atom5_formal_symbolic_core`** — Exact arbitrary-precision `Fraction` RREF / nullspace / two-phase Bareiss Simplex LP, polytope arbitrage verifier, inductive ledger conservation auditor + Lean 4 proof emitter, and compositional symbolic rule equivalence prover + SMT-LIB2 emitter.
6. **`atom6_graph_ot_core`** — SPFA negative-cycle arbitrage finder, Dinic max-flow / min-cut with residual sensitivity, successive shortest-path min-cost flow, and dense + Kronecker-factored over-relaxed Sinkhorn Optimal Transport.
7. **`atom7_causal_bandit_core`** — Cross-fitted Doubly-Robust AIPW / DML causal estimator (Cholesky ridge + IRLS propensity + EIF inference), Frank-Wolfe simplex Synthetic Control with placebo p-values, and Sherman-Morrison $O(d^2)$ contextual pricing bandit (LinUCB / Thompson + PAVA monotone guardrail).
8. **`atom8_streaming_spectral_core`** — Fast Incremental-Gram Frequent Directions streaming spectral sketching with exact covariance/Frobenius bounds, column-major Randomized Nyström low-rank KRR, and full-reorthogonalized Lanczos + Weyl/Davis-Kahan certified spectral drift detection.

---

## 4. Sanitized Zero-Dependency x402 Base Mainnet USDC SDK (`iron_atoms_core.x402`)

Pure-Python 3.12+ Ethereum Keccak-256, EIP-712 `TransferWithAuthorization` (ERC-3009) bit-exact against Base Mainnet USDC (`eip155:8453`), secp256k1 `ecrecover_address`, hard `max_price_micros` + thread-safe `session_budget_micros` ledger, immutable `Idempotency-Key`, fail-closed unpinned `expected_pay_to` protection, and `GET /receipt/{run_id}` reconciliation:

```python
from iron_atoms_core import X402BazaarClient, compute_eip712_domain_separator

with X402BazaarClient() as client:
    desc = client.get_x402_info(pin_from_response=True)
    print(desc.network, desc.readiness, desc.pay_to)
```

---

## 5. Quickstart & Verification

### Python (`iron-atoms-core` `v2.2.2`)

```bash
# Run directly with uvx (zero install) or pip install from Release wheel:
uvx --no-cache --from https://github.com/pjrpjr/iron-atoms/releases/download/v2.2.2/iron_atoms_core-2.2.2-py3-none-any.whl iron-atoms-core doctor

# CLI commands:
iron-atoms-core doctor
iron-atoms-core proxy --port 8787 --dry-run-route
iron-atoms-core proxy --dry-run-route --model openai/gpt-4o --prompt "Write a lock-free ring buffer in C"
iron-atoms-core atoms
iron-atoms-core wasm-verify
iron-atoms-core ast-scan ./packages/iron-atoms-core/src
```

### JavaScript / TypeScript / Cloudflare Worker (`@iron-atoms/wasm-core`)

```js
import { createIronAtoms } from "@iron-atoms/wasm-core";

const atoms = await createIronAtoms();
const dp = atoms.dispatchNegPrice(
  [-120, -45, 25, 180, -90, -150, -30, 60, 240, 190, -75],
  { power_kw: 100, battery_kwh: 25, min_run_slots: 2, fee_per_kwh: 0.01 },
);
console.log(dp.optimal_profit, dp.fixed_point_verified);
```

### One-Click Reproducible SOTA Benchmarks & Strict Security Audit

```bash
python3 -W error::ResourceWarning benchmarks/reproduce_sota_benchmarks.py --mode quick
python3 -W error::ResourceWarning scripts/release_security_audit.py --root . --strict
```

## License

MIT — see [LICENSE](./LICENSE).
