# `iron-atoms-core` (`v2.0.0`)

Zero-dependency Python 3.12+ library and CLI bundling **`Iron-Router`** (a drop-in 1-line `OPENAI_BASE_URL` Compile-Out-Spend proxy cutting LLM API spend by 60–95%), all **8/8 Iron Atoms mathematical micro-kernels**, sanitized **E20 x402 Base Mainnet USDC** client SDK, Kernel ABI v5 & Anti-Incremental Guillotine evaluator, OpenAPI 3.1 & MCP tool schemas, and the verified `<64 KB` zero-import Rust/WebAssembly edge bundle.

## Installation & Instant 1-Line Proxy

```bash
# Instant zero-install run via uvx:
uvx --from https://github.com/pjrpjr/iron-atoms/releases/download/v2.0.0/iron_atoms_core-2.0.0-py3-none-any.whl \
  iron-atoms-core proxy --port 8787

# Point any OpenAI SDK / Agent at Iron-Router:
export OPENAI_BASE_URL=http://127.0.0.1:8787/v1
```

Zero third-party runtime dependencies (`dependencies = []`).

## Included Capabilities

- **`iron_atoms_core.router` (`Iron-Router`)**: OpenAI `/v1/chat/completions` & `/v1/models` compatible HTTP proxy combining live + offline-cached 455 OpenRouter / 458 GPU pricing data, Atom 1 Pareto cost-cliff routing, Atom 4 Ville E-Process latency/price circuit breaker, `--dry-run-route`, and transparent `X-Iron-Router-*` cost-savings headers.
- **`iron_atoms_core.x402`**: Zero-dep Base Mainnet USDC EIP-712 ERC-3009 x402 client SDK with pure-Python Keccak-256, `ecrecover`, hard budget caps, and fail-closed pinning.
- **`iron_atoms_core.atoms.atom1_cliff_arb` .. `atom8_streaming_spectral_core`**: All 8 mathematical micro-kernels (`atom1` cliff bisection/DP, `atom2` $L^*$/Tarjan/Pure-AST security, `atom3` native C-API superopt, `atom4` Ville E-Process/Parrondo/EVT, `atom5` exact rational LP/Lean 4, `atom6` SPFA/Dinic/Sinkhorn OT, `atom7` AIPW/Synthetic Control/LinUCB bandit, `atom8` Frequent Directions/Randomized Nyström/Lanczos spectral drift).

## CLI

```bash
iron-atoms-core doctor
iron-atoms-core proxy --port 8787
iron-atoms-core proxy --dry-run-route --model openai/gpt-4o --prompt "Write a binary search tree in Rust"
iron-atoms-core atoms
iron-atoms-core wasm-verify --binary-only
iron-atoms-core ast-scan path/to/python_project
```
