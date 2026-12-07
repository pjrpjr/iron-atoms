"""Zero-dependency CLI for `iron-atoms-core`."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from typing import Any, Sequence

from . import __version__
from .atoms import ATOM_REGISTRY, atom2_active_interrogator, execute_atom, list_atoms
from .bundle import (
    export_wasm_bundle,
    inspect_wasm_binary,
    load_mcp_schema,
    load_openapi_schema,
    verify_bundle_integrity,
)
from .clearing import (
    compute_exact_clearing_quote,
    sign_clearing_receipt_ed25519,
)
from .mcp_server import serve_stdio
from .router import (
    DEFAULT_UPSTREAM_BASE_URL,
    IronRouterEngine,
    PricingCatalog,
    start_proxy_server,
)
from .x402 import BASE_MAINNET_USDC_DOMAIN_SEPARATOR, compute_eip712_domain_separator


def _node_inline_verify_script() -> str:
    return r"""
import fs from "node:fs";
import path from "node:path";
import crypto from "node:crypto";
import { createIronAtoms, createCfWorkerHandler } from "./iron_atoms_wasm.mjs";

const wasmBytes = fs.readFileSync(path.resolve("./iron_atoms_core.wasm"));
const mod = new WebAssembly.Module(wasmBytes);
const imports = WebAssembly.Module.imports(mod);
const exports = WebAssembly.Module.exports(mod).map((e) => e.name);
const sha256 = crypto.createHash("sha256").update(wasmBytes).digest("hex");

const atoms = await createIronAtoms(wasmBytes);
const dp = atoms.dispatchNegPrice([-120, -45, 25, 180, -90, -150, -30, 60, 240, 190, -75], {
  power_kw: 100, battery_kwh: 25, min_run_slots: 2, fee_per_kwh: 0.01, slot_hours: 0.25,
});
const bisect = atoms.bisectCliffs(
  { kind: "tender_scoring", p_bench: 100, unit_cost: 72 },
  70, 130, { tol: 1e-6, coarse_probes: 64 }
);
const ep = atoms.eprocessRegimeBreak([1, 1, 1, 1, 1, 1, 1, 1, 12, 12, 12, 12, 12, 12], {
  alpha: 0.01, baseline_window: 6, tau: 0.5, min_gap: 2,
});
const evt = atoms.evtContagionShield({
  A: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 25, 35],
  B: [1, 2, 2, 3, 4, 5, 6, 7, 8, 9, 24, 33],
});
const worker = createCfWorkerHandler(mod);
const hResp = await worker.fetch(new Request("https://edge.local/health"));
const hBody = await hResp.json();
const rcNull = atoms.ex.a1_dispatch_neg_price(0, 4, 100, 25, 2, 0.01, 0.25, 0.001, 0, 0, 0.9, 20, atoms.ioPtr, atoms.ioPtr + 128);

const ok =
  wasmBytes.length < 65536 &&
  imports.length === 0 &&
  dp.fixed_point_verified === true &&
  dp.optimal_profit > 0 &&
  bisect.optimum !== null &&
  ep.anytime_valid_rejected === true &&
  evt.tail_risk_reduction_pct >= 0 &&
  hResp.status === 200 &&
  hBody.ok === true &&
  rcNull === -1;

process.stdout.write(JSON.stringify({
  ok,
  node_version: process.version,
  wasm_bytes: wasmBytes.length,
  wasm_sha256: sha256,
  imports_count: imports.length,
  exports_count: exports.length,
  dp_optimal_profit: dp.optimal_profit,
  bisect_opt_x: bisect.optimum?.x,
  eprocess_rejected: ep.anytime_valid_rejected,
  evt_risk_reduction_pct: evt.tail_risk_reduction_pct,
  cf_worker_health_ok: hBody.ok,
  null_ptr_guard_rc: rcNull,
}, null, 2) + "\n");
process.exit(ok ? 0 : 1);
"""


def run_wasm_verification(*, binary_only: bool = False, node_bin: str = "node") -> dict[str, Any]:
    """Verify bundled `<64KB` WASM binary statically in Python and optionally live via Node.js."""
    static_info = inspect_wasm_binary()
    if binary_only:
        return {"ok": static_info["ok"], "mode": "binary_only", "binary": static_info}

    resolved_node = shutil.which(node_bin)
    if not resolved_node:
        return {
            "ok": False,
            "mode": "node_missing",
            "error": f"Node.js executable {node_bin!r} not found in PATH (use --binary-only)",
            "binary": static_info,
        }

    with tempfile.TemporaryDirectory(prefix="iron_atoms_core_wasm_") as tmp:
        export_wasm_bundle(tmp)
        script_path = Path(tmp) / "_verify.mjs"
        script_path.write_text(_node_inline_verify_script(), encoding="utf-8")
        proc = subprocess.run(
            [resolved_node, str(script_path)],
            cwd=tmp,
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
    if proc.returncode != 0:
        return {
            "ok": False,
            "mode": "node",
            "returncode": proc.returncode,
            "stdout": proc.stdout[-1000:],
            "stderr": proc.stderr[-1000:],
            "binary": static_info,
        }
    node_out = json.loads(proc.stdout)
    return {
        "ok": bool(static_info["ok"] and node_out.get("ok")),
        "mode": "node",
        "binary": static_info,
        "node_runtime": node_out,
    }


def run_doctor() -> dict[str, Any]:
    """Self-diagnose all 8 mathematical atoms, Iron-Router, x402 EIP-712, asset SHA-256s, and <64KB WASM."""
    integrity = verify_bundle_integrity()
    atom_checks: dict[str, bool] = {}

    dp = execute_atom("atom1_cliff_arb", {
        "op": "dispatch_neg_price",
        "prices": [-100.0, -50.0, 40.0, 120.0],
        "power_kw": 100.0,
        "battery_kwh": 25.0,
        "min_run_slots": 2,
        "fee_per_kwh": 0.01,
    })
    atom_checks["atom1_cliff_arb"] = dp["optimal_profit"] > 0

    a2 = execute_atom("atom2_active_interrogator", {"op": "info"})
    atom_checks["atom2_active_interrogator"] = len(a2["ast_rules"]) == 5

    a3 = execute_atom("atom3_native_superopt", {"action": "capabilities"})
    atom_checks["atom3_native_superopt"] = bool(a3["ok"])

    a4 = execute_atom("atom4_stochastic_regime_core", {"op": "parrondo_exact_proof"})
    atom_checks["atom4_stochastic_regime_core"] = bool(a4["paradox_proven"])

    a5 = execute_atom("atom5_formal_symbolic_core", {
        "op": "verify_polytope_arb",
        "legs": [
            {"name": "YES", "ask": "45/100", "bid": "44/100"},
            {"name": "NO", "ask": "50/100", "bid": "49/100"},
        ],
    })
    atom_checks["atom5_formal_symbolic_core"] = bool(a5["has_positive_arb"])

    a6 = execute_atom("atom6_graph_ot_core", {
        "op": "spfa_negative_cycle",
        "edges": [("A", "B", 1.0), ("B", "C", -3.0), ("C", "A", 1.0)],
    })
    atom_checks["atom6_graph_ot_core"] = bool(a6["has_negative_cycle"])

    a7 = execute_atom("atom7_causal_bandit_core", {"op": "info"})
    atom_checks["atom7_causal_bandit_core"] = "aipw" in a7["ops"]

    a8 = execute_atom("atom8_streaming_spectral_core", {
        "op": "frequent_directions",
        "rows": [[3.0, 0.0, 0.0], [2.5, 0.2, 0.0], [0.0, 1.5, 0.1], [2.8, 0.1, 0.0]],
        "sketch_size": 2,
        "top_k": 2,
    })
    atom_checks["atom8_streaming_spectral_core"] = (
        len(a8["singular_values"]) == 2 and a8["singular_values"][0] > a8["singular_values"][1] > 0.0
    )

    router = IronRouterEngine(dry_run_route=True)
    decision = router.route({
        "model": "openai/gpt-4o",
        "messages": [{"role": "user", "content": "Summarize Pareto cost-cliff routing in 3 bullets."}],
    })
    router_ok = (
        router.catalog.model_count >= 400
        and router.catalog.gpu_offer_count >= 400
        and decision.saved_pct >= 60.0
        and decision.routed_usd < decision.baseline_usd
    )

    x402_ok = ("0x" + compute_eip712_domain_separator().hex()) == BASE_MAINNET_USDC_DOMAIN_SEPARATOR

    all_ok = (
        integrity["ok"]
        and all(atom_checks.values())
        and len(ATOM_REGISTRY) == 8
        and router_ok
        and x402_ok
    )
    return {
        "ok": all_ok,
        "version": __version__,
        "atoms_registered": len(ATOM_REGISTRY),
        "atom_smoke_checks": atom_checks,
        "iron_router": {
            "ok": router_ok,
            "catalog_models": router.catalog.model_count,
            "catalog_gpus": router.catalog.gpu_offer_count,
            "sample_route": {
                "requested_model": decision.requested_model,
                "selected_model": decision.selected_model,
                "saved_pct": round(decision.saved_pct, 2),
                "baseline_usd": round(decision.baseline_usd, 6),
                "routed_usd": round(decision.routed_usd, 6),
            },
        },
        "x402_eip712_ok": x402_ok,
        "integrity": integrity,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="iron-atoms-core",
        description="Zero-dependency CLI for Iron Atoms Core v2.0.0 (Iron-Router Proxy + 8/8 Atoms + <64KB WASM + x402)",
    )
    parser.add_argument("--version", action="version", version=f"iron-atoms-core {__version__}")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("doctor", help="Verify all 8 atoms, Iron-Router, x402 EIP-712, asset SHA-256s, and <64KB WASM")
    sub.add_parser("atoms", help="List all 8 registered mathematical micro-kernels")

    p_proxy = sub.add_parser(
        "proxy",
        help="Run Iron-Router OpenAI-compatible 1-line OPENAI_BASE_URL cost-saving proxy (60-90%% API savings)",
    )
    p_proxy.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    p_proxy.add_argument("--port", type=int, default=8787, help="Bind port (default: 8787)")
    p_proxy.add_argument(
        "--upstream",
        default=DEFAULT_UPSTREAM_BASE_URL,
        help=f"Upstream OpenAI-compatible base URL (default: {DEFAULT_UPSTREAM_BASE_URL})",
    )
    p_proxy.add_argument(
        "--upstream-api-key-env",
        default="",
        help="Optional env var name holding upstream bearer key if client omits Authorization header",
    )
    p_proxy.add_argument(
        "--policy",
        choices=["balanced", "economy", "coding", "reasoning", "frontier"],
        default="balanced",
        help="Default Pareto routing tier (default: balanced)",
    )
    p_proxy.add_argument("--refresh", action="store_true", help="Refresh live OpenRouter pricing catalog on startup")
    p_proxy.add_argument(
        "--dry-run-route",
        action="store_true",
        help="Compute Pareto cost-cliff route & savings headers without forwarding to upstream",
    )
    p_proxy.add_argument("--model", default="openai/gpt-4o", help="Model for one-shot --dry-run-route CLI evaluation")
    p_proxy.add_argument("--prompt", default="", help="Prompt for one-shot --dry-run-route CLI evaluation (exits immediately)")
    p_proxy.add_argument("--max-tokens", type=int, default=1024, help="Expected completion tokens for one-shot --dry-run-route")
    p_proxy.add_argument("--timeout", type=float, default=60.0, help="Upstream request timeout in seconds")

    p_ast = sub.add_parser("ast-scan", help="Run Atom-2 zero-regex Pure-AST security scan on a Python file or directory")
    p_ast.add_argument("target", help="Python file or directory to scan")

    p_sch = sub.add_parser("schema", help="Print bundled OpenAPI 3.1 or MCP tool schema JSON")
    p_sch.add_argument("kind", choices=["openapi", "mcp"])

    p_wv = sub.add_parser("wasm-verify", help="Verify bundled <64KB Rust/WASM binary & optional Node.js runtime")
    p_wv.add_argument("--binary-only", action="store_true", help="Pure-Python WASM binary verification without Node.js")
    p_wv.add_argument("--node-bin", default="node")

    p_exp = sub.add_parser("export-wasm", help="Export standalone <64KB WASM binary, ESM wrapper & CF Worker")
    p_exp.add_argument("--out", required=True, help="Output directory")

    p_cq = sub.add_parser(
        "clearing-quote",
        help="Compute exact-Fraction monthly/annual LLM routing savings quote & optional Ed25519 receipt",
    )
    p_cq.add_argument("--model", default="anthropic/claude-sonnet-4.6", help="Baseline LLM model ID or alias")
    p_cq.add_argument("--policy", choices=["auto", "balanced", "economy", "coding", "reasoning", "frontier"], default="coding")
    p_cq.add_argument("--monthly-requests", type=int, default=100_000)
    p_cq.add_argument("--avg-prompt-tokens", type=int, default=1800)
    p_cq.add_argument("--avg-completion-tokens", type=int, default=600)
    p_cq.add_argument("--clearing-fee-bps", type=int, default=500, help="Savings-split fee in bps (default: 500 = 5%%)")
    p_cq.add_argument("--max-usd-per-1m", type=float, default=None)
    p_cq.add_argument("--sign", action="store_true", help="Sign canonical savings receipt with Ed25519 via OpenSSL")
    p_cq.add_argument("--key-path", default="", help="Optional 0600 Ed25519 private key PEM path for --sign")

    sub.add_parser(
        "mcp-serve",
        help="Run standalone zero-dependency JSON-RPC 2.0 STDIO MCP server (4 Iron-Router & math kernel tools)",
    )

    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.cmd == "atoms":
        sys.stdout.write(json.dumps({"version": __version__, "atoms": list_atoms()}, indent=2) + "\n")
        return 0

    if args.cmd == "doctor":
        rep = run_doctor()
        sys.stdout.write(json.dumps(rep, ensure_ascii=False, indent=2) + "\n")
        return 0 if rep["ok"] else 1

    if args.cmd == "proxy":
        if args.dry_run_route and args.prompt:
            catalog = PricingCatalog()
            refresh_res = catalog.refresh_live_openrouter(timeout_sec=min(12.0, args.timeout)) if args.refresh else None
            engine = IronRouterEngine(catalog=catalog, default_policy=args.policy, dry_run_route=True)
            decision = engine.route({
                "model": args.model,
                "max_tokens": args.max_tokens,
                "messages": [{"role": "user", "content": args.prompt}],
            })
            out_doc: dict[str, Any] = {
                "ok": True,
                "mode": "dry_run_route",
                "decision": decision.to_dict(),
                "headers": decision.response_headers(),
                "gpu_build_vs_buy_hint": catalog.gpu_build_vs_buy_hint(),
            }
            if refresh_res is not None:
                out_doc["live_refresh"] = refresh_res
            sys.stdout.write(json.dumps(out_doc, ensure_ascii=False, indent=2) + "\n")
            return 0

        srv = start_proxy_server(
            host=args.host,
            port=args.port,
            upstream_base_url=args.upstream,
            upstream_api_key_env=args.upstream_api_key_env,
            default_policy=args.policy,
            dry_run_route=bool(args.dry_run_route),
            refresh_catalog=bool(args.refresh),
            timeout_sec=args.timeout,
        )
        host_bound, port_bound = srv.server_address[:2]
        banner = {
            "ok": True,
            "service": "iron-router",
            "version": __version__,
            "openai_base_url": f"http://{host_bound}:{port_bound}/v1",
            "upstream": srv.upstream_base_url,
            "policy": args.policy,
            "dry_run_route": bool(args.dry_run_route),
            "catalog": srv.engine.catalog.metadata,
        }
        sys.stdout.write(json.dumps(banner, ensure_ascii=False, indent=2) + "\n")
        sys.stdout.flush()
        try:
            srv.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            srv.server_close()
        return 0

    if args.cmd == "ast-scan":
        rep = atom2_active_interrogator.scan_python_tree(args.target)
        sys.stdout.write(json.dumps(rep, ensure_ascii=False, indent=2) + "\n")
        return 0 if rep["finding_count"] == 0 and not rep["parse_errors"] else 1

    if args.cmd == "schema":
        doc = load_openapi_schema() if args.kind == "openapi" else load_mcp_schema()
        sys.stdout.write(json.dumps(doc, ensure_ascii=False, indent=2) + "\n")
        return 0

    if args.cmd == "export-wasm":
        res = export_wasm_bundle(args.out)
        sys.stdout.write(json.dumps(res, ensure_ascii=False, indent=2) + "\n")
        return 0 if res["ok"] else 1

    if args.cmd == "wasm-verify":
        res = run_wasm_verification(binary_only=bool(args.binary_only), node_bin=args.node_bin)
        sys.stdout.write(json.dumps(res, ensure_ascii=False, indent=2) + "\n")
        return 0 if res["ok"] else 1

    if args.cmd == "clearing-quote":
        quote = compute_exact_clearing_quote(
            baseline_model=args.model,
            policy=args.policy,
            monthly_requests=args.monthly_requests,
            avg_prompt_tokens=args.avg_prompt_tokens,
            avg_completion_tokens=args.avg_completion_tokens,
            clearing_fee_bps=args.clearing_fee_bps,
            max_usd_per_1m=args.max_usd_per_1m,
        )
        if args.sign:
            quote["verifiable_savings_receipt"] = sign_clearing_receipt_ed25519(
                quote["financial_clearing"],
                key_path=(args.key_path.strip() or None),
            )
        sys.stdout.write(json.dumps(quote, ensure_ascii=False, indent=2) + "\n")
        return 0

    if args.cmd == "mcp-serve":
        return serve_stdio()

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
