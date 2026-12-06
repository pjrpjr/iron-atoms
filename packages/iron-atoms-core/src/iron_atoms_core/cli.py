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
    """Self-diagnose all 7 mathematical atoms, packaged asset SHA-256s, and `<64KB` WASM binary."""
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

    all_ok = integrity["ok"] and all(atom_checks.values()) and len(ATOM_REGISTRY) == 7
    return {
        "ok": all_ok,
        "version": __version__,
        "atoms_registered": len(ATOM_REGISTRY),
        "atom_smoke_checks": atom_checks,
        "integrity": integrity,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="iron-atoms-core",
        description="Zero-dependency CLI for Iron Atoms Core (Atoms 1-7 + <64KB WASM + AST Security Scanner)",
    )
    parser.add_argument("--version", action="version", version=f"iron-atoms-core {__version__}")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("doctor", help="Verify all 7 atoms, packaged SHA-256 integrity, and <64KB WASM binary")
    sub.add_parser("atoms", help="List all 7 registered mathematical micro-kernels")

    p_ast = sub.add_parser("ast-scan", help="Run Atom-2 zero-regex Pure-AST security scan on a Python file or directory")
    p_ast.add_argument("target", help="Python file or directory to scan")

    p_sch = sub.add_parser("schema", help="Print bundled OpenAPI 3.1 or MCP tool schema JSON")
    p_sch.add_argument("kind", choices=["openapi", "mcp"])

    p_wv = sub.add_parser("wasm-verify", help="Verify bundled <64KB Rust/WASM binary & optional Node.js runtime")
    p_wv.add_argument("--binary-only", action="store_true", help="Pure-Python WASM binary verification without Node.js")
    p_wv.add_argument("--node-bin", default="node")

    p_exp = sub.add_parser("export-wasm", help="Export standalone <64KB WASM binary, ESM wrapper & CF Worker")
    p_exp.add_argument("--out", required=True, help="Output directory")

    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.cmd == "atoms":
        sys.stdout.write(json.dumps({"version": __version__, "atoms": list_atoms()}, indent=2) + "\n")
        return 0

    if args.cmd == "doctor":
        rep = run_doctor()
        sys.stdout.write(json.dumps(rep, ensure_ascii=False, indent=2) + "\n")
        return 0 if rep["ok"] else 1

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

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
