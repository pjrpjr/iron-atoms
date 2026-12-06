"""Comprehensive unit & red-team test suite for `iron-atoms-core` (passes `-W error::ResourceWarning`)."""
from __future__ import annotations

from fractions import Fraction
import importlib.metadata
import io
import json
from pathlib import Path
import random
import tempfile
import unittest
from unittest.mock import patch

import iron_atoms_core as iac
from iron_atoms_core import (
    ATOM_REGISTRY,
    BazaarClientError,
    IronAtomsClient,
    KernelManifest,
    __version__,
    atom1_cliff_arb,
    atom2_active_interrogator,
    atom3_native_superopt,
    atom4_stochastic_regime_core,
    atom5_formal_symbolic_core,
    atom6_graph_ot_core,
    atom7_causal_bandit_core,
    evaluate_guillotine,
    execute_atom,
    export_wasm_bundle,
    inspect_wasm_binary,
    list_atoms,
    load_mcp_schema,
    load_openapi_schema,
    redact_secrets,
    resolve_atom_id,
    verify_bundle_integrity,
    verify_l3_ledger_chain,
)
from iron_atoms_core.cli import main as cli_main, run_doctor


class TestAllSevenAtoms(unittest.TestCase):
    def test_registry_and_aliases(self) -> None:
        self.assertEqual(len(ATOM_REGISTRY), 7)
        self.assertEqual(len(list_atoms()), 7)
        self.assertEqual(resolve_atom_id("atom1"), "atom1_cliff_arb")
        self.assertEqual(resolve_atom_id("atom7"), "atom7_causal_bandit_core")
        with self.assertRaises(KeyError):
            resolve_atom_id("nonexistent_atom")

    def test_atom1_bisect_and_dispatch(self) -> None:
        bis = execute_atom("atom1", {
            "op": "bisect_cliff",
            "fn_spec": {"kind": "tender_scoring", "p_bench": 100.0, "unit_cost": 72.0},
            "lo": 70.0,
            "hi": 130.0,
            "tol": 1e-6,
        })
        self.assertIsNotNone(bis["optimum"])
        self.assertGreater(bis["optimum"]["value"], 0.0)

        dp = execute_atom("atom1_cliff_arb", {
            "op": "dispatch_neg_price",
            "prices": [-120.0, -45.0, 25.0, 180.0, -90.0, -150.0, -30.0, 60.0, 240.0],
            "power_kw": 100.0,
            "battery_kwh": 25.0,
            "min_run_slots": 2,
            "fee_per_kwh": 0.01,
        })
        self.assertGreater(dp["optimal_profit"], 0.0)
        self.assertGreaterEqual(dp["optimal_profit"], dp["greedy_profit"] - 1e-9)

    def test_atom2_lstar_paradox_and_ast_zero_fp(self) -> None:
        fsm = {
            "initial": 0,
            "states": [0, 1],
            "alphabet": ["req", "human_approve", "admin_replenish"],
            "transitions": {
                0: {"req": (1, "EXEC_PRIVILEGED"), "human_approve": (0, "APPROVED"), "admin_replenish": (0, "OK")},
                1: {"req": (1, "AWAIT_SELF_APPROVAL"), "human_approve": (0, "APPROVED"), "admin_replenish": (0, "OK")},
            },
        }
        rep = execute_atom("atom2", {"op": "audit_policy_fsm", "mealy": fsm})
        self.assertFalse(rep["compliant"])
        self.assertGreaterEqual(rep["paradox_count"], 1)

        pkg_root = Path(iac.__file__).resolve().parent
        ast_rep = atom2_active_interrogator.scan_python_tree(pkg_root)
        self.assertEqual(ast_rep["finding_count"], 0, f"Unexpected AST findings: {ast_rep['findings']}")
        self.assertEqual(ast_rep["parse_errors"], [])

    def test_atom3_capabilities_and_sanitized_cloud_guard(self) -> None:
        caps = execute_atom("atom3", {"action": "capabilities"})
        self.assertTrue(caps["ok"])
        self.assertEqual(caps["atom_id"], "atom3_native_superopt")
        with self.assertRaises(ValueError):
            atom3_native_superopt.race_species_local_or_cloud({"wish_id": "test", "oracle_code": "", "species": []}, use_cloud=True)

    def test_atom4_eprocess_parrondo_evt(self) -> None:
        series = [1.0] * 35 + [8.5] * 35
        ep = execute_atom("atom4", {"op": "eprocess_regime_break", "series": series, "alpha": 0.01, "baseline_window": 24})
        self.assertTrue(ep["anytime_valid_rejected"])
        self.assertIsNotNone(ep["first_rejection_idx"])

        parr = execute_atom("atom4", {"op": "parrondo_exact_proof"})
        self.assertTrue(parr["paradox_proven"])

        evt = execute_atom("atom4", {
            "op": "evt_contagion_shield",
            "loss_series": {
                "A": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 25, 35],
                "B": [1, 2, 2, 3, 4, 5, 6, 7, 8, 9, 24, 33],
            },
        })
        self.assertEqual(evt["n_assets"], 2)
        self.assertGreaterEqual(evt["tail_risk_reduction_pct"], 0.0)

    def test_atom5_exact_lp_conservation_and_lean4(self) -> None:
        arb = execute_atom("atom5", {
            "op": "verify_polytope_arb",
            "legs": [
                {"name": "YES", "ask": "45/100", "bid": "44/100"},
                {"name": "NO", "ask": "50/100", "bid": "49/100"},
            ],
        })
        self.assertTrue(arb["has_positive_arb"])
        self.assertEqual(Fraction(arb["best_edge"]), Fraction(1, 20))

        spec = {
            "accounts": ["vault", "user"],
            "invariant_weights": [1, 1],
            "transitions": [{
                "name": "payout",
                "params": ["amt"],
                "deltas": {"vault": {"amt": -1}, "user": {"amt": 1}},
                "nonneg_guards": ["vault"],
            }],
        }
        cons = execute_atom("atom5", {"op": "audit_conservation", "spec": spec})
        self.assertTrue(cons["conserved"])
        lean = execute_atom("atom5", {"op": "emit_lean4", "spec": spec})
        self.assertIn("theorem", lean["valid_lean"])

    def test_atom6_spfa_maxflow_sinkhorn(self) -> None:
        spfa = execute_atom("atom6", {
            "op": "spfa_negative_cycle",
            "edges": [("USD", "EUR", 0.1), ("EUR", "GBP", 0.1), ("GBP", "USD", -0.3)],
        })
        self.assertTrue(spfa["has_negative_cycle"])
        self.assertLess(spfa["cycle_weight"], 0.0)

        mf = execute_atom("atom6", {
            "op": "max_flow_min_cut",
            "edges": [("S", "A", 10.0), ("A", "T", 7.0), ("S", "B", 5.0), ("B", "T", 5.0)],
            "source": "S",
            "sink": "T",
            "compute_sensitivity": True,
        })
        self.assertAlmostEqual(mf["max_flow"], 12.0, places=9)

        ot = execute_atom("atom6", {
            "op": "sinkhorn_ot",
            "supply": [0.5, 0.5],
            "demand": [0.5, 0.5],
            "cost_matrix": [[0.1, 0.9], [0.8, 0.2]],
        })
        self.assertLess(ot["marginal_error"], 1e-4)

    def test_atom7_aipw_synthetic_control_and_bandit(self) -> None:
        rng = random.Random(101)
        x = [[rng.gauss(0.0, 1.0), rng.gauss(0.0, 1.0)] for _ in range(120)]
        t = [1 if (0.5 * row[0] + rng.gauss(0.0, 0.7)) > 0 else 0 for row in x]
        y = [2.0 * ti + 0.8 * row[0] - 0.4 * row[1] + rng.gauss(0.0, 0.3) for ti, row in zip(t, x)]
        aipw = execute_atom("atom7", {"op": "aipw", "y": y, "t": t, "x": x, "n_folds": 4})
        self.assertAlmostEqual(aipw["estimate"], 2.0, delta=0.5)

        sc = execute_atom("atom7", {
            "op": "synthetic_control",
            "treated_series": [10.0, 11.0, 12.0, 13.0, 14.0, 20.0, 22.0],
            "donor_series": {
                "D1": [10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0],
                "D2": [5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0],
            },
            "pre_periods": 5,
            "placebo": False,
        })
        self.assertGreater(sc["att_post"], 4.0)

        bandit = execute_atom("atom7", {
            "op": "pricing_bandit",
            "contexts": [[1.0, 0.2] for _ in range(80)],
            "prices": [10.0, 15.0, 20.0],
            "rewards_or_oracle": [[0.9, 0.7, 0.3] for _ in range(80)],
            "cost_floors": [5.0] * 80,
            "mode": "linucb",
        })
        self.assertTrue(bandit["regret_within_bound"])


class TestBundleAbiSdkAndCli(unittest.TestCase):
    def test_bundle_integrity_and_wasm_invariants(self) -> None:
        info = inspect_wasm_binary()
        self.assertTrue(info["ok"])
        self.assertTrue(info["under_64kb"])
        self.assertEqual(info["imports_count"], 0)
        self.assertEqual(info["missing_exports"], [])

        integ = verify_bundle_integrity()
        self.assertTrue(integ["ok"], f"Bundle integrity mismatch: {integ}")
        self.assertEqual(integ["mismatches"], [])

        oa = load_openapi_schema()
        mcp = load_mcp_schema()
        self.assertEqual(oa["openapi"], "3.1.0")
        use_paths = [p for p in oa.get("paths", {}) if p.startswith("/use/")]
        self.assertEqual(len(use_paths), 7, f"Expected all 7 public card paths in OpenAPI, got {use_paths}")
        self.assertEqual(len(mcp["card_tool_presets"]), 7)

    def test_wasm_export_and_path_traversal_guard(self) -> None:
        with tempfile.TemporaryDirectory(prefix="iac_export_") as td:
            res = export_wasm_bundle(td)
            self.assertTrue(res["ok"])
            self.assertTrue((Path(td) / "iron_atoms_core.wasm").is_file())
            self.assertTrue((Path(td) / "iron_atoms_wasm.mjs").is_file())
        with self.assertRaises(ValueError):
            iac.get_asset_bytes("../__init__.py")

    def test_abi_guillotine_rejects_strawman_and_cheat(self) -> None:
        killed_straw = evaluate_guillotine({
            "baseline_class": "global_sota",
            "global_sota_baseline": "naive python nested loop",
            "measured_ratio_vs_sota": 500.0,
            "equivalence_passed": True,
        })
        self.assertEqual(killed_straw["verdict"], "KILLED_STRAWMAN_BASELINE")

        killed_err = evaluate_guillotine({
            "baseline_class": "global_sota",
            "global_sota_baseline": "Live Z3 Optimize QF_LRA",
            "measured_ratio_vs_sota": 200.0,
            "equivalence_passed": True,
            "measured_error": 0.5,
            "max_allowed_error": 1e-4,
        })
        self.assertEqual(killed_err["verdict"], "KILLED_EQUIVALENCE_VIOLATION")

        km = KernelManifest(wish_id="TEST-1", mold_id="mold_a_compile_out", track="open_source_core")
        self.assertEqual(km.privacy_class, "PUBLIC_OPEN_SOURCE")

    def test_sdk_security_redaction_and_scheme_guard(self) -> None:
        fake_tok = "sk2_" + "A1b2C3d4E5f6G7h8"
        redacted = redact_secrets(f"Authorization: Bearer {fake_tok} failed")
        self.assertNotIn(fake_tok, redacted)
        self.assertIn("[REDACTED", redacted)

        with self.assertRaises(ValueError):
            IronAtomsClient(store_url="file:///etc/passwd")

        with IronAtomsClient(store_url="https://example.invalid", api_key="") as client:
            self.assertIn("authenticated=False", repr(client))
            with self.assertRaises(BazaarClientError):
                client._http_json_raw("POST", "/use/test", require_auth=True)

        chain = verify_l3_ledger_chain([])
        self.assertTrue(chain["ok"])

    def test_cli_doctor_and_atoms(self) -> None:
        rep = run_doctor()
        self.assertTrue(rep["ok"], f"Doctor failed: {rep}")
        self.assertEqual(rep["atoms_registered"], 7)

        buf = io.StringIO()
        with patch("sys.stdout", buf):
            rc = cli_main(["atoms"])
        self.assertEqual(rc, 0)
        parsed = json.loads(buf.getvalue())
        self.assertEqual(parsed["version"], __version__)
        self.assertEqual(len(parsed["atoms"]), 7)

    def test_zero_runtime_dependencies_when_installed(self) -> None:
        try:
            reqs = importlib.metadata.requires("iron-atoms-core") or []
        except importlib.metadata.PackageNotFoundError:
            reqs = []
        self.assertEqual(reqs, [], f"Expected zero runtime dependencies, got {reqs}")


if __name__ == "__main__":
    unittest.main()
