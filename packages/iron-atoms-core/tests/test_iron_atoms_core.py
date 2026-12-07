"""Comprehensive unit & red-team test suite for `iron-atoms-core` (passes `-W error::ResourceWarning`)."""
from __future__ import annotations

from fractions import Fraction
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import importlib.metadata
import io
import json
from pathlib import Path
import random
import tempfile
import threading
import unittest
from unittest.mock import patch
import urllib.error
import urllib.request

import iron_atoms_core as iac
from iron_atoms_core import (
    ATOM_REGISTRY,
    BASE_MAINNET_USDC_CONTRACT,
    BASE_MAINNET_USDC_DOMAIN_SEPARATOR,
    BazaarClientError,
    BudgetCapExceededError,
    EProcessCircuitBreaker,
    IronAtomsClient,
    IronRouterEngine,
    KernelManifest,
    OfflineTestSecp256k1Signer,
    PricingCatalog,
    X402BazaarClient,
    X402PinPolicy,
    X402SecurityError,
    __version__,
    atom1_cliff_arb,
    atom2_active_interrogator,
    atom3_native_superopt,
    atom4_stochastic_regime_core,
    atom5_formal_symbolic_core,
    atom6_graph_ot_core,
    atom7_causal_bandit_core,
    atom8_streaming_spectral_core,
    build_usdc_transfer_authorization,
    build_x402_payment_header,
    compute_eip712_domain_separator,
    ecrecover_address,
    evaluate_guillotine,
    execute_atom,
    export_wasm_bundle,
    inspect_wasm_binary,
    keccak256_hex,
    list_atoms,
    load_mcp_schema,
    load_openapi_schema,
    parse_http_402_challenge,
    redact_secrets,
    resolve_atom_id,
    select_verified_requirement,
    start_proxy_server,
    validate_upstream_base_url,
    verify_bundle_integrity,
    verify_l3_ledger_chain,
)
from iron_atoms_core.cli import main as cli_main, run_doctor


class TestAllEightAtoms(unittest.TestCase):
    def test_registry_and_aliases(self) -> None:
        self.assertEqual(len(ATOM_REGISTRY), 8)
        self.assertEqual(len(list_atoms()), 8)
        self.assertEqual(resolve_atom_id("atom1"), "atom1_cliff_arb")
        self.assertEqual(resolve_atom_id("atom7"), "atom7_causal_bandit_core")
        self.assertEqual(resolve_atom_id("atom8"), "atom8_streaming_spectral_core")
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

    def test_atom8_frequent_directions_nystrom_and_lanczos(self) -> None:
        rng = random.Random(808)
        rows = [[3.0 * rng.gauss(0.0, 1.0), 1.2 * rng.gauss(0.0, 1.0), 0.1 * rng.gauss(0.0, 1.0), 0.05 * rng.gauss(0.0, 1.0)] for _ in range(60)]
        fd = execute_atom("atom8", {"op": "frequent_directions", "rows": rows, "sketch_size": 3, "top_k": 2})
        self.assertEqual(len(fd["singular_values"]), 2)
        self.assertGreater(fd["singular_values"][0], fd["singular_values"][1])
        self.assertGreater(fd["energy_retained_ratio"], 0.90)

        x_rows = [[rng.uniform(-1.0, 1.0), rng.uniform(-1.0, 1.0)] for _ in range(48)]
        y_vals = [1.5 * r[0] * r[0] - 0.8 * r[1] for r in x_rows]
        nys = execute_atom("atom8", {"op": "randomized_nystrom", "x_rows": x_rows, "y": y_vals, "n_landmarks": 16, "lam": 1e-2})
        self.assertLess(nys["train_rmse"], 0.25)

        w0 = [[4.0, 0.2, 0.0, 0.0], [0.2, 2.0, 0.1, 0.0], [0.0, 0.1, 1.0, 0.0], [0.0, 0.0, 0.0, 0.5]]
        w1 = [[4.05, 0.2, 0.0, 0.0], [0.2, 2.0, 0.1, 0.0], [0.0, 0.1, 1.0, 0.0], [0.0, 0.0, 0.0, 0.5]]
        w2 = [[0.5, 0.0, 0.0, 0.0], [0.0, 1.0, 0.1, 0.0], [0.0, 0.1, 2.0, 0.2], [0.0, 0.0, 0.2, 4.0]]
        drift = execute_atom("atom8", {"op": "lanczos_spectral_drift", "windows": [w0, w1, w2], "k": 2, "drift_threshold": 0.2})
        self.assertIn(2, drift["drift_windows"])
        self.assertLess(drift["max_orthogonality_error"], 1e-10)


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
        self.assertEqual(rep["atoms_registered"], 8)
        self.assertTrue(rep["iron_router"]["ok"])
        self.assertTrue(rep["x402_eip712_ok"])

        buf = io.StringIO()
        with patch("sys.stdout", buf):
            rc = cli_main(["atoms"])
        self.assertEqual(rc, 0)
        parsed = json.loads(buf.getvalue())
        self.assertEqual(parsed["version"], __version__)
        self.assertEqual(len(parsed["atoms"]), 8)

        buf2 = io.StringIO()
        with patch("sys.stdout", buf2):
            rc2 = cli_main(["proxy", "--dry-run-route", "--model", "openai/gpt-4o", "--prompt", "Explain merge sort."])
        self.assertEqual(rc2, 0)
        dry_doc = json.loads(buf2.getvalue())
        self.assertTrue(dry_doc["ok"])
        self.assertGreaterEqual(dry_doc["decision"]["saved_pct"], 60.0)
        self.assertIn("X-Iron-Router-Selected-Model", dry_doc["headers"])
        self.assertIn("X-Iron-Router-Saved-Pct", dry_doc["headers"])
        self.assertIn("X-Iron-Router-Baseline-USD", dry_doc["headers"])
        self.assertIn("X-Iron-Router-Routed-USD", dry_doc["headers"])

    def test_zero_runtime_dependencies_when_installed(self) -> None:
        try:
            reqs = importlib.metadata.requires("iron-atoms-core") or []
        except importlib.metadata.PackageNotFoundError:
            reqs = []
        self.assertEqual(reqs, [], f"Expected zero runtime dependencies, got {reqs}")


class TestX402SanitizedSdk(unittest.TestCase):
    def test_keccak256_and_base_usdc_domain_separator_parity(self) -> None:
        expected_empty = "0x" + "".join(("c5d24601", "86f7233c", "927e7db2", "dcc703c0", "e500b653", "ca82273b", "7bfad804", "5d85a470"))
        self.assertEqual(keccak256_hex(b""), expected_empty)
        expected_dom = "0x" + "".join(("02fa7265", "e7c5d811", "18673727", "957699e4", "d68f74cd", "74b7db77", "da710fe8", "a2c7834f"))
        self.assertEqual("0x" + compute_eip712_domain_separator().hex(), expected_dom)
        self.assertEqual(BASE_MAINNET_USDC_DOMAIN_SEPARATOR, expected_dom)

    def test_eip712_sign_ecrecover_and_fail_closed_pin_policy(self) -> None:
        signer = OfflineTestSecp256k1Signer(b"iron-atoms-v2-unit-seed-001", acknowledge_test_only=True)
        pay_to = OfflineTestSecp256k1Signer(b"iron-atoms-v2-merchant-seed-002", acknowledge_test_only=True).address
        nonce = "0x" + ("ab" * 32)
        auth = build_usdc_transfer_authorization(
            from_address=signer.address,
            to_address=pay_to,
            value_micros=5000,
            max_price_micros=10000,
            now_ts=1_800_000_000,
            nonce=nonce,
        )
        sig = signer(auth.typed_data, auth.digest)
        self.assertEqual(ecrecover_address(auth.digest, sig), signer.address)

        # Unpinned default policy MUST fail-closed before accepting any 402 payment challenge
        ch_body = json.dumps({
            "x402Version": 2,
            "accepts": [{
                "scheme": "exact",
                "network": "eip155:8453",
                "amount": "5000",
                "payTo": pay_to,
                "asset": BASE_MAINNET_USDC_CONTRACT,
                "resource": "https://example.invalid/use/demo",
                "maxTimeoutSeconds": 60,
                "extra": {"name": "USD Coin", "version": "2"},
            }],
        }).encode("utf-8")
        challenge = parse_http_402_challenge({}, ch_body)
        with self.assertRaises(X402SecurityError):
            select_verified_requirement(challenge, max_price_micros=10000, pin_policy=X402PinPolicy())

        pinned = X402PinPolicy(expected_pay_to=pay_to)
        with self.assertRaises(BudgetCapExceededError):
            select_verified_requirement(challenge, max_price_micros=4000, pin_policy=pinned)
        req = select_verified_requirement(
            challenge,
            max_price_micros=10000,
            pin_policy=pinned,
            expected_resource="https://example.invalid/use/demo",
        )
        hdr_name, hdr_val, _ = build_x402_payment_header(
            req,
            x402_version=2,
            payer_address=signer.address,
            max_price_micros=10000,
            signer=signer,
            pin_policy=pinned,
            now_ts=1_800_000_000,
            nonce=nonce,
        )
        self.assertEqual(hdr_name, "PAYMENT-SIGNATURE")
        self.assertTrue(len(hdr_val) > 40)

        with X402BazaarClient(base_url="https://example.invalid") as xclient:
            self.assertIn("auth=none", repr(xclient))


class TestIronRouterProxy(unittest.TestCase):
    def test_pareto_cliff_routing_and_eprocess_circuit_breaker(self) -> None:
        cat = PricingCatalog()
        self.assertGreaterEqual(cat.model_count, 400)
        self.assertGreaterEqual(cat.gpu_offer_count, 400)

        cb = EProcessCircuitBreaker(alpha=0.01, baseline_window=6, cooldown_sec=60.0)
        engine = IronRouterEngine(catalog=cat, circuit_breaker=cb, dry_run_route=True)

        d1 = engine.route({
            "model": "anthropic/claude-sonnet-4.6",
            "messages": [{"role": "user", "content": "Write a Python function def solve(xs): with pytest tests."}],
        })
        self.assertGreaterEqual(d1.saved_pct, 60.0)
        self.assertLess(d1.routed_usd, d1.baseline_usd)
        self.assertGreaterEqual(d1.cliff_analysis["frontier_size"], 3)

        # Feed baseline latencies then an extreme latency spike -> Atom 4 Ville E-Process must trip circuit!
        first_model = d1.selected_model
        for _ in range(8):
            cb.record_observation(first_model, latency_ms=120.0, http_status=200)
        tripped = False
        for _ in range(8):
            res = cb.record_observation(first_model, latency_ms=2800.0, http_status=200)
            if res.get("tripped"):
                tripped = True
                break
        self.assertTrue(tripped, "Atom 4 E-Process failed to trip circuit breaker on latency spike")
        self.assertTrue(cb.is_open(first_model))

        # Next route MUST skip tripped model and fail over cleanly
        d2 = engine.route({
            "model": "anthropic/claude-sonnet-4.6",
            "messages": [{"role": "user", "content": "Write a Python function def solve(xs): with pytest tests."}],
        })
        self.assertNotEqual(d2.selected_model, first_model)
        self.assertIn(first_model, d2.skipped_open_circuits)
        self.assertIn("FAILOVER", d2.circuit_state)

    def test_upstream_url_guard(self) -> None:
        self.assertEqual(validate_upstream_base_url("https://openrouter.ai/api/v1/"), "https://openrouter.ai/api/v1")
        self.assertEqual(validate_upstream_base_url("http://127.0.0.1:9000/v1"), "http://127.0.0.1:9000/v1")
        with self.assertRaises(ValueError):
            validate_upstream_base_url("http://remote.example.com/v1")
        with self.assertRaises(ValueError):
            validate_upstream_base_url("https://" + "usr" + ":" + "pwd" + "@openrouter.ai/api/v1")

    def test_live_http_proxy_dry_run_and_upstream_forward_with_failover(self) -> None:
        # 1. Start local mock upstream that fails first call with 429 and succeeds on failover model
        seen_models: list[str] = []
        seen_auths: list[str] = []

        class _MockUpstream(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: object) -> None:  # noqa: A002
                return

            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                seen_models.append(str(body.get("model", "")))
                seen_auths.append(str(self.headers.get("Authorization", "")))
                if len(seen_models) == 1:
                    raw = json.dumps({"error": "rate_limited"}).encode("utf-8")
                    self.send_response(429)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(raw)))
                    self.send_header("Connection", "close")
                    self.end_headers()
                    self.wfile.write(raw)
                    return
                resp = {
                    "id": "chatcmpl-mock-ok",
                    "object": "chat.completion",
                    "model": body["model"],
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
                }
                raw = json.dumps(resp).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(raw)

        up_srv = ThreadingHTTPServer(("127.0.0.1", 0), _MockUpstream)
        up_port = up_srv.server_address[1]
        up_thread = threading.Thread(target=up_srv.serve_forever, daemon=True)
        up_thread.start()

        proxy_srv = start_proxy_server(
            host="127.0.0.1",
            port=0,
            upstream_base_url=f"http://127.0.0.1:{up_port}/v1",
            dry_run_route=False,
        )
        p_port = proxy_srv.server_address[1]
        p_thread = threading.Thread(target=proxy_srv.serve_forever, daemon=True)
        p_thread.start()
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{p_port}/health", timeout=5) as r:
                health = json.loads(r.read().decode("utf-8"))
                self.assertTrue(health["ok"])
                self.assertGreaterEqual(health["catalog_models"], 400)

            with urllib.request.urlopen(f"http://127.0.0.1:{p_port}/v1/models", timeout=5) as r:
                models = json.loads(r.read().decode("utf-8"))
                self.assertEqual(models["object"], "list")
                self.assertGreater(len(models["data"]), 50)

            # Dry-run header mode (no upstream call)
            req_dry = urllib.request.Request(
                f"http://127.0.0.1:{p_port}/v1/chat/completions",
                data=json.dumps({
                    "model": "openai/gpt-4o",
                    "messages": [{"role": "user", "content": "Summarize Pareto optimality."}],
                }).encode("utf-8"),
                headers={"Content-Type": "application/json", "X-Iron-Router-Dry-Run": "1"},
                method="POST",
            )
            with urllib.request.urlopen(req_dry, timeout=5) as r:
                hdrs = {k.lower(): v for k, v in r.headers.items()}
                body = json.loads(r.read().decode("utf-8"))
                self.assertEqual(r.status, 200)
                self.assertGreaterEqual(float(hdrs["x-iron-router-saved-pct"]), 60.0)
                self.assertIn("x-iron-router-selected-model", hdrs)
                self.assertIn("x-iron-router-baseline-usd", hdrs)
                self.assertIn("x-iron-router-routed-usd", hdrs)
                self.assertEqual(body["object"], "chat.completion")

            # Live forward + automatic 429 retry failover + strict zero-secret stats isolation
            ephemeral_hdr = "Bearer " + "ephem-test-" + "9988776655"
            req_live = urllib.request.Request(
                f"http://127.0.0.1:{p_port}/v1/chat/completions",
                data=json.dumps({
                    "model": "anthropic/claude-opus-4.8",
                    "messages": [{"role": "user", "content": "Prove step by step the Ville martingale bound."}],
                }).encode("utf-8"),
                headers={"Content-Type": "application/json", "Authorization": ephemeral_hdr},
                method="POST",
            )
            with urllib.request.urlopen(req_live, timeout=5) as r:
                hdrs = {k.lower(): v for k, v in r.headers.items()}
                body = json.loads(r.read().decode("utf-8"))
                self.assertEqual(r.status, 200)
                self.assertEqual(len(seen_models), 2)
                self.assertNotEqual(seen_models[0], seen_models[1])
                self.assertEqual(hdrs["x-iron-router-circuit-state"], "LIVE_RETRY_FAILOVER")
                self.assertEqual(body["model"], seen_models[1])
                self.assertEqual(seen_auths[-1], ephemeral_hdr)

            # Verify stats NEVER leak auth headers
            with urllib.request.urlopen(f"http://127.0.0.1:{p_port}/v1/iron/stats", timeout=5) as r:
                stats_raw = r.read().decode("utf-8")
                self.assertNotIn("9988776655", stats_raw)
                stats_obj = json.loads(stats_raw)
                self.assertGreaterEqual(stats_obj["requests_routed"], 2)
                self.assertGreater(stats_obj["total_saved_usd"], 0.0)

            # Coroner regression 1: CRLF injection in payload['model'] must NEVER inject response headers
            req_crlf = urllib.request.Request(
                f"http://127.0.0.1:{p_port}/v1/chat/completions",
                data=json.dumps({
                    "model": "gpt-4o\r\nX-Injected-Header: pwned",
                    "messages": [{"role": "user", "content": "hi"}],
                }).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req_crlf, timeout=5) as r:
                hdrs = {k.lower(): v for k, v in r.headers.items()}
                self.assertNotIn("x-injected-header", hdrs)
                self.assertNotIn("\r", hdrs["x-iron-router-requested-model"])
                self.assertNotIn("\n", hdrs["x-iron-router-requested-model"])
        finally:
            proxy_srv.shutdown()
            proxy_srv.server_close()
            up_srv.shutdown()
            up_srv.server_close()
            p_thread.join(timeout=3)
            up_thread.join(timeout=3)

    def test_coroner_regressions_alias_exact_match_and_allow_models_strict(self) -> None:
        cat = PricingCatalog()
        # Exact alias must resolve gpt-4o-mini -> openai/gpt-4o-mini (NOT shadowed by gpt-4o)
        mini = cat.resolve_baseline("gpt-4o-mini")
        self.assertIsNotNone(mini)
        assert mini is not None
        self.assertEqual(mini.model_id, "openai/gpt-4o-mini")

        # allow_models MUST NEVER be bypassed even when vision/context filter yields empty eligible
        restricted = IronRouterEngine(catalog=cat, allow_models=["openai/gpt-4o-mini"], dry_run_route=True)
        d = restricted.route({
            "model": "openai/gpt-4o",
            "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "https://example.invalid/a.png"}}]}],
        })
        self.assertEqual(d.selected_model, "openai/gpt-4o-mini")

    def test_exact_fraction_clearing_quote_and_ed25519_receipt(self) -> None:
        from iron_atoms_core import (
            compute_exact_clearing_quote,
            sign_clearing_receipt_ed25519,
            verify_clearing_receipt_ed25519,
        )
        q = compute_exact_clearing_quote(
            baseline_model="anthropic/claude-sonnet-4.6",
            policy="coding",
            monthly_requests=200_000,
            avg_prompt_tokens=2000,
            avg_completion_tokens=600,
            clearing_fee_bps=500,
        )
        self.assertTrue(q["ok"])
        fc = q["financial_clearing"]
        self.assertGreater(fc["saved_pct"], 50.0)
        self.assertGreater(fc["verified_monthly_savings_usd"], 100.0)
        self.assertGreater(fc["managed_monthly_clearing_fee_usd"], 0.0)
        self.assertAlmostEqual(
            fc["verified_monthly_savings_usd"],
            fc["managed_monthly_clearing_fee_usd"] + fc["net_customer_monthly_savings_usd"],
            places=2,
        )

        cert = sign_clearing_receipt_ed25519(fc)
        ok_v, reason_v = verify_clearing_receipt_ed25519(cert, fc)
        self.assertTrue(ok_v, reason_v)

        tampered = dict(fc)
        tampered["verified_monthly_savings_usd"] = 999_999.0
        ok_t, reason_t = verify_clearing_receipt_ed25519(cert, tampered)
        self.assertFalse(ok_t)
        self.assertEqual(reason_t, "PAYLOAD_SHA256_MISMATCH")

    def test_stdio_mcp_server_initialize_list_and_call(self) -> None:
        import io
        from iron_atoms_core import serve_stdio

        reqs = [
            {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-06-18"}},
            {"jsonrpc": "2.0", "method": "notifications/initialized"},
            {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {
                    "name": "iron_router_route",
                    "arguments": {"model": "anthropic/claude-sonnet-4.6", "policy": "coding"},
                },
            },
            {
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {
                    "name": "iron_router_clearing_quote",
                    "arguments": {"baseline_model": "anthropic/claude-sonnet-4.6", "monthly_requests": 100000, "sign": True},
                },
            },
        ]
        raw_in = ("\n".join(json.dumps(r) for r in reqs) + "\n").encode("utf-8")
        out_buf = io.BytesIO()
        rc = serve_stdio(io.BytesIO(raw_in), out_buf)
        self.assertEqual(rc, 0)
        lines = [json.loads(l) for l in out_buf.getvalue().decode("utf-8").splitlines() if l.strip()]
        self.assertEqual(len(lines), 4)
        self.assertEqual(lines[0]["result"]["serverInfo"]["name"], "io.github.pjrpjr/iron-atoms")
        self.assertEqual(len(lines[1]["result"]["tools"]), 4)
        self.assertFalse(lines[2]["result"]["isError"])
        self.assertGreater(lines[2]["result"]["structuredContent"]["decision"]["saved_pct"], 50.0)
        self.assertFalse(lines[3]["result"]["isError"])
        self.assertIn("verifiable_savings_receipt", lines[3]["result"]["structuredContent"])


if __name__ == "__main__":
    unittest.main()
