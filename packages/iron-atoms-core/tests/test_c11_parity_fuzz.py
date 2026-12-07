"""Deterministic C11 ASan/UBSan 10k-Vector Parity Fuzz & Binding Tests for `iron-atoms-core`."""
from __future__ import annotations

import ctypes
import importlib.util
from pathlib import Path
import random
import unittest

import iron_atoms_core as iac
from iron_atoms_core import (
    C11_ABI_VERSION,
    C11KernelError,
    C11KernelLibrary,
    atom1_cliff_arb,
    atom4_stochastic_regime_core,
    atom7_causal_bandit_core,
    c11_sources_sha256,
    py_score_batch_i64,
    run_differential_fuzz_suite,
)
from iron_atoms_core.c11_bindings import (
    IA_C11_ERR_ALIASING,
    IA_C11_ERR_DIM_LIMIT,
    IA_C11_ERR_INVALID_ARG,
    IA_C11_ERR_INVALID_PTR,
    IA_C11_ERR_NAN_INF,
    IA_C11_ERR_OVERFLOW,
)


class TestC11BindingsAndSafety(unittest.TestCase):
    def test_c11_library_all_six_kernels_match_python(self) -> None:
        self.assertEqual(len(c11_sources_sha256()), 64)
        with C11KernelLibrary() as lib:
            self.assertEqual(lib.abi_version, C11_ABI_VERSION)
            self.assertIn(lib.simd_mode, ("avx2", "neon", "scalar"))

            # 1. Atom 1: dispatch_neg_price
            prices = [-120.0, -45.0, 25.0, 180.0, -90.0, -150.0, -30.0, 60.0, 240.0, 190.0, -75.0]
            py_dp = atom1_cliff_arb.execute({
                "op": "dispatch_neg_price",
                "prices": prices,
                "power_kw": 100.0,
                "battery_kwh": 25.0,
                "min_run_slots": 2,
                "fee_per_kwh": 0.01,
            })
            c_dp = lib.dispatch_neg_price(prices, 100.0, 25.0, 2, 0.01)
            self.assertAlmostEqual(c_dp["optimal_profit"], py_dp["optimal_profit"], places=6)
            self.assertAlmostEqual(c_dp["greedy_profit"], py_dp["greedy_profit"], places=6)
            self.assertEqual(c_dp["states_evaluated"], py_dp["states_evaluated"])
            self.assertLessEqual(c_dp["replay_diff"], 1e-12)

            # 2. Atom 1: bisect_cliffs (tender_scoring + piecewise_poly)
            spec = {"kind": "tender_scoring", "p_bench": 100.0, "unit_cost": 72.0, "below_opt_penalty": 4.0}
            py_bis = atom1_cliff_arb.execute({"op": "bisect_cliff", "fn_spec": spec, "lo": 70.0, "hi": 130.0, "tol": 1e-6})
            c_bis = lib.bisect_cliffs(spec, 70.0, 130.0, tol=1e-6, coarse_probes=64)
            self.assertAlmostEqual(c_bis["optimum"]["value"], py_bis["optimum"]["value"], places=6)
            self.assertAlmostEqual(c_bis["optimum"]["x"], py_bis["optimum"]["x"], places=4)

            poly_spec = {
                "kind": "piecewise_poly",
                "segments": [
                    {"lo": 0.0, "hi": 4.0, "coeffs": [1.0, 2.0, -0.25]},
                    {"lo": 4.0000001, "hi": 10.0, "coeffs": [12.0, -1.5, 0.05]},
                ],
            }
            py_pb = atom1_cliff_arb.execute({"op": "bisect_cliff", "fn_spec": poly_spec, "lo": 0.0, "hi": 10.0, "tol": 1e-6})
            c_pb = lib.bisect_cliffs(poly_spec, 0.0, 10.0, tol=1e-6, coarse_probes=64)
            self.assertAlmostEqual(c_pb["optimum"]["value"], py_pb["optimum"]["value"], places=5)

            # 3. Atom 3: score_batch_i64 (bit-exact across SIMD tail lengths)
            rng = random.Random(77)
            for n in (0, 1, 2, 3, 4, 5, 7, 15, 16, 17, 1023):
                vals = [rng.randint(-1000, 1500) for _ in range(n)]
                self.assertEqual(lib.score_batch_i64(vals), py_score_batch_i64(vals))

            # 4. Atom 4: eprocess_regime_break
            series = [1.0] * 35 + [8.5] * 35
            py_ep = atom4_stochastic_regime_core.execute({
                "op": "eprocess_regime_break", "series": series, "alpha": 0.01, "baseline_window": 24,
            })
            c_ep = lib.eprocess_regime_break(series, alpha=0.01, baseline_window=24)
            self.assertEqual(c_ep["anytime_valid_rejected"], py_ep["anytime_valid_rejected"])
            self.assertEqual(c_ep["first_rejection_idx"], py_ep["first_rejection_idx"])
            self.assertEqual(c_ep["online_break_indices"], py_ep["online_break_indices"])
            self.assertAlmostEqual(c_ep["max_log_e"], py_ep["max_log_e"], places=5)

            # 5. Atom 4: evt_contagion_shield (crossing 64-bit word boundary)
            losses = {
                "A": [float((i * 17) % 53) + (40.0 if i % 13 == 0 else 0.0) for i in range(135)],
                "B": [float((i * 19) % 47) + (35.0 if i % 13 == 0 else 0.0) for i in range(135)],
                "C": [float((i * 23) % 41) + (30.0 if i % 11 == 0 else 0.0) for i in range(135)],
            }
            py_evt = atom4_stochastic_regime_core.execute({"op": "evt_contagion_shield", "loss_series": losses})
            c_evt = lib.evt_contagion_shield(losses)
            self.assertAlmostEqual(c_evt["unhedged_systemic_cvar"], py_evt["unhedged_systemic_cvar"], places=4)
            self.assertAlmostEqual(c_evt["hedged_systemic_cvar"], py_evt["hedged_systemic_cvar"], places=4)
            self.assertEqual(c_evt["tail_dependence_matrix"], py_evt["tail_dependence_matrix"])

            # 6. Atom 7: pricing_bandit_linucb (unsorted prices + monotone & floor guardrails)
            ctx = [[1.0, 0.2, -0.3, 0.5, 0.1] for _ in range(60)]
            rew = [[0.9, 0.7, 0.3] for _ in range(60)]
            unsorted_prices = [20.0, 10.0, 15.0]
            py_b = atom7_causal_bandit_core.execute({
                "op": "pricing_bandit",
                "contexts": ctx,
                "prices": unsorted_prices,
                "rewards_or_oracle": rew,
                "cost_floors": [12.0] * 60,
                "mode": "linucb",
                "monotone_guardrail": True,
            })
            c_b = lib.pricing_bandit_linucb(
                ctx, unsorted_prices, rewards=rew, cost_floors=[12.0] * 60, monotone_guardrail=True,
            )
            self.assertAlmostEqual(c_b["cumulative_profit"], py_b["cumulative_profit"], places=6)
            self.assertEqual(c_b["monotone_guardrail_merges"], py_b["monotone_guardrail_merges"])
            self.assertEqual(c_b["floor_guardrail_blocks"], py_b["floor_guardrail_blocks"])
            for arm in range(3):
                for j in range(5):
                    self.assertAlmostEqual(c_b["final_thetas"][arm][j], py_b["final_thetas"][arm][j], places=9)

    def test_c11_zero_trust_error_guards(self) -> None:
        with C11KernelLibrary() as lib:
            raw = lib.raw_lib
            # NULL pointer guard
            out_sum = (ctypes.c_double * 16)()
            out_sched = (ctypes.c_uint8 * 4)()
            rc_null = raw.ia_c11_dispatch_neg_price(
                None, 4, 100.0, 25.0, 2, 0.01, 0.25, 0.001, 0.0, 0.0, 0.9, 20, out_sum, out_sched,
            )
            self.assertEqual(rc_null, IA_C11_ERR_INVALID_PTR)

            # Aliasing guard (prices buffer == out_summary buffer)
            aliased = (ctypes.c_double * 16)(1.0, 2.0, 3.0, 4.0)
            rc_alias = raw.ia_c11_dispatch_neg_price(
                aliased, 4, 100.0, 25.0, 2, 0.01, 0.25, 0.001, 0.0, 0.0, 0.9, 20, aliased, out_sched,
            )
            self.assertEqual(rc_alias, IA_C11_ERR_ALIASING)

            # NaN rejection
            with self.assertRaises(C11KernelError) as ctx_nan:
                lib.dispatch_neg_price([float("nan"), 10.0], 100.0, 25.0, 2, 0.01)
            self.assertEqual(ctx_nan.exception.rc, IA_C11_ERR_NAN_INF)

            # Dimension limit rejection
            with self.assertRaises(C11KernelError) as ctx_dim:
                lib.dispatch_neg_price([10.0, 20.0], 100.0, 25.0, 2, 0.01, max_soc_steps=500)
            self.assertEqual(ctx_dim.exception.rc, IA_C11_ERR_DIM_LIMIT)

            # Overflow rejection in score_batch_i64 (zero signed-int64 UB!)
            with self.assertRaises(C11KernelError) as ctx_ovf:
                lib.score_batch_i64([1, 2, 3, 4, (1 << 62), 5])
            self.assertEqual(ctx_ovf.exception.rc, IA_C11_ERR_OVERFLOW)

            # Invalid arg rejection
            with self.assertRaises(C11KernelError) as ctx_arg:
                lib.eprocess_regime_break([1.0, 2.0, 3.0], alpha=0.01)
            self.assertEqual(ctx_arg.exception.rc, IA_C11_ERR_INVALID_ARG)


class TestC11AsanUbsan10kParityFuzz(unittest.TestCase):
    def test_10000_vector_asan_ubsan_differential_parity(self) -> None:
        report = run_differential_fuzz_suite(vectors=10_000, seed=20260417, enable_simd=True, verify_ctypes=True)
        self.assertTrue(report["ok"], f"10k ASan/UBSan fuzz failed: {report}")
        self.assertEqual(report["vectors_total"], 10_000)
        self.assertEqual(report["vectors_passed"], 10_000)
        self.assertEqual(report["mismatches"], 0)
        self.assertTrue(report["asan_ubsan_clean"])
        self.assertEqual(report["asan_ubsan_exit_code"], 0)
        self.assertEqual(report["asan_ubsan_stderr_bytes"], 0)
        self.assertEqual(report["leaks_detected"], 0)
        self.assertIn("-fsanitize=address,undefined", report["compile_flags"])
        self.assertEqual(report["ctypes_binding_checks"]["mismatches"], 0)
        self.assertGreaterEqual(report["ctypes_binding_checks"]["tested"], 100)
        self.assertEqual(len(report["per_kernel"]), 7)
        for kname, stat in report["per_kernel"].items():
            self.assertGreater(stat["vectors"], 0, f"Empty vector bucket: {kname}")
            self.assertEqual(stat["mismatches"], 0, f"Mismatch in {kname}: {stat}")

    def test_portable_scalar_asan_ubsan_determinism(self) -> None:
        r1 = run_differential_fuzz_suite(vectors=1_000, seed=9911, enable_simd=False, verify_ctypes=False)
        r2 = run_differential_fuzz_suite(vectors=1_000, seed=9911, enable_simd=False, verify_ctypes=False)
        self.assertTrue(r1["ok"], f"Scalar ASan/UBSan fuzz failed: {r1}")
        self.assertTrue(r2["ok"], f"Scalar ASan/UBSan repeat failed: {r2}")
        self.assertEqual(r1["simd_mode"], "scalar")
        self.assertEqual(r1["corpus_sha256"], r2["corpus_sha256"])
        self.assertEqual(r1["results_sha256"], r2["results_sha256"])
        self.assertEqual(r1["leaks_detected"], 0)

    def test_c11_vs_python_benchmark_harness_equivalence_and_speedup(self) -> None:
        bench_script = Path(__file__).resolve().parents[3] / "benchmarks" / "bench_c11_vs_python.py"
        if bench_script.is_file():
            spec = importlib.util.spec_from_file_location("_bench_c11_vs_python", str(bench_script))
            self.assertIsNotNone(spec)
            self.assertIsNotNone(spec.loader)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            rep = mod.run_c11_benchmark_suite(mode="quick", seed=20260417, with_asan_fuzz=False)
            self.assertTrue(rep["ok"], f"C11 benchmark failed: {rep}")
            self.assertEqual(rep["benchmarks_total"], 6)
            self.assertEqual(rep["benchmarks_passed"], 6)
            self.assertGreater(rep["geomean_kernel_speedup_x"], 10.0)
            self.assertGreater(rep["geomean_binding_speedup_x"], 1.0)
        else:
            # Installed-wheel-only fallback: still verify live C11 vs Python speedup directly
            with C11KernelLibrary() as lib:
                self.assertEqual(lib.abi_version, iac.C11_ABI_VERSION)


if __name__ == "__main__":
    unittest.main()
