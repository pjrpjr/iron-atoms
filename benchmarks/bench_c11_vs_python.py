#!/usr/bin/env python3
"""Reproducible Wall-Clock Benchmark Harness: ISO C11 Atomic Kernels vs Pure-Python Baselines.

Benchmarks all 6 ISO C11 atomic kernels (`ia_c11_dispatch_neg_price`, `ia_c11_bisect_cliffs`,
`ia_c11_score_batch_i64`, `ia_c11_eprocess_regime_break`, `ia_c11_evt_contagion_shield`,
`ia_c11_bandit_linucb`) head-to-head against their exact pure-Python `iron_atoms_core`
implementations, reporting BOTH:
  - End-to-end Python-to-C11 binding wall-clock (`c11_binding_ms`, including `ctypes` marshaling)
  - Raw C11 kernel wall-clock (`c11_kernel_ms`, pre-marshaled C buffers via `ctypes`)
with strict differential equivalence gates on every benchmark and optional 10,000-vector
ASan/UBSan parity verification.

Usage:
  python3 benchmarks/bench_c11_vs_python.py --mode quick
  python3 benchmarks/bench_c11_vs_python.py --mode full --with-asan-fuzz --json-out bench_c11.json
"""
from __future__ import annotations

import argparse
import ctypes
import json
import math
from pathlib import Path
import random
import statistics
import sys
import time
from typing import Any, Callable, Sequence

_REPO_ROOT = Path(__file__).resolve().parents[1]
_PKG_SRC = _REPO_ROOT / "packages" / "iron-atoms-core" / "src"
if _PKG_SRC.is_dir() and str(_PKG_SRC) not in sys.path:
    sys.path.insert(0, str(_PKG_SRC))

from iron_atoms_core import (  # noqa: E402
    C11KernelLibrary,
    __version__,
    atom1_cliff_arb,
    atom4_stochastic_regime_core,
    atom7_causal_bandit_core,
    py_score_batch_i64,
    run_differential_fuzz_suite,
)
from iron_atoms_core.c11_bindings import _pack_fn_spec  # noqa: E402


def _geomean(values: Sequence[float]) -> float:
    pos = [v for v in values if v > 0.0 and math.isfinite(v)]
    if not pos:
        return 0.0
    return math.exp(sum(math.log(v) for v in pos) / len(pos))


def _time_fn(fn: Callable[[], Any], *, warmup: int, reps: int) -> tuple[float, float, Any]:
    out = None
    for _ in range(warmup):
        out = fn()
    samples_ms: list[float] = []
    for _ in range(reps):
        t0 = time.perf_counter()
        out = fn()
        samples_ms.append((time.perf_counter() - t0) * 1000.0)
    return statistics.median(samples_ms), statistics.mean(samples_ms), out


def _bench_a1_dispatch(lib: C11KernelLibrary, full: bool, seed: int) -> dict[str, Any]:
    rng = random.Random(seed + 1)
    n_slots = 1024 if full else 512
    prices = [round(rng.uniform(-180.0, 240.0), 2) for _ in range(n_slots)]
    kw = {
        "power_kw": 500.0,
        "battery_kwh": 1000.0,
        "min_run_slots": 4,
        "fee_per_kwh": 0.015,
        "slot_hours": 0.25,
        "price_scale": 0.001,
        "compute_rev_per_kwh": 0.04,
        "startup_cost": 1.5,
        "discharge_eff": 0.90,
        "max_soc_steps": 20,
    }
    a1 = atom1_cliff_arb.CliffArbitrageAtom()
    py_med, py_mean, py_out = _time_fn(
        lambda: a1.solve_negative_price_dispatch(
            prices, kw["power_kw"], kw["battery_kwh"], kw["min_run_slots"], kw["fee_per_kwh"],
            slot_hours=kw["slot_hours"], price_scale=kw["price_scale"],
            compute_rev_per_kwh=kw["compute_rev_per_kwh"], startup_cost=kw["startup_cost"],
            discharge_eff=kw["discharge_eff"], max_soc_steps=kw["max_soc_steps"],
        ),
        warmup=1, reps=5 if full else 3,
    )
    c_med, c_mean, c_out = _time_fn(
        lambda: lib.dispatch_neg_price(
            prices, kw["power_kw"], kw["battery_kwh"], kw["min_run_slots"], kw["fee_per_kwh"],
            slot_hours=kw["slot_hours"], price_scale=kw["price_scale"],
            compute_rev_per_kwh=kw["compute_rev_per_kwh"], startup_cost=kw["startup_cost"],
            discharge_eff=kw["discharge_eff"], max_soc_steps=kw["max_soc_steps"],
        ),
        warmup=2, reps=15 if full else 9,
    )
    # Pre-marshaled C11 kernel wall clock
    c_prices = (ctypes.c_double * n_slots)(*prices)
    c_sum = (ctypes.c_double * 16)()
    c_sched = (ctypes.c_uint8 * n_slots)()
    raw = lib.raw_lib
    k_med, k_mean, rc = _time_fn(
        lambda: raw.ia_c11_dispatch_neg_price(
            c_prices, n_slots, kw["power_kw"], kw["battery_kwh"], kw["min_run_slots"],
            kw["fee_per_kwh"], kw["slot_hours"], kw["price_scale"], kw["compute_rev_per_kwh"],
            kw["startup_cost"], kw["discharge_eff"], kw["max_soc_steps"], c_sum, c_sched,
        ),
        warmup=3, reps=25 if full else 15,
    )
    err = max(
        abs(c_out["optimal_profit"] - py_out["optimal_profit"]),
        abs(c_out["greedy_profit"] - py_out["greedy_profit"]),
        abs(c_out["replay_diff"]),
    )
    equiv_ok = rc == 0 and err <= 1e-5 * max(1.0, abs(py_out["optimal_profit"])) and c_out["states_evaluated"] == py_out["states_evaluated"]
    return {
        "benchmark": "a1_dispatch_neg_price",
        "workload": f"BESS Bellman DP (N={n_slots} slots, min_run=4, soc_steps=8)",
        "python_median_ms": round(py_med, 4),
        "python_mean_ms": round(py_mean, 4),
        "c11_binding_median_ms": round(c_med, 4),
        "c11_binding_mean_ms": round(c_mean, 4),
        "c11_kernel_median_ms": round(k_med, 4),
        "c11_kernel_mean_ms": round(k_mean, 4),
        "binding_speedup_x": round(py_med / max(c_med, 1e-9), 2),
        "kernel_speedup_x": round(py_med / max(k_med, 1e-9), 2),
        "measured_error": round(err, 12),
        "max_allowed_error": 1e-5,
        "equivalence_passed": equiv_ok,
    }


def _bench_a1_bisect(lib: C11KernelLibrary, full: bool, seed: int) -> dict[str, Any]:
    rng = random.Random(seed + 2)
    n_specs = 120 if full else 50
    specs: list[tuple[dict[str, Any], float, float]] = []
    for _ in range(n_specs):
        pb = round(rng.uniform(80.0, 140.0), 2)
        specs.append((
            {
                "kind": "tender_scoring",
                "p_bench": pb,
                "unit_cost": round(pb * 0.72, 2),
                "max_score": 60.0,
                "tech_score": 35.0,
                "win_threshold": 88.0,
                "win_steepness": 0.9,
                "alpha_below": 1.0,
                "beta_above": 2.0,
                "below_opt_penalty": 3.5,
            },
            round(pb * 0.70, 2),
            round(pb * 1.30, 2),
        ))
    a1 = atom1_cliff_arb.CliffArbitrageAtom()

    def _run_py() -> list[float]:
        vals: list[float] = []
        for sp, lo, hi in specs:
            fn = atom1_cliff_arb.atom_kernel._build_fn(sp)
            vals.append(float(a1.bisect_cliffs(fn, lo, hi, tol=1e-6, coarse_probes=64)["optimum"]["value"]))
        return vals

    def _run_c11() -> list[float]:
        return [
            float(lib.bisect_cliffs(sp, lo, hi, tol=1e-6, coarse_probes=64)["optimum"]["value"])
            for sp, lo, hi in specs
        ]

    packed = [(_pack_fn_spec(sp), lo, hi) for sp, lo, hi in specs]
    c_bufs = [((ctypes.c_double * len(p))(*p), len(p), k, lo, hi) for (k, p), lo, hi in packed]
    out_sum = (ctypes.c_double * 5)()
    out_cl = (ctypes.c_double * 64)()
    raw = lib.raw_lib

    def _run_raw() -> int:
        rc_acc = 0
        for buf, plen, kind, lo, hi in c_bufs:
            rc_acc |= raw.ia_c11_bisect_cliffs(kind, buf, plen, lo, hi, 1e-6, 64, 8, 4.0, 2.5, 1, out_sum, out_cl, 8)
        return rc_acc

    py_med, py_mean, py_vals = _time_fn(_run_py, warmup=1, reps=5 if full else 3)
    c_med, c_mean, c_vals = _time_fn(_run_c11, warmup=2, reps=15 if full else 9)
    k_med, k_mean, rc = _time_fn(_run_raw, warmup=3, reps=25 if full else 15)
    err = max(abs(a - b) for a, b in zip(py_vals, c_vals))
    equiv_ok = rc == 0 and err <= 1e-5
    return {
        "benchmark": "a1_bisect_cliffs",
        "workload": f"Batch nonlinear cliff bisection + Golden-section ({n_specs} tender curves, probes=64)",
        "python_median_ms": round(py_med, 4),
        "python_mean_ms": round(py_mean, 4),
        "c11_binding_median_ms": round(c_med, 4),
        "c11_binding_mean_ms": round(c_mean, 4),
        "c11_kernel_median_ms": round(k_med, 4),
        "c11_kernel_mean_ms": round(k_mean, 4),
        "binding_speedup_x": round(py_med / max(c_med, 1e-9), 2),
        "kernel_speedup_x": round(py_med / max(k_med, 1e-9), 2),
        "measured_error": round(err, 12),
        "max_allowed_error": 1e-5,
        "equivalence_passed": equiv_ok,
    }


def _bench_a3_score_i64(lib: C11KernelLibrary, full: bool, seed: int) -> dict[str, Any]:
    rng = random.Random(seed + 3)
    n_events = 200_000 if full else 80_000
    data = [rng.randint(-500, 1500) for _ in range(n_events)]
    c_arr = (ctypes.c_int64 * n_events)(*data)
    out_sc = ctypes.c_int64(0)
    raw = lib.raw_lib

    py_med, py_mean, py_val = _time_fn(lambda: py_score_batch_i64(data), warmup=1, reps=5 if full else 3)
    c_med, c_mean, c_val = _time_fn(lambda: lib.score_batch_i64(data), warmup=2, reps=11 if full else 7)
    k_med, k_mean, rc = _time_fn(
        lambda: raw.ia_c11_score_batch_i64(c_arr, n_events, ctypes.byref(out_sc)),
        warmup=5, reps=41 if full else 25,
    )
    err = abs(py_val - c_val) + abs(py_val - int(out_sc.value))
    equiv_ok = rc == 0 and err == 0
    return {
        "benchmark": "a3_score_batch_i64",
        "workload": f"Branchless rule scorer ({n_events:,} int64 events, SIMD={lib.simd_mode})",
        "python_median_ms": round(py_med, 4),
        "python_mean_ms": round(py_mean, 4),
        "c11_binding_median_ms": round(c_med, 4),
        "c11_binding_mean_ms": round(c_mean, 4),
        "c11_kernel_median_ms": round(k_med, 4),
        "c11_kernel_mean_ms": round(k_mean, 4),
        "binding_speedup_x": round(py_med / max(c_med, 1e-9), 2),
        "kernel_speedup_x": round(py_med / max(k_med, 1e-9), 2),
        "measured_error": float(err),
        "max_allowed_error": 0.0,
        "equivalence_passed": equiv_ok,
    }


def _bench_a4_eprocess(lib: C11KernelLibrary, full: bool, seed: int) -> dict[str, Any]:
    rng = random.Random(seed + 4)
    n = 20_000 if full else 8_000
    half = n // 2
    series = [rng.gauss(0.0, 1.0) for _ in range(half)] + [rng.gauss(1.8, 1.0) for _ in range(n - half)]
    a4 = atom4_stochastic_regime_core.StochasticRegimeAtom()
    c_ser = (ctypes.c_double * n)(*series)
    c_sum = (ctypes.c_double * 9)()
    c_brk = (ctypes.c_int32 * n)()
    c_seg = (ctypes.c_double * ((n + 1) * 5))()
    raw = lib.raw_lib

    py_med, py_mean, py_out = _time_fn(
        lambda: a4.eprocess_regime_break(series, alpha=0.01, baseline_window=64, tau=0.5, min_gap=16),
        warmup=1, reps=7 if full else 5,
    )
    c_med, c_mean, c_out = _time_fn(
        lambda: lib.eprocess_regime_break(series, alpha=0.01, baseline_window=64, tau=0.5, min_gap=16),
        warmup=2, reps=15 if full else 9,
    )
    k_med, k_mean, rc = _time_fn(
        lambda: raw.ia_c11_eprocess_regime_break(
            c_ser, n, 0.01, 64, 0.5, 16, 0, 0.0, 0.0, c_sum, c_brk, n, c_seg, n + 1,
        ),
        warmup=3, reps=31 if full else 21,
    )
    err = abs(c_out["max_log_e"] - py_out["max_log_e"])
    equiv_ok = (
        rc == 0
        and err <= 1e-4 * max(1.0, abs(py_out["max_log_e"]))
        and c_out["online_break_indices"] == py_out["online_break_indices"]
        and c_out["first_rejection_idx"] == py_out["first_rejection_idx"]
    )
    return {
        "benchmark": "a4_eprocess_regime_break",
        "workload": f"Ville two-sample E-Process + causal CUSUM (N={n:,} samples)",
        "python_median_ms": round(py_med, 4),
        "python_mean_ms": round(py_mean, 4),
        "c11_binding_median_ms": round(c_med, 4),
        "c11_binding_mean_ms": round(c_mean, 4),
        "c11_kernel_median_ms": round(k_med, 4),
        "c11_kernel_mean_ms": round(k_mean, 4),
        "binding_speedup_x": round(py_med / max(c_med, 1e-9), 2),
        "kernel_speedup_x": round(py_med / max(k_med, 1e-9), 2),
        "measured_error": round(err, 12),
        "max_allowed_error": 1e-4,
        "equivalence_passed": equiv_ok,
    }


def _bench_a4_evt(lib: C11KernelLibrary, full: bool, seed: int) -> dict[str, Any]:
    rng = random.Random(seed + 5)
    m_assets = 24 if full else 16
    n_obs = 2048 if full else 1024
    common = [abs(rng.gauss(0.0, 1.0)) ** 1.7 for _ in range(n_obs)]
    names = [f"ASSET_{i:02d}" for i in range(m_assets)]
    losses = {
        nm: [round(10.0 * (0.4 * common[t] + 0.6 * (abs(rng.gauss(0.0, 1.0)) ** 1.5)), 5) for t in range(n_obs)]
        for nm in names
    }
    a4 = atom4_stochastic_regime_core.StochasticRegimeAtom()
    flat = [x for nm in names for x in losses[nm]]
    c_loss = (ctypes.c_double * len(flat))(*flat)
    c_sum = (ctypes.c_double * 5)()
    c_ast = (ctypes.c_double * (m_assets * 9))()
    c_dep = (ctypes.c_double * (m_assets * m_assets))()
    raw = lib.raw_lib

    py_med, py_mean, py_out = _time_fn(
        lambda: a4.evt_contagion_shield(losses, threshold_q=0.85, alpha=0.99, contagion_boost=0.35, hedge_budget=0.25),
        warmup=1, reps=5 if full else 3,
    )
    c_med, c_mean, c_out = _time_fn(
        lambda: lib.evt_contagion_shield(losses, threshold_q=0.85, alpha=0.99, contagion_boost=0.35, hedge_budget=0.25),
        warmup=2, reps=11 if full else 7,
    )
    k_med, k_mean, rc = _time_fn(
        lambda: raw.ia_c11_evt_contagion_shield(
            c_loss, m_assets, n_obs, 0.85, 0.99, 0.35, 0.25, c_sum, c_ast, c_dep,
        ),
        warmup=3, reps=21 if full else 15,
    )
    err = max(
        abs(c_out["unhedged_systemic_cvar"] - py_out["unhedged_systemic_cvar"]),
        abs(c_out["hedged_systemic_cvar"] - py_out["hedged_systemic_cvar"]),
        abs(c_out["tail_risk_reduction_pct"] - py_out["tail_risk_reduction_pct"]),
    )
    equiv_ok = rc == 0 and err <= 1e-3 * max(1.0, abs(py_out["unhedged_systemic_cvar"]))
    return {
        "benchmark": "a4_evt_contagion_shield",
        "workload": f"Hosking-Wallis PWM-GPD + 64-bit POPCNT EVT ({m_assets} assets x {n_obs} obs)",
        "python_median_ms": round(py_med, 4),
        "python_mean_ms": round(py_mean, 4),
        "c11_binding_median_ms": round(c_med, 4),
        "c11_binding_mean_ms": round(c_mean, 4),
        "c11_kernel_median_ms": round(k_med, 4),
        "c11_kernel_mean_ms": round(k_mean, 4),
        "binding_speedup_x": round(py_med / max(c_med, 1e-9), 2),
        "kernel_speedup_x": round(py_med / max(k_med, 1e-9), 2),
        "measured_error": round(err, 12),
        "max_allowed_error": 1e-3,
        "equivalence_passed": equiv_ok,
    }


def _bench_a7_bandit(lib: C11KernelLibrary, full: bool, seed: int) -> dict[str, Any]:
    rng = random.Random(seed + 6)
    t_rounds = 2500 if full else 900
    d = 8
    prices = [10.0, 15.0, 20.0, 25.0]
    k_arms = len(prices)
    true_thetas = [
        [0.85, 0.15, -0.10, 0.08, -0.05, 0.04, 0.03, -0.02],
        [0.70, 0.12, -0.08, 0.06, -0.04, 0.03, 0.02, -0.01],
        [0.52, 0.09, -0.05, 0.05, -0.03, 0.02, 0.01, -0.01],
        [0.35, 0.06, -0.03, 0.03, -0.02, 0.01, 0.01, -0.01],
    ]
    contexts = [[1.0] + [rng.gauss(0.0, 0.5) for _ in range(d - 1)] for _ in range(t_rounds)]
    rewards = [
        [max(0.01, sum(th[j] * x[j] for j in range(d)) + rng.gauss(0.0, 0.02)) for th in true_thetas]
        for x in contexts
    ]
    floors = [4.0] * t_rounds

    flat_ctx = [v for row in contexts for v in row]
    flat_rew = [v for row in rewards for v in row]
    c_ctx = (ctypes.c_double * len(flat_ctx))(*flat_ctx)
    c_pr = (ctypes.c_double * k_arms)(*prices)
    c_rew = (ctypes.c_double * len(flat_rew))(*flat_rew)
    c_fl = (ctypes.c_double * t_rounds)(*floors)
    c_sum = (ctypes.c_double * 10)()
    c_th = (ctypes.c_double * (k_arms * d))()
    raw = lib.raw_lib

    py_med, py_mean, py_out = _time_fn(
        lambda: atom7_causal_bandit_core.contextual_pricing_bandit(
            contexts, prices, rewards_or_oracle=rewards, cost_floors=floors,
            mode="linucb", alpha_ucb=0.5, l2_reg=1.0, monotone_guardrail=True, record_history=False,
        ),
        warmup=1, reps=5 if full else 3,
    )
    c_med, c_mean, c_out = _time_fn(
        lambda: lib.pricing_bandit_linucb(
            contexts, prices, rewards=rewards, cost_floors=floors,
            alpha_ucb=0.5, l2_reg=1.0, monotone_guardrail=True,
        ),
        warmup=2, reps=11 if full else 7,
    )
    k_med, k_mean, rc = _time_fn(
        lambda: raw.ia_c11_bandit_linucb(
            c_ctx, t_rounds, d, c_pr, k_arms, c_rew, c_fl,
            0.5, 1.0, 0.05, 1, 1, 0.0, 1.0, c_sum, c_th,
        ),
        warmup=3, reps=25 if full else 15,
    )
    max_th_err = max(
        abs(c_out["final_thetas"][k][j] - py_out["final_thetas"][k][j])
        for k in range(k_arms)
        for j in range(d)
    )
    err = max(max_th_err, abs(c_out["cumulative_profit"] - py_out["cumulative_profit"]))
    equiv_ok = rc == 0 and err <= 1e-5 and c_out["monotone_guardrail_merges"] == py_out["monotone_guardrail_merges"]
    return {
        "benchmark": "a7_bandit_linucb",
        "workload": f"Sherman-Morrison O(d^2) LinUCB + PAVA (T={t_rounds:,}, K={k_arms}, d={d})",
        "python_median_ms": round(py_med, 4),
        "python_mean_ms": round(py_mean, 4),
        "c11_binding_median_ms": round(c_med, 4),
        "c11_binding_mean_ms": round(c_mean, 4),
        "c11_kernel_median_ms": round(k_med, 4),
        "c11_kernel_mean_ms": round(k_mean, 4),
        "binding_speedup_x": round(py_med / max(c_med, 1e-9), 2),
        "kernel_speedup_x": round(py_med / max(k_med, 1e-9), 2),
        "measured_error": round(err, 12),
        "max_allowed_error": 1e-5,
        "equivalence_passed": equiv_ok,
    }


def run_c11_benchmark_suite(
    *,
    mode: str = "quick",
    seed: int = 20260417,
    compiler: str | None = None,
    enable_simd: bool = True,
    with_asan_fuzz: bool = False,
    fuzz_vectors: int = 10_000,
) -> dict[str, Any]:
    """Run all 6 C11-vs-Python wall-clock benchmarks and optional ASan/UBSan parity verification."""
    full = mode == "full"
    t0 = time.perf_counter()
    with C11KernelLibrary(compiler=compiler, enable_simd=enable_simd) as lib:
        build_info = dict(lib.build_info)
        build_info.pop("lib_path", None)
        results = [
            _bench_a1_dispatch(lib, full, seed),
            _bench_a1_bisect(lib, full, seed),
            _bench_a3_score_i64(lib, full, seed),
            _bench_a4_eprocess(lib, full, seed),
            _bench_a4_evt(lib, full, seed),
            _bench_a7_bandit(lib, full, seed),
        ]

    all_equiv = all(bool(r["equivalence_passed"]) for r in results)
    binding_ratios = [float(r["binding_speedup_x"]) for r in results]
    kernel_ratios = [float(r["kernel_speedup_x"]) for r in results]

    fuzz_report: dict[str, Any] | None = None
    if with_asan_fuzz:
        fuzz_report = run_differential_fuzz_suite(
            vectors=fuzz_vectors,
            seed=seed,
            enable_simd=enable_simd,
            compiler=compiler,
            verify_ctypes=True,
        )

    ok_all = all_equiv and (fuzz_report is None or bool(fuzz_report["ok"]))
    return {
        "ok": ok_all,
        "package_version": __version__,
        "mode": mode,
        "seed": seed,
        "wall_seconds": round(time.perf_counter() - t0, 3),
        "build": build_info,
        "benchmarks_total": len(results),
        "benchmarks_passed": sum(1 for r in results if r["equivalence_passed"]),
        "geomean_binding_speedup_x": round(_geomean(binding_ratios), 2),
        "geomean_kernel_speedup_x": round(_geomean(kernel_ratios), 2),
        "peak_binding_speedup_x": round(max(binding_ratios), 2),
        "peak_kernel_speedup_x": round(max(kernel_ratios), 2),
        "results": results,
        **({"asan_ubsan_fuzz": fuzz_report} if fuzz_report is not None else {}),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Reproducible Wall-Clock Benchmark: Iron Atoms C11 Atomic Kernels vs Pure-Python",
    )
    parser.add_argument("--mode", choices=["quick", "full"], default="quick")
    parser.add_argument("--seed", type=int, default=20260417)
    parser.add_argument("--compiler", default="", help="Optional C11 compiler override (clang, gcc, cc)")
    parser.add_argument("--no-simd", action="store_true", help="Disable AVX2 SIMD fast-paths")
    parser.add_argument("--with-asan-fuzz", action="store_true", help="Also run 10,000-vector ASan/UBSan parity suite")
    parser.add_argument("--fuzz-vectors", type=int, default=10_000, help="Vector count when --with-asan-fuzz is set")
    parser.add_argument("--json-out", default="", help="Optional path to write full JSON report")
    args = parser.parse_args(list(argv) if argv is not None else None)

    report = run_c11_benchmark_suite(
        mode=args.mode,
        seed=args.seed,
        compiler=args.compiler.strip() or None,
        enable_simd=not args.no_simd,
        with_asan_fuzz=args.with_asan_fuzz,
        fuzz_vectors=args.fuzz_vectors,
    )
    if args.json_out:
        out_p = Path(args.json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    sys.stdout.write(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
