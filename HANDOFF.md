# HANDOFF — MAINLINE-M02-IRON-ATOMS-FUZZ

- **Git Branch**: `cloud/mainline-m02-iron-atoms-fuzz`
- **Verdict**: `PASS_VERIFIED` (22/22 test & audit checks passed, 10,000/10,000 ASan/UBSan parity vectors passed, 0 memory errors, 0 leaks)

## Files Changed
- **Added**: `packages/iron-atoms-core/src/iron_atoms_core/c11/iron_atoms_c11.h` (ISO C11 public ABI header & zero-trust error codes)
- **Added**: `packages/iron-atoms-core/src/iron_atoms_core/c11/iron_atoms_c11.c` (6 strict ISO C11 kernels across Atoms 1/3/4/7 with AVX2 SIMD fast-paths, introsort, POPCNT bitmasks, and NULL/NaN/overflow/aliasing guards)
- **Added**: `packages/iron-atoms-core/src/iron_atoms_core/c11/fuzz_driver_c11.c` (standalone ASan/UBSan binary differential fuzz runner with per-vector exact-size heap allocations for redzone checking)
- **Added**: `packages/iron-atoms-core/src/iron_atoms_core/c11_bindings.py` (zero-dependency `ctypes` + `array.array` bindings & deterministic 10k-vector ASan/UBSan differential parity fuzzer)
- **Added**: `packages/iron-atoms-core/tests/test_c11_parity_fuzz.py` (5 unittest suites covering bindings, zero-trust guards, 10k ASan/UBSan parity, scalar determinism, and benchmark equivalence)
- **Added**: `benchmarks/fuzz_c11_parity.py` (CLI runner for 10k ASan/UBSan parity fuzzing, including `--dual-simd-scalar`)
- **Added**: `benchmarks/bench_c11_vs_python.py` (reproducible wall-clock benchmark harness comparing C11 bindings & raw kernels vs pure-Python baselines)
- **Modified**: `packages/iron-atoms-core/pyproject.toml`, `packages/iron-atoms-core/src/iron_atoms_core/__init__.py`, `packages/iron-atoms-core/src/iron_atoms_core/atoms/atom3_native_superopt/{__init__.py,atom_kernel.py}`, `README.md`
- **Added Root Receipts**: `SOTA_SCOREBOARD.json`, `HANDOFF.md`

## Exact Passing Verification Commands
```bash
PYTHONPATH=packages/iron-atoms-core/src python3 -W error::ResourceWarning -m unittest discover -s packages/iron-atoms-core/tests -v
python3 -W error::ResourceWarning benchmarks/fuzz_c11_parity.py --vectors 10000 --dual-simd-scalar
python3 -W error::ResourceWarning benchmarks/fuzz_c11_parity.py --vectors 10000 --compiler gcc
python3 -W error::ResourceWarning benchmarks/bench_c11_vs_python.py --mode full --with-asan-fuzz
python3 -W error::ResourceWarning scripts/release_security_audit.py --root . --strict
(cd packages/wasm-core && npm test)
```

## Measured Results (Real Live Execution)
- **10,000-Vector ASan/UBSan Parity** (`seed=20260417`, `ASAN_OPTIONS=detect_leaks=1:strict_string_checks=1:detect_stack_use_after_return=1:abort_on_error=1`, `UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1`):
  - **10,000/10,000 passed**, **0 mismatches**, **0 memory/UB errors**, **0 leaks**, **0 bytes stderr**, **150/150 live `ctypes` checks passed**.
  - Verified on **Clang 18.1.3 (AVX2 + scalar)** AND **GCC 13.3.0 (AVX2)**; Clang and GCC AVX2 produced bit-identical output receipts (`results_sha256=01e315b3d1fad9d7...`).
  - Vector split: 2,000 `a1_dispatch_neg_price` (max err `4e-12`), 1,500 `a1_bisect_cliffs` (`0.0`), 2,000 `a4_eprocess_regime_break` (`1e-6`), 1,500 `a4_evt_contagion_shield` (`0.0`), 1,500 `a7_bandit_linucb` (`0.0`), 1,000 `a3_score_batch_i64` (`0.0` bit-exact), 500 `adversarial_memory_ub` (`0.0`).
- **Wall-Clock Speedups (`--mode full`, Clang 18.1.3 `-std=c11 -O3 -mavx2`, 6/6 equiv error `0.0`)**:
  - Geometric mean: **15.50x** end-to-end Python binding speedup / **56.79x** raw C11 kernel speedup.
  - `a1_dispatch_neg_price`: **87.74x** binding (`0.68ms` vs `59.93ms`) / **127.73x** kernel (`0.47ms`).
  - `a1_bisect_cliffs`: **18.20x** binding (`4.04ms` vs `73.52ms`) / **34.06x** kernel (`2.16ms`).
  - `a3_score_batch_i64` (200k): **9.99x** binding (`8.63ms` vs `86.19ms`) / **507.60x** kernel (`0.17ms`).
  - `a4_eprocess_regime_break` (20k): **10.67x** binding (`1.53ms` vs `16.28ms`) / **27.74x** kernel (`0.59ms`).
  - `a4_evt_contagion_shield` (24x2048): **3.16x** binding (`5.31ms` vs `16.79ms`) / **6.11x** kernel (`2.75ms`).
  - `a7_bandit_linucb` (T=2500, d=8): **25.80x** binding (`2.93ms` vs `75.59ms`) / **89.61x** kernel (`0.84ms`).
- **Regression & Hygiene**: `19/19` Python unit tests OK, `2/2` WASM Node tests OK, `8/8` existing SOTA quick benchmarks OK, `release_security_audit.py --strict` **0** secret / private-leak / AST findings.

## Wave+1 Follow-Up for Owning Foreman
1. Port Atom 6 hot loops (over-relaxed Sinkhorn OT & Dinic max-flow) to ISO C11 with AVX2/NEON fast-paths and add them to the 10k ASan/UBSan parity corpus.
2. Add an optional CPython C-API buffer bridge via `atom3_native_superopt` so Python list callers eliminate remaining `array.array` marshaling overhead on large `int64`/`float64` batches.
3. Add a dedicated `c11-asan-ubsan-parity` job to `.github/workflows/ci.yml` running on both `ubuntu-latest` (x86_64 AVX2) and `macos-latest` (ARM64 NEON/scalar).
