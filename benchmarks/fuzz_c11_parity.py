#!/usr/bin/env python3
"""Deterministic 10,000-Vector ASan/UBSan Differential Parity Fuzzer for Iron Atoms C11 Kernels.

Compiles `iron_atoms_c11.c` + `fuzz_driver_c11.c` with `-std=c11 -fsanitize=address,undefined`
(and LeakSanitizer enabled), executes 10,000 deterministic fuzz & adversarial memory-safety
vectors across Atoms 1, 3, 4, and 7, and verifies strict parity against pure-Python
`iron_atoms_core` baselines with zero memory errors and zero undefined behavior.

Usage:
  python3 benchmarks/fuzz_c11_parity.py --vectors 10000 --seed 20260417
  python3 benchmarks/fuzz_c11_parity.py --vectors 10000 --dual-simd-scalar --json-out fuzz_report.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Sequence

_REPO_ROOT = Path(__file__).resolve().parents[1]
_PKG_SRC = _REPO_ROOT / "packages" / "iron-atoms-core" / "src"
if _PKG_SRC.is_dir() and str(_PKG_SRC) not in sys.path:
    sys.path.insert(0, str(_PKG_SRC))

from iron_atoms_core import __version__, run_differential_fuzz_suite  # noqa: E402


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Iron Atoms C11 ASan/UBSan 10,000-Vector Differential Parity Fuzzer",
    )
    parser.add_argument("--vectors", type=int, default=10_000, help="Total deterministic fuzz vectors (default: 10000)")
    parser.add_argument("--seed", type=int, default=20260417, help="Deterministic PRNG master seed")
    parser.add_argument("--compiler", default="", help="Optional C11 compiler override (clang, gcc, cc)")
    parser.add_argument("--no-simd", action="store_true", help="Force portable scalar C11 build (-DIA_C11_NO_SIMD)")
    parser.add_argument(
        "--dual-simd-scalar",
        action="store_true",
        help="Run both SIMD-enabled and portable scalar (-DIA_C11_NO_SIMD) ASan/UBSan builds",
    )
    parser.add_argument("--json-out", default="", help="Optional path to write full JSON report")
    args = parser.parse_args(list(argv) if argv is not None else None)

    cc = args.compiler.strip() or None
    primary = run_differential_fuzz_suite(
        vectors=args.vectors,
        seed=args.seed,
        enable_simd=not args.no_simd,
        compiler=cc,
        verify_ctypes=True,
    )

    report: dict[str, Any]
    if args.dual_simd_scalar and not args.no_simd:
        scalar = run_differential_fuzz_suite(
            vectors=args.vectors,
            seed=args.seed,
            enable_simd=False,
            compiler=cc,
            verify_ctypes=True,
        )
        report = {
            "ok": bool(primary["ok"] and scalar["ok"]),
            "package_version": __version__,
            "mode": "dual_simd_and_scalar",
            "primary_run": primary,
            "scalar_run": scalar,
        }
    else:
        report = {
            "package_version": __version__,
            **primary,
        }

    if args.json_out:
        out_p = Path(args.json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    sys.stdout.write(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
