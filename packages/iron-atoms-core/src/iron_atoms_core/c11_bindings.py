"""Zero-dependency Python `ctypes` bindings & ASan/UBSan differential parity fuzzer for Iron Atoms C11 kernels.

100% Python 3.12 standard library. Compiles the packaged ISO C11 kernels
(`iron_atoms_c11.c`) on demand using the host C11 toolchain (`clang`/`gcc`/`cc`),
verifies deterministic 10,000-vector differential parity against the pure-Python
`iron_atoms_core` atoms under `-fsanitize=address,undefined` (with LeakSanitizer),
and exposes typed Python wrappers matching the unified Iron Atoms schemas.
"""
from __future__ import annotations

import array
import ctypes
import hashlib
from importlib import resources
import math
import os
from pathlib import Path
import platform
import random
import shutil
import struct
import subprocess
import sys
import tempfile
import time
from typing import Any, Mapping, Sequence

from .atoms import (
    atom1_cliff_arb,
    atom4_stochastic_regime_core,
    atom7_causal_bandit_core,
)

C11_ABI_VERSION = 0x00010000

IA_C11_OK = 0
IA_C11_ERR_INVALID_PTR = -1
IA_C11_ERR_OOM = -2
IA_C11_ERR_INVALID_ARG = -3
IA_C11_ERR_NAN_INF = -4
IA_C11_ERR_OVERFLOW = -5
IA_C11_ERR_DIM_LIMIT = -6
IA_C11_ERR_ALIASING = -7

C11_ERROR_CODES: dict[int, str] = {
    IA_C11_OK: "OK",
    IA_C11_ERR_INVALID_PTR: "ERR_INVALID_PTR",
    IA_C11_ERR_OOM: "ERR_OOM",
    IA_C11_ERR_INVALID_ARG: "ERR_INVALID_ARG",
    IA_C11_ERR_NAN_INF: "ERR_NAN_INF",
    IA_C11_ERR_OVERFLOW: "ERR_OVERFLOW",
    IA_C11_ERR_DIM_LIMIT: "ERR_DIM_LIMIT",
    IA_C11_ERR_ALIASING: "ERR_ALIASING",
}

_MODE_NAMES: tuple[str, ...] = (
    "IDLE",
    "CHARGE",
    "DISCHARGE",
    "GRID_COMPUTE",
    "BATT_COMPUTE",
)

_CORPUS_MAGIC = 0x4941465A
_RESULT_MAGIC = 0x49414652
_CORPUS_VER = 1

_OP_DISPATCH = 1
_OP_BISECT = 2
_OP_SCORE_I64 = 3
_OP_EPROCESS = 4
_OP_EVT = 5
_OP_BANDIT = 6


class C11KernelError(RuntimeError):
    """Raised when an ISO C11 atomic kernel returns a negative zero-trust status code."""

    def __init__(self, kernel: str, rc: int) -> None:
        self.kernel = kernel
        self.rc = int(rc)
        self.code_name = C11_ERROR_CODES.get(self.rc, f"ERR_UNKNOWN_{self.rc}")
        super().__init__(f"{kernel} failed with {self.code_name} ({self.rc})")


def get_c11_source_bytes(filename: str) -> bytes:
    """Read packaged ISO C11 source or header bytes via `importlib.resources`."""
    if "/" in filename or "\\" in filename or filename in ("", ".", ".."):
        raise ValueError(f"Invalid C11 source filename: {filename!r}")
    return resources.files("iron_atoms_core").joinpath("c11").joinpath(filename).read_bytes()


def c11_sources_sha256() -> str:
    """Deterministic SHA-256 over the packaged C11 header, kernel implementation, and fuzz driver."""
    h = hashlib.sha256()
    for name in ("iron_atoms_c11.h", "iron_atoms_c11.c", "fuzz_driver_c11.c"):
        raw = get_c11_source_bytes(name)
        h.update(name.encode("utf-8"))
        h.update(b"\0")
        h.update(raw)
        h.update(b"\0")
    return h.hexdigest()


def detect_c_compiler(preferred: str | None = None) -> str:
    """Locate a working C11 compiler (`clang`, `gcc`, or `cc`)."""
    candidates = [preferred] if preferred else ["clang", "gcc", "cc"]
    for name in candidates:
        if not name:
            continue
        found = shutil.which(name)
        if found:
            return found
    raise RuntimeError("No C11 compiler (clang/gcc/cc) found in PATH")


def compiler_version_line(compiler: str) -> str:
    """Return the single-line version banner reported by a C compiler."""
    proc = subprocess.run([compiler, "--version"], capture_output=True, text=True, timeout=10, check=False)
    lines = [ln.strip() for ln in (proc.stdout or proc.stderr or "").splitlines() if ln.strip()]
    return lines[0] if lines else compiler


def host_supports_avx2() -> bool:
    """Detect whether the current x86_64 host CPU advertises AVX2."""
    arch = platform.machine().lower()
    if arch not in ("x86_64", "amd64"):
        return False
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        text = cpuinfo.read_text(encoding="utf-8", errors="replace")
        for line in text.splitlines():
            if line.startswith("flags"):
                tokens = set(line.split())
                return "avx2" in tokens
    return False


def _materialize_c11_sources(dest_dir: Path) -> tuple[Path, Path, Path]:
    dest_dir.mkdir(parents=True, exist_ok=True)
    h_path = dest_dir / "iron_atoms_c11.h"
    c_path = dest_dir / "iron_atoms_c11.c"
    f_path = dest_dir / "fuzz_driver_c11.c"
    h_path.write_bytes(get_c11_source_bytes("iron_atoms_c11.h"))
    c_path.write_bytes(get_c11_source_bytes("iron_atoms_c11.c"))
    f_path.write_bytes(get_c11_source_bytes("fuzz_driver_c11.c"))
    return h_path, c_path, f_path


def _pack_fn_spec(fn_spec: Mapping[str, Any]) -> tuple[int, list[float]]:
    kind = str(fn_spec.get("kind", "tender_scoring"))
    if kind == "tender_scoring":
        pb = float(fn_spec["p_bench"])
        uc = float(fn_spec["unit_cost"])
        return 1, [
            pb,
            uc,
            float(fn_spec.get("max_score", 60.0)),
            float(fn_spec.get("tech_score", 35.0)),
            float(fn_spec.get("win_threshold", 88.0)),
            float(fn_spec.get("win_steepness", 0.9)),
            float(fn_spec.get("alpha_below", 1.0)),
            float(fn_spec.get("beta_above", 2.0)),
            float(fn_spec.get("dump_floor", 0.85 * pb)),
            float(fn_spec.get("cap_ceiling", 1.15 * pb)),
            float(fn_spec.get("below_opt_penalty", 0.0)),
        ]
    if kind == "piecewise_poly":
        packed: list[float] = []
        for seg in fn_spec["segments"]:
            coeffs = [float(c) for c in seg["coeffs"]]
            if not coeffs or len(coeffs) > 8:
                raise ValueError("piecewise_poly segment must have 1..8 coefficients")
            deg = float(len(coeffs) - 1)
            padded = coeffs + [0.0] * (8 - len(coeffs))
            packed.extend([float(seg["lo"]), float(seg["hi"]), deg, *padded])
        return 2, packed
    raise ValueError(f"Unsupported fn_spec kind for C11 kernel: {kind!r}")


def py_score_batch_i64(values: Sequence[int]) -> int:
    """Pure-Python reference implementation for the Atom 3 branchless rule scorer."""
    acc = 0
    for x in values:
        high = 1 if x > 500 else 0
        mid = 1 if 100 < x <= 500 else 0
        pen = 1 if (x & 7) == 0 else 0
        acc += high * (x * 3 - 50) + mid * (x * 2 + 10) + (1 - high - mid) * x - pen * 17
    return acc


def compile_c11_shared_lib(
    out_dir: str | Path,
    *,
    compiler: str | None = None,
    enable_simd: bool = True,
    opt_level: str = "-O3",
    extra_flags: Sequence[str] | None = None,
    timeout: float = 45.0,
) -> dict[str, Any]:
    """Compile `iron_atoms_c11.c` into a shared library loadable via `ctypes.CDLL`."""
    dest = Path(out_dir).resolve()
    _, c_path, _ = _materialize_c11_sources(dest)
    cc = detect_c_compiler(compiler)
    ext = ".dylib" if sys.platform == "darwin" else ".so"
    lib_path = dest / f"libiron_atoms_c11{ext}"
    flags = ["-std=c11", opt_level, "-Wall", "-Wextra", "-Wpedantic", "-Werror", "-shared", "-fPIC"]
    if enable_simd and host_supports_avx2():
        flags.append("-mavx2")
    elif not enable_simd:
        flags.append("-DIA_C11_NO_SIMD")
    if extra_flags:
        flags.extend(str(f) for f in extra_flags)
    cmd = [cc, *flags, str(c_path), "-o", str(lib_path)]
    if sys.platform != "darwin":
        cmd.append("-lm")
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, cwd=str(dest), capture_output=True, text=True, timeout=timeout, check=False)
    dt = time.perf_counter() - t0
    ok = proc.returncode == 0 and lib_path.is_file()
    return {
        "ok": ok,
        "lib_path": str(lib_path) if ok else None,
        "compiler": cc,
        "compiler_version": compiler_version_line(cc),
        "flags": flags,
        "arch": platform.machine(),
        "platform": sys.platform,
        "source_sha256": c11_sources_sha256(),
        "build_s": round(dt, 4),
        "returncode": proc.returncode,
        "stderr": (proc.stderr or proc.stdout or "")[:1000],
    }


def compile_asan_ubsan_fuzz_driver(
    out_dir: str | Path,
    *,
    compiler: str | None = None,
    enable_simd: bool = True,
    extra_flags: Sequence[str] | None = None,
    timeout: float = 60.0,
) -> dict[str, Any]:
    """Compile the standalone C11 differential fuzz driver with `-fsanitize=address,undefined`."""
    dest = Path(out_dir).resolve()
    _, c_path, f_path = _materialize_c11_sources(dest)
    cc = detect_c_compiler(compiler)
    bin_path = dest / "fuzz_driver_c11"
    flags = [
        "-std=c11",
        "-O2",
        "-g",
        "-fsanitize=address,undefined",
        "-fno-omit-frame-pointer",
        "-Wall",
        "-Wextra",
        "-Wpedantic",
        "-Werror",
    ]
    if enable_simd and host_supports_avx2():
        flags.append("-mavx2")
    elif not enable_simd:
        flags.append("-DIA_C11_NO_SIMD")
    if extra_flags:
        flags.extend(str(f) for f in extra_flags)
    cmd = [cc, *flags, str(c_path), str(f_path), "-o", str(bin_path)]
    if sys.platform != "darwin":
        cmd.append("-lm")
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, cwd=str(dest), capture_output=True, text=True, timeout=timeout, check=False)
    dt = time.perf_counter() - t0
    ok = proc.returncode == 0 and bin_path.is_file()
    return {
        "ok": ok,
        "binary_path": str(bin_path) if ok else None,
        "compiler": cc,
        "compiler_version": compiler_version_line(cc),
        "flags": flags,
        "arch": platform.machine(),
        "platform": sys.platform,
        "source_sha256": c11_sources_sha256(),
        "build_s": round(dt, 4),
        "returncode": proc.returncode,
        "stderr": (proc.stderr or proc.stdout or "")[:1000],
    }


def _as_f64_buf(seq: Sequence[float]) -> tuple[array.array | None, Any]:
    if not seq:
        return None, None
    arr = seq if (isinstance(seq, array.array) and seq.typecode == "d") else array.array("d", seq)
    return arr, ctypes.cast(arr.buffer_info()[0], ctypes.POINTER(ctypes.c_double))


def _as_i64_buf(seq: Sequence[int]) -> tuple[array.array | None, Any]:
    if not seq:
        return None, None
    arr = seq if (isinstance(seq, array.array) and seq.typecode == "q") else array.array("q", seq)
    return arr, ctypes.cast(arr.buffer_info()[0], ctypes.POINTER(ctypes.c_int64))


class C11KernelLibrary:
    """Typed `ctypes` wrapper around the compiled ISO C11 Iron Atoms atomic kernel library."""

    def __init__(
        self,
        *,
        compiler: str | None = None,
        enable_simd: bool = True,
        opt_level: str = "-O3",
        extra_flags: Sequence[str] | None = None,
        build_dir: str | Path | None = None,
    ) -> None:
        self._tmp_dir: tempfile.TemporaryDirectory[str] | None = None
        if build_dir is None:
            self._tmp_dir = tempfile.TemporaryDirectory(prefix="iron_atoms_c11_")
            work_dir = Path(self._tmp_dir.name)
        else:
            work_dir = Path(build_dir)
        receipt = compile_c11_shared_lib(
            work_dir,
            compiler=compiler,
            enable_simd=enable_simd,
            opt_level=opt_level,
            extra_flags=extra_flags,
        )
        if not receipt["ok"] or not receipt["lib_path"]:
            self.close()
            raise RuntimeError(f"Failed to compile Iron Atoms C11 library: {receipt['stderr']}")
        self._lib = ctypes.CDLL(receipt["lib_path"])
        self._bind_signatures()
        self.build_info: dict[str, Any] = {
            **receipt,
            "abi_version": int(self._lib.ia_c11_abi_version()),
            "simd_mode": self._lib.ia_c11_simd_mode().decode("ascii"),
        }

    def _bind_signatures(self) -> None:
        c_dbl_p = ctypes.POINTER(ctypes.c_double)
        c_u8_p = ctypes.POINTER(ctypes.c_uint8)
        c_i32_p = ctypes.POINTER(ctypes.c_int32)
        c_i64_p = ctypes.POINTER(ctypes.c_int64)

        self._lib.ia_c11_abi_version.argtypes = []
        self._lib.ia_c11_abi_version.restype = ctypes.c_uint32

        self._lib.ia_c11_simd_mode.argtypes = []
        self._lib.ia_c11_simd_mode.restype = ctypes.c_char_p

        self._lib.ia_c11_dispatch_neg_price.argtypes = [
            c_dbl_p, ctypes.c_int32,
            ctypes.c_double, ctypes.c_double, ctypes.c_int32, ctypes.c_double,
            ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
            ctypes.c_double, ctypes.c_int32, c_dbl_p, c_u8_p,
        ]
        self._lib.ia_c11_dispatch_neg_price.restype = ctypes.c_int32

        self._lib.ia_c11_bisect_cliffs.argtypes = [
            ctypes.c_int32, c_dbl_p, ctypes.c_int32,
            ctypes.c_double, ctypes.c_double, ctypes.c_double,
            ctypes.c_int32, ctypes.c_int32,
            ctypes.c_double, ctypes.c_double, ctypes.c_int32,
            c_dbl_p, c_dbl_p, ctypes.c_int32,
        ]
        self._lib.ia_c11_bisect_cliffs.restype = ctypes.c_int32

        self._lib.ia_c11_score_batch_i64.argtypes = [c_i64_p, ctypes.c_int32, c_i64_p]
        self._lib.ia_c11_score_batch_i64.restype = ctypes.c_int32

        self._lib.ia_c11_eprocess_regime_break.argtypes = [
            c_dbl_p, ctypes.c_int32,
            ctypes.c_double, ctypes.c_int32, ctypes.c_double, ctypes.c_int32,
            ctypes.c_int32, ctypes.c_double, ctypes.c_double,
            c_dbl_p, c_i32_p, ctypes.c_int32, c_dbl_p, ctypes.c_int32,
        ]
        self._lib.ia_c11_eprocess_regime_break.restype = ctypes.c_int32

        self._lib.ia_c11_evt_contagion_shield.argtypes = [
            c_dbl_p, ctypes.c_int32, ctypes.c_int32,
            ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
            c_dbl_p, c_dbl_p, c_dbl_p,
        ]
        self._lib.ia_c11_evt_contagion_shield.restype = ctypes.c_int32

        self._lib.ia_c11_bandit_linucb.argtypes = [
            c_dbl_p, ctypes.c_int32, ctypes.c_int32,
            c_dbl_p, ctypes.c_int32, c_dbl_p, c_dbl_p,
            ctypes.c_double, ctypes.c_double, ctypes.c_double,
            ctypes.c_int32, ctypes.c_int32, ctypes.c_double, ctypes.c_double,
            c_dbl_p, c_dbl_p,
        ]
        self._lib.ia_c11_bandit_linucb.restype = ctypes.c_int32

    @property
    def raw_lib(self) -> ctypes.CDLL:
        """Underlying `ctypes.CDLL` handle for direct low-level buffer benchmarks."""
        return self._lib

    @property
    def abi_version(self) -> int:
        return int(self.build_info["abi_version"])

    @property
    def simd_mode(self) -> str:
        return str(self.build_info["simd_mode"])

    def close(self) -> None:
        if self._tmp_dir is not None:
            self._tmp_dir.cleanup()
            self._tmp_dir = None

    def __enter__(self) -> "C11KernelLibrary":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def dispatch_neg_price(
        self,
        prices: Sequence[float],
        power_kw: float,
        battery_kwh: float,
        min_run_slots: int,
        fee_per_kwh: float,
        *,
        slot_hours: float = 0.25,
        price_scale: float = 0.001,
        compute_rev_per_kwh: float = 0.0,
        startup_cost: float = 0.0,
        discharge_eff: float = 0.90,
        max_soc_steps: int = 20,
    ) -> dict[str, Any]:
        n = len(prices)
        _p_arr, c_prices = _as_f64_buf(prices)
        out_sum = (ctypes.c_double * 16)()
        out_sched = (ctypes.c_uint8 * n)() if n > 0 else None
        rc = self._lib.ia_c11_dispatch_neg_price(
            c_prices,
            n,
            float(power_kw),
            float(battery_kwh),
            int(min_run_slots),
            float(fee_per_kwh),
            float(slot_hours),
            float(price_scale),
            float(compute_rev_per_kwh),
            float(startup_cost),
            float(discharge_eff),
            int(max_soc_steps),
            out_sum,
            out_sched,
        )
        del _p_arr
        if rc != IA_C11_OK:
            raise C11KernelError("ia_c11_dispatch_neg_price", rc)
        schedule = [_MODE_NAMES[out_sched[i]] for i in range(n)] if out_sched is not None else []
        counts = {
            _MODE_NAMES[idx]: int(out_sum[10 + idx])
            for idx in range(5)
            if int(out_sum[10 + idx]) > 0
        }
        return {
            "optimal_profit": round(float(out_sum[0]), 6),
            "greedy_profit": round(float(out_sum[1]), 6),
            "dp_advantage_over_greedy": round(float(out_sum[2]), 6),
            "energy_harvested_kwh": round(float(out_sum[3]), 4),
            "negative_slots_total": int(out_sum[4]),
            "negative_slots_captured": int(out_sum[5]),
            "mode_counts": counts,
            "schedule": schedule,
            "states_evaluated": int(out_sum[6]),
            "replay_diff": float(out_sum[8]),
        }

    def bisect_cliffs(
        self,
        fn_spec: Mapping[str, Any],
        lo: float,
        hi: float,
        *,
        tol: float = 1e-6,
        coarse_probes: int = 64,
        max_cliffs: int = 8,
        jump_ratio: float = 4.0,
        kink_ratio: float = 2.5,
        optimize: bool = True,
    ) -> dict[str, Any]:
        fn_kind, params = _pack_fn_spec(fn_spec)
        _p_arr, c_params = _as_f64_buf(params)
        cap = max(1, min(64, int(max_cliffs)))
        out_sum = (ctypes.c_double * 5)()
        out_cliffs = (ctypes.c_double * (cap * 8))()
        rc = self._lib.ia_c11_bisect_cliffs(
            fn_kind,
            c_params,
            len(params),
            float(lo),
            float(hi),
            float(tol),
            int(coarse_probes),
            int(max_cliffs),
            float(jump_ratio),
            float(kink_ratio),
            1 if optimize else 0,
            out_sum,
            out_cliffs,
            cap,
        )
        del _p_arr
        if rc != IA_C11_OK:
            raise C11KernelError("ia_c11_bisect_cliffs", rc)
        n_cliffs = min(cap, int(out_sum[0]))
        cliffs: list[dict[str, Any]] = []
        for k in range(n_cliffs):
            b = k * 8
            cliffs.append({
                "x": float(out_cliffs[b]),
                "kind": "jump" if out_cliffs[b + 1] > 0.5 else "kink",
                "left_val": float(out_cliffs[b + 2]),
                "right_val": float(out_cliffs[b + 3]),
                "jump": float(out_cliffs[b + 4]),
                "left_slope": float(out_cliffs[b + 5]),
                "right_slope": float(out_cliffs[b + 6]),
                "slope_change": float(out_cliffs[b + 7]),
            })
        opt = {"x": float(out_sum[3]), "value": float(out_sum[4])} if optimize else None
        return {
            "cliffs": cliffs,
            "optimum": opt,
            "evals": int(out_sum[1]),
            "tolerance": float(tol),
        }

    def score_batch_i64(self, values: Sequence[int]) -> int:
        n = len(values)
        try:
            _v_arr, c_vals = _as_i64_buf(values)
        except OverflowError as exc:
            raise C11KernelError("ia_c11_score_batch_i64", IA_C11_ERR_OVERFLOW) from exc
        out = ctypes.c_int64(0)
        rc = self._lib.ia_c11_score_batch_i64(c_vals, n, ctypes.byref(out))
        del _v_arr
        if rc != IA_C11_OK:
            raise C11KernelError("ia_c11_score_batch_i64", rc)
        return int(out.value)

    def eprocess_regime_break(
        self,
        series: Sequence[float],
        *,
        alpha: float = 0.01,
        baseline_window: int = 32,
        tau: float = 0.5,
        min_gap: int = 8,
        known_mu: float | None = None,
        known_sigma: float | None = None,
    ) -> dict[str, Any]:
        n = len(series)
        _s_arr, c_ser = _as_f64_buf(series)
        out_sum = (ctypes.c_double * 9)()
        brk_cap = max(1, n)
        seg_cap = max(1, n + 1)
        out_brk = (ctypes.c_int32 * brk_cap)()
        out_seg = (ctypes.c_double * (seg_cap * 5))()
        use_known = 1 if (known_mu is not None and known_sigma is not None) else 0
        rc = self._lib.ia_c11_eprocess_regime_break(
            c_ser,
            n,
            float(alpha),
            int(baseline_window),
            float(tau),
            int(min_gap),
            use_known,
            float(known_mu or 0.0),
            float(known_sigma or 0.0),
            out_sum,
            out_brk,
            brk_cap,
            out_seg,
            seg_cap,
        )
        del _s_arr
        if rc != IA_C11_OK:
            raise C11KernelError("ia_c11_eprocess_regime_break", rc)
        n_brk = int(out_sum[8])
        breaks = [int(out_brk[i]) for i in range(min(n_brk, brk_cap))]
        n_segs = min(seg_cap, n_brk + 1)
        segments: list[dict[str, Any]] = []
        for s in range(n_segs):
            b = s * 5
            if int(out_seg[b + 2]) <= 0:
                continue
            segments.append({
                "start": int(out_seg[b]),
                "end": int(out_seg[b + 1]),
                "length": int(out_seg[b + 2]),
                "mean": round(float(out_seg[b + 3]), 6),
                "std": round(float(out_seg[b + 4]), 6),
            })
        first_rej = int(out_sum[5])
        max_log_e = float(out_sum[6])
        max_e = float(out_sum[7])
        return {
            "n_obs": int(out_sum[0]),
            "baseline_window": int(out_sum[1]),
            "baseline_mu": round(float(out_sum[2]), 6),
            "baseline_sigma": round(float(out_sum[3]), 6),
            "alpha": float(alpha),
            "ville_type1_bound": float(alpha),
            "threshold_inv_alpha": round(1.0 / float(alpha), 6),
            "anytime_valid_rejected": out_sum[4] > 0.5,
            "first_rejection_idx": None if first_rej < 0 else first_rej,
            "max_log_e": round(max_log_e, 6),
            "max_e_value": round(max_e, 6) if max_log_e < 40.0 else float(f"{max_e:.6e}"),
            "online_break_indices": breaks,
            "n_breaks": n_brk,
            "regime_segments": segments,
        }

    def evt_contagion_shield(
        self,
        loss_series: Mapping[str, Sequence[float]],
        *,
        threshold_q: float = 0.85,
        alpha: float = 0.99,
        contagion_boost: float = 0.35,
        hedge_budget: float = 0.25,
    ) -> dict[str, Any]:
        names = sorted(loss_series.keys())
        if not names:
            raise ValueError("loss_series must be non-empty")
        m = len(names)
        n_obs = min(len(loss_series[k]) for k in names)
        loss_arr = array.array("d")
        for k in names:
            row = loss_series[k]
            loss_arr.extend(row if len(row) == n_obs else row[:n_obs])
        c_losses = ctypes.cast(loss_arr.buffer_info()[0], ctypes.POINTER(ctypes.c_double)) if loss_arr else None
        out_sum = (ctypes.c_double * 5)()
        out_assets = (ctypes.c_double * (m * 9))()
        out_dep = (ctypes.c_double * (m * m))()
        rc = self._lib.ia_c11_evt_contagion_shield(
            c_losses,
            m,
            n_obs,
            float(threshold_q),
            float(alpha),
            float(contagion_boost),
            float(hedge_budget),
            out_sum,
            out_assets,
            out_dep,
        )
        del loss_arr
        if rc != IA_C11_OK:
            raise C11KernelError("ia_c11_evt_contagion_shield", rc)
        assets: dict[str, dict[str, Any]] = {}
        hedges: dict[str, float] = {}
        dep: dict[str, dict[str, float]] = {}
        for i, name in enumerate(names):
            b = i * 9
            assets[name] = {
                "threshold_u": round(float(out_assets[b]), 6),
                "exceedances": int(out_assets[b + 1]),
                "gpd_xi": round(float(out_assets[b + 2]), 6),
                "gpd_beta": round(float(out_assets[b + 3]), 6),
                "evt_var": round(float(out_assets[b + 4]), 6),
                "evt_es_cvar": round(float(out_assets[b + 5]), 6),
                "contagion_inflow_lambda": round(float(out_assets[b + 6]), 4),
                "contagion_amplified_cvar": round(float(out_assets[b + 7]), 6),
            }
            hedges[name] = round(float(out_assets[b + 8]), 4)
            dep[name] = {names[j]: float(out_dep[i * m + j]) for j in range(m)}
        top_idx = int(out_sum[3])
        return {
            "n_assets": m,
            "n_obs": n_obs,
            "alpha": float(alpha),
            "threshold_q": float(threshold_q),
            "contagion_boost": float(contagion_boost),
            "hedge_budget": float(out_sum[4]),
            "unhedged_systemic_cvar": round(float(out_sum[0]), 6),
            "hedged_systemic_cvar": round(float(out_sum[1]), 6),
            "tail_risk_reduction_pct": round(float(out_sum[2]), 4),
            "top_contagion_node": names[top_idx],
            "optimal_hedge_coverage": hedges,
            "assets": assets,
            "tail_dependence_matrix": dep,
        }

    def pricing_bandit_linucb(
        self,
        contexts: Sequence[Sequence[float]],
        prices: Sequence[float],
        *,
        rewards: Sequence[Sequence[float]],
        cost_floors: Sequence[float] | None = None,
        alpha_ucb: float = 1.25,
        l2_reg: float = 1.0,
        delta: float = 0.05,
        monotone_guardrail: bool = True,
        demand_bounds: tuple[float, float] | None = (0.0, 1.0),
    ) -> dict[str, Any]:
        t_rounds = len(contexts)
        k_arms = len(prices)
        d = len(contexts[0]) if t_rounds > 0 else 0
        ctx_arr = array.array("d")
        for row in contexts:
            ctx_arr.extend(row)
        rew_arr = array.array("d")
        for row in rewards:
            rew_arr.extend(row)
        _pr_arr, c_pr = _as_f64_buf(prices)
        _fl_arr, c_fl = _as_f64_buf(cost_floors) if cost_floors is not None else (None, None)
        c_ctx = ctypes.cast(ctx_arr.buffer_info()[0], ctypes.POINTER(ctypes.c_double)) if ctx_arr else None
        c_rew = ctypes.cast(rew_arr.buffer_info()[0], ctypes.POINTER(ctypes.c_double)) if rew_arr else None
        out_sum = (ctypes.c_double * 10)()
        out_th = (ctypes.c_double * max(1, k_arms * d))()
        use_db = 1 if demand_bounds is not None else 0
        d_lo = float(demand_bounds[0]) if demand_bounds is not None else 0.0
        d_hi = float(demand_bounds[1]) if demand_bounds is not None else 1.0
        rc = self._lib.ia_c11_bandit_linucb(
            c_ctx,
            t_rounds,
            d,
            c_pr,
            k_arms,
            c_rew,
            c_fl,
            float(alpha_ucb),
            float(l2_reg),
            float(delta),
            1 if monotone_guardrail else 0,
            use_db,
            d_lo,
            d_hi,
            out_sum,
            out_th,
        )
        del ctx_arr, rew_arr, _pr_arr, _fl_arr
        if rc != IA_C11_OK:
            raise C11KernelError("ia_c11_bandit_linucb", rc)
        final_thetas = [
            [round(float(out_th[k * d + j]), 12) for j in range(d)]
            for k in range(k_arms)
        ]
        return {
            "mode": "linucb",
            "rounds": t_rounds,
            "n_arms": k_arms,
            "context_dim": d,
            "cumulative_profit": round(float(out_sum[0]), 6),
            "oracle_optimal_profit": round(float(out_sum[1]), 6),
            "cumulative_regret": round(float(out_sum[2]), 6),
            "empirical_ucb_regret_bound": round(float(out_sum[3]), 6),
            "oful_analytical_regret_bound": round(float(out_sum[4]), 6),
            "regret_within_bound": out_sum[5] > 0.5,
            "total_elliptical_info_gain": round(float(out_sum[6]), 6),
            "monotone_guardrail_merges": int(out_sum[7]),
            "floor_guardrail_blocks": int(out_sum[8]),
            "floor_fallbacks": int(out_sum[9]),
            "final_thetas": final_thetas,
        }


# =========================================================================
# Deterministic 10,000-Vector Differential Parity Fuzz Suite (ASan + UBSan)
# =========================================================================


def _allocate_vector_budget(total_vectors: int) -> dict[str, int]:
    if total_vectors < 7:
        raise ValueError("total_vectors must be >= 7")
    weights = [
        ("a1_dispatch_neg_price", 0.20),
        ("a1_bisect_cliffs", 0.15),
        ("a4_eprocess_regime_break", 0.20),
        ("a4_evt_contagion_shield", 0.15),
        ("a7_bandit_linucb", 0.15),
        ("a3_score_batch_i64", 0.10),
        ("adversarial_memory_ub", 0.05),
    ]
    counts: dict[str, int] = {}
    used = 0
    for name, w in weights[:-1]:
        c = max(1, int(round(total_vectors * w)))
        counts[name] = c
        used += c
    counts[weights[-1][0]] = max(1, total_vectors - used)
    diff = sum(counts.values()) - total_vectors
    if diff != 0:
        counts["a1_dispatch_neg_price"] -= diff
    return counts


def _gen_dispatch_case(rng: random.Random, idx: int) -> dict[str, Any]:
    if idx == 0:
        n = 0
    elif idx == 1:
        n = 1
    else:
        n = rng.randint(1, 36)
    prices = [round(rng.uniform(-220.0, 280.0), 3) for _ in range(n)]
    power_kw = rng.choice([0.0, 25.0, 100.0, 250.0]) if idx % 17 == 0 else round(rng.uniform(10.0, 500.0), 2)
    battery_kwh = 0.0 if idx % 11 == 0 else round(rng.uniform(5.0, 400.0), 2)
    min_run = rng.randint(1, 4)
    fee = round(rng.uniform(0.0, 0.08), 4)
    slot_hours = rng.choice([0.25, 0.5, 1.0])
    price_scale = rng.choice([0.001, 0.01])
    comp_rev = 0.0 if idx % 3 == 0 else round(rng.uniform(0.01, 0.25), 4)
    startup = 0.0 if idx % 2 == 0 else round(rng.uniform(0.0, 15.0), 3)
    eff = round(rng.uniform(0.65, 1.0), 3)
    max_soc = rng.randint(1, 10)
    return {
        "op": _OP_DISPATCH,
        "kernel": "a1_dispatch_neg_price",
        "expected_rc": IA_C11_OK,
        "prices": prices,
        "power_kw": power_kw,
        "battery_kwh": battery_kwh,
        "min_run_slots": min_run,
        "fee_per_kwh": fee,
        "slot_hours": slot_hours,
        "price_scale": price_scale,
        "compute_rev_per_kwh": comp_rev,
        "startup_cost": startup,
        "discharge_eff": eff,
        "max_soc_steps": max_soc,
        "flags": 0,
    }


def _gen_bisect_case(rng: random.Random, idx: int) -> dict[str, Any]:
    if idx % 3 != 2:
        pb = round(rng.uniform(50.0, 200.0), 2)
        uc = round(pb * rng.uniform(0.55, 0.85), 2)
        fn_spec: dict[str, Any] = {
            "kind": "tender_scoring",
            "p_bench": pb,
            "unit_cost": uc,
            "max_score": round(rng.uniform(45.0, 70.0), 2),
            "tech_score": round(rng.uniform(25.0, 45.0), 2),
            "win_threshold": round(rng.uniform(75.0, 95.0), 2),
            "win_steepness": round(rng.uniform(0.4, 1.8), 3),
            "alpha_below": round(rng.uniform(0.5, 2.0), 3),
            "beta_above": round(rng.uniform(1.0, 3.5), 3),
            "dump_floor": round(pb * rng.uniform(0.75, 0.90), 2),
            "cap_ceiling": round(pb * rng.uniform(1.10, 1.30), 2),
            "below_opt_penalty": 0.0 if idx % 2 == 0 else round(rng.uniform(1.0, 8.0), 2),
        }
        lo = round(pb * 0.65, 2)
        hi = round(pb * 1.35, 2)
    else:
        split = round(rng.uniform(2.0, 8.0), 2)
        a0 = round(rng.uniform(-5.0, 5.0), 2)
        a1 = round(rng.uniform(-2.0, 4.0), 2)
        a2 = round(rng.uniform(-0.8, 0.3), 3)
        b0 = round(rng.uniform(-10.0, 15.0), 2)
        b1 = round(rng.uniform(-3.0, 3.0), 2)
        b2 = round(rng.uniform(-0.8, 0.2), 3)
        fn_spec = {
            "kind": "piecewise_poly",
            "segments": [
                {"lo": 0.0, "hi": split, "coeffs": [a0, a1, a2]},
                {"lo": split + 1e-9, "hi": 10.0, "coeffs": [b0, b1, b2]},
            ],
        }
        lo, hi = 0.0, 10.0
    fn_kind, fn_params = _pack_fn_spec(fn_spec)
    return {
        "op": _OP_BISECT,
        "kernel": "a1_bisect_cliffs",
        "expected_rc": IA_C11_OK,
        "fn_spec": fn_spec,
        "fn_kind": fn_kind,
        "fn_params": fn_params,
        "lo": lo,
        "hi": hi,
        "tol": rng.choice([1e-5, 1e-6]),
        "coarse_probes": rng.randint(16, 48),
        "max_cliffs": rng.randint(2, 8),
        "jump_ratio": 4.0,
        "kink_ratio": 2.5,
        "optimize": 0 if idx % 7 == 0 else 1,
        "out_cliffs_cap": 8,
        "flags": 0,
    }


def _gen_score_i64_case(rng: random.Random, idx: int) -> dict[str, Any]:
    # Deliberately exercise every SIMD alignment/tail remainder (0, 1, 2, 3 mod 4)
    if idx < 24:
        n = idx
    else:
        n = rng.randint(0, 260)
    if idx % 5 == 0:
        boundary_pool = [-1000, -501, -500, -16, -8, -7, -1, 0, 1, 7, 8, 99, 100, 101, 499, 500, 501, 1000, 10**9, -(10**9)]
        vals = [rng.choice(boundary_pool) for _ in range(n)]
    else:
        vals = [rng.randint(-100_000, 100_000) for _ in range(n)]
    return {
        "op": _OP_SCORE_I64,
        "kernel": "a3_score_batch_i64",
        "expected_rc": IA_C11_OK,
        "values": vals,
        "flags": 0,
    }


def _gen_eprocess_case(rng: random.Random, idx: int) -> dict[str, Any]:
    n = rng.randint(6, 96)
    use_known = 1 if idx % 4 == 0 else 0
    if idx % 13 == 0:
        # Constant series (tests sigma0 floor 1e-9)
        cval = round(rng.uniform(-10.0, 10.0), 3)
        series = [cval] * n
    elif idx % 3 == 0:
        # Stationary null
        mu = rng.uniform(-5.0, 5.0)
        sd = rng.uniform(0.3, 3.0)
        series = [round(rng.gauss(mu, sd), 5) for _ in range(n)]
    else:
        # Regime shift
        split = rng.randint(max(4, n // 3), max(5, (2 * n) // 3))
        mu1 = rng.uniform(-5.0, 5.0)
        sd1 = rng.uniform(0.3, 2.5)
        shift = rng.choice([-1.0, 1.0]) * rng.uniform(1.5, 6.0) * sd1
        series = [round(rng.gauss(mu1, sd1), 5) for _ in range(split)] + [
            round(rng.gauss(mu1 + shift, sd1), 5) for _ in range(n - split)
        ]
    alpha = rng.choice([0.001, 0.01, 0.05, 0.1])
    bw = rng.randint(4, min(32, max(4, n // 2)))
    tau = rng.choice([0.25, 0.5, 1.0])
    min_gap = rng.randint(2, 12)
    known_mu = round(rng.uniform(-2.0, 2.0), 3) if use_known else 0.0
    known_sigma = round(rng.uniform(0.5, 3.0), 3) if use_known else 1.0
    return {
        "op": _OP_EPROCESS,
        "kernel": "a4_eprocess_regime_break",
        "expected_rc": IA_C11_OK,
        "series": series,
        "alpha": alpha,
        "baseline_window": bw,
        "tau": tau,
        "min_gap": min_gap,
        "use_known": use_known,
        "known_mu": known_mu,
        "known_sigma": known_sigma,
        "out_breaks_cap": n,
        "out_segments_cap": n + 1,
        "flags": 0,
    }


def _gen_evt_case(rng: random.Random, idx: int) -> dict[str, Any]:
    m = rng.randint(1, 6)
    # Cross 64-bit, 128-bit, and 256-bit (4-word AVX2) bitmask boundaries!
    if idx % 7 == 0:
        n_obs = rng.choice([12, 63, 64, 65, 127, 128, 129, 255, 256, 257])
    else:
        n_obs = rng.randint(12, 140)
    names = [f"A{i:02d}" for i in range(m)]
    loss_series: dict[str, list[float]] = {}
    if idx % 19 == 0:
        # Constant losses (zero exceedances edge case)
        for name in names:
            loss_series[name] = [5.0] * n_obs
    else:
        common = [abs(rng.gauss(0.0, 1.0)) ** 1.6 for _ in range(n_obs)]
        for name in names:
            scale = rng.uniform(0.5, 20.0)
            shock_w = rng.uniform(0.1, 0.8)
            loss_series[name] = [
                round(scale * (shock_w * common[t] + (1.0 - shock_w) * (abs(rng.gauss(0.0, 1.0)) ** 1.5)), 5)
                for t in range(n_obs)
            ]
    return {
        "op": _OP_EVT,
        "kernel": "a4_evt_contagion_shield",
        "expected_rc": IA_C11_OK,
        "names": names,
        "loss_series": loss_series,
        "m_assets": m,
        "n_obs": n_obs,
        "threshold_q": rng.choice([0.75, 0.80, 0.85, 0.90]),
        "alpha": rng.choice([0.95, 0.975, 0.99]),
        "contagion_boost": round(rng.uniform(0.0, 0.75), 3),
        "hedge_budget": round(rng.uniform(0.0, 0.60), 3),
        "flags": 0,
    }


def _gen_bandit_case(rng: random.Random, idx: int) -> dict[str, Any]:
    # Exercise both d < 4 (scalar) and d >= 4 (AVX2) plus non-multiple-of-4 tails (5, 7, 9)
    t_rounds = rng.randint(1, 28)
    d = rng.choice([1, 2, 3, 4, 5, 6, 7, 8, 9])
    k_arms = rng.randint(1, 5)
    # Distinct prices (optionally unsorted to verify stable price sorting parity!)
    base_prices = sorted(round(rng.uniform(5.0, 40.0), 3) for _ in range(k_arms))
    for i in range(1, k_arms):
        if base_prices[i] <= base_prices[i - 1] + 0.05:
            base_prices[i] = round(base_prices[i - 1] + 0.5, 3)
    prices = list(base_prices)
    if idx % 3 == 0 and k_arms > 1:
        rng.shuffle(prices)
    contexts = [[1.0] + [round(rng.gauss(0.0, 0.6), 4) for _ in range(d - 1)] for _ in range(t_rounds)]
    rewards = [[round(rng.uniform(0.05, 0.95), 4) for _ in range(k_arms)] for _ in range(t_rounds)]
    has_floors = 0 if idx % 4 == 0 else 1
    if has_floors:
        if idx % 11 == 0:
            # Force floor fallbacks (floor above max price)
            floors: list[float] | None = [round(max(prices) + 5.0, 2) for _ in range(t_rounds)]
        else:
            floors = [round(rng.uniform(0.0, max(prices) * 0.8), 2) for _ in range(t_rounds)]
    else:
        floors = None
    mono = 1 if idx % 2 == 0 else 0
    use_db = 0 if idx % 5 == 0 else 1
    return {
        "op": _OP_BANDIT,
        "kernel": "a7_bandit_linucb",
        "expected_rc": IA_C11_OK,
        "contexts": contexts,
        "t_rounds": t_rounds,
        "d": d,
        "prices": prices,
        "k_arms": k_arms,
        "rewards": rewards,
        "cost_floors": floors,
        "alpha_ucb": round(rng.uniform(0.1, 2.0), 3),
        "l2_reg": round(rng.uniform(0.1, 3.0), 3),
        "delta": rng.choice([0.01, 0.05, 0.1]),
        "monotone_guardrail": mono,
        "use_demand_bounds": use_db,
        "demand_lo": 0.0,
        "demand_hi": 1.0,
        "flags": 0,
    }


def _gen_adversarial_case(idx: int) -> dict[str, Any]:
    """Deterministic zero-trust memory-safety, NULL, aliasing, NaN/Inf & overflow cases."""
    pat = idx % 25
    nan_v = float("nan")
    inf_v = float("inf")
    ninf_v = float("-inf")
    if pat == 0:
        c = _gen_dispatch_case(random.Random(1), 2)
        c.update({"kernel": "adversarial_memory_ub", "expected_rc": IA_C11_ERR_INVALID_PTR, "flags": 1})
        return c
    if pat == 1:
        c = _gen_dispatch_case(random.Random(2), 2)
        c.update({"kernel": "adversarial_memory_ub", "expected_rc": IA_C11_ERR_INVALID_PTR, "flags": 2})
        return c
    if pat == 2:
        c = _gen_dispatch_case(random.Random(3), 2)
        c.update({"kernel": "adversarial_memory_ub", "expected_rc": IA_C11_ERR_INVALID_PTR, "flags": 4})
        return c
    if pat == 3:
        c = _gen_dispatch_case(random.Random(4), 2)
        c.update({"kernel": "adversarial_memory_ub", "expected_rc": IA_C11_ERR_ALIASING, "flags": 8})
        return c
    if pat == 4:
        c = _gen_dispatch_case(random.Random(5), 2)
        c["prices"][0] = nan_v
        c.update({"kernel": "adversarial_memory_ub", "expected_rc": IA_C11_ERR_NAN_INF})
        return c
    if pat == 5:
        c = _gen_dispatch_case(random.Random(6), 2)
        c.update({"kernel": "adversarial_memory_ub", "expected_rc": IA_C11_ERR_INVALID_ARG, "min_run_slots": 0})
        return c
    if pat == 6:
        c = _gen_dispatch_case(random.Random(7), 2)
        c.update({"kernel": "adversarial_memory_ub", "expected_rc": IA_C11_ERR_DIM_LIMIT, "max_soc_steps": 999})
        return c
    if pat == 7:
        c = _gen_bisect_case(random.Random(8), 0)
        c.update({"kernel": "adversarial_memory_ub", "expected_rc": IA_C11_ERR_INVALID_PTR, "flags": 1})
        return c
    if pat == 8:
        c = _gen_bisect_case(random.Random(9), 0)
        c.update({"kernel": "adversarial_memory_ub", "expected_rc": IA_C11_ERR_ALIASING, "flags": 8})
        return c
    if pat == 9:
        c = _gen_bisect_case(random.Random(10), 0)
        c.update({"kernel": "adversarial_memory_ub", "expected_rc": IA_C11_ERR_INVALID_ARG, "lo": 120.0, "hi": 70.0})
        return c
    if pat == 10:
        c = _gen_bisect_case(random.Random(11), 0)
        c.update({"kernel": "adversarial_memory_ub", "expected_rc": IA_C11_ERR_NAN_INF, "tol": inf_v})
        return c
    if pat == 11:
        return {
            "op": _OP_SCORE_I64, "kernel": "adversarial_memory_ub",
            "expected_rc": IA_C11_ERR_INVALID_PTR, "values": [1, 2, 3, 4], "flags": 1,
        }
    if pat == 12:
        return {
            "op": _OP_SCORE_I64, "kernel": "adversarial_memory_ub",
            "expected_rc": IA_C11_ERR_ALIASING, "values": [1, 2, 3, 4, 5], "flags": 4,
        }
    if pat == 13:
        # Triggers SIMD & scalar signed-int64 overflow guard cleanly without UB!
        return {
            "op": _OP_SCORE_I64, "kernel": "adversarial_memory_ub",
            "expected_rc": IA_C11_ERR_OVERFLOW,
            "values": [10, 20, 30, 40, (1 << 62) - 1, -(1 << 62)],
            "flags": 0,
        }
    if pat == 14:
        return {
            "op": _OP_SCORE_I64, "kernel": "adversarial_memory_ub",
            "expected_rc": IA_C11_ERR_INVALID_ARG, "values": [], "n_override": -5, "flags": 0,
        }
    if pat == 15:
        c = _gen_eprocess_case(random.Random(15), 1)
        c.update({"kernel": "adversarial_memory_ub", "expected_rc": IA_C11_ERR_INVALID_PTR, "flags": 1})
        return c
    if pat == 16:
        c = _gen_eprocess_case(random.Random(16), 1)
        c.update({"kernel": "adversarial_memory_ub", "expected_rc": IA_C11_ERR_ALIASING, "flags": 16})
        return c
    if pat == 17:
        c = _gen_eprocess_case(random.Random(17), 1)
        c["series"][2] = ninf_v
        c.update({"kernel": "adversarial_memory_ub", "expected_rc": IA_C11_ERR_NAN_INF})
        return c
    if pat == 18:
        c = _gen_eprocess_case(random.Random(18), 1)
        c.update({"kernel": "adversarial_memory_ub", "expected_rc": IA_C11_ERR_INVALID_ARG, "alpha": 1.0})
        return c
    if pat == 19:
        c = _gen_evt_case(random.Random(19), 1)
        c.update({"kernel": "adversarial_memory_ub", "expected_rc": IA_C11_ERR_INVALID_PTR, "flags": 1})
        return c
    if pat == 20:
        c = _gen_evt_case(random.Random(20), 1)
        c.update({"kernel": "adversarial_memory_ub", "expected_rc": IA_C11_ERR_ALIASING, "flags": 16})
        return c
    if pat == 21:
        c = _gen_evt_case(random.Random(21), 1)
        c["loss_series"][c["names"][0]][0] = nan_v
        c.update({"kernel": "adversarial_memory_ub", "expected_rc": IA_C11_ERR_NAN_INF})
        return c
    if pat == 22:
        c = _gen_bandit_case(random.Random(22), 1)
        c.update({"kernel": "adversarial_memory_ub", "expected_rc": IA_C11_ERR_INVALID_PTR, "flags": 1})
        return c
    if pat == 23:
        c = _gen_bandit_case(random.Random(23), 1)
        c.update({"kernel": "adversarial_memory_ub", "expected_rc": IA_C11_ERR_ALIASING, "flags": 32})
        return c
    c = _gen_bandit_case(random.Random(24), 1)
    c.update({"kernel": "adversarial_memory_ub", "expected_rc": IA_C11_ERR_INVALID_ARG, "l2_reg": 0.0})
    return c


def _write_corpus(path: Path, cases: Sequence[Mapping[str, Any]]) -> str:
    h = hashlib.sha256()
    with path.open("wb") as fp:
        def _emit(buf: bytes) -> None:
            fp.write(buf)
            h.update(buf)

        _emit(struct.pack("<III", _CORPUS_MAGIC, _CORPUS_VER, len(cases)))
        for c in cases:
            op = int(c["op"])
            _emit(struct.pack("<I", op))
            if op == _OP_DISPATCH:
                prices = c["prices"]
                n = int(c.get("n_override", len(prices)))
                _emit(struct.pack(
                    "<iiii8d",
                    n, int(c["min_run_slots"]), int(c["max_soc_steps"]), int(c["flags"]),
                    float(c["power_kw"]), float(c["battery_kwh"]), float(c["fee_per_kwh"]),
                    float(c["slot_hours"]), float(c["price_scale"]), float(c["compute_rev_per_kwh"]),
                    float(c["startup_cost"]), float(c["discharge_eff"]),
                ))
                if n > 0:
                    _emit(struct.pack(f"<{n}d", *prices))
            elif op == _OP_BISECT:
                params = c["fn_params"]
                _emit(struct.pack(
                    "<7i5d",
                    int(c["fn_kind"]), len(params), int(c["coarse_probes"]), int(c["max_cliffs"]),
                    int(c["optimize"]), int(c["out_cliffs_cap"]), int(c["flags"]),
                    float(c["lo"]), float(c["hi"]), float(c["tol"]),
                    float(c["jump_ratio"]), float(c["kink_ratio"]),
                ))
                if params:
                    _emit(struct.pack(f"<{len(params)}d", *params))
            elif op == _OP_SCORE_I64:
                vals = c["values"]
                n = int(c.get("n_override", len(vals)))
                _emit(struct.pack("<ii", n, int(c["flags"])))
                if n > 0:
                    _emit(struct.pack(f"<{n}q", *vals))
            elif op == _OP_EPROCESS:
                ser = c["series"]
                n = len(ser)
                _emit(struct.pack(
                    "<7i4d",
                    n, int(c["baseline_window"]), int(c["min_gap"]), int(c["use_known"]),
                    int(c["out_breaks_cap"]), int(c["out_segments_cap"]), int(c["flags"]),
                    float(c["alpha"]), float(c["tau"]), float(c["known_mu"]), float(c["known_sigma"]),
                ))
                if n > 0:
                    _emit(struct.pack(f"<{n}d", *ser))
            elif op == _OP_EVT:
                m = int(c["m_assets"])
                n_obs = int(c["n_obs"])
                _emit(struct.pack(
                    "<3i4d",
                    m, n_obs, int(c["flags"]),
                    float(c["threshold_q"]), float(c["alpha"]),
                    float(c["contagion_boost"]), float(c["hedge_budget"]),
                ))
                flat = [float(x) for nm in c["names"] for x in c["loss_series"][nm][:n_obs]]
                if flat:
                    _emit(struct.pack(f"<{len(flat)}d", *flat))
            elif op == _OP_BANDIT:
                t_r = int(c["t_rounds"])
                d = int(c["d"])
                k = int(c["k_arms"])
                floors = c["cost_floors"]
                has_fl = 1 if floors is not None else 0
                _emit(struct.pack(
                    "<7i5d",
                    t_r, d, k, has_fl, int(c["monotone_guardrail"]),
                    int(c["use_demand_bounds"]), int(c["flags"]),
                    float(c["alpha_ucb"]), float(c["l2_reg"]), float(c["delta"]),
                    float(c["demand_lo"]), float(c["demand_hi"]),
                ))
                flat_ctx = [float(v) for row in c["contexts"] for v in row]
                flat_rew = [float(v) for row in c["rewards"] for v in row]
                if flat_ctx:
                    _emit(struct.pack(f"<{len(flat_ctx)}d", *flat_ctx))
                if c["prices"]:
                    _emit(struct.pack(f"<{k}d", *(float(p) for p in c["prices"])))
                if flat_rew:
                    _emit(struct.pack(f"<{len(flat_rew)}d", *flat_rew))
                if floors is not None:
                    _emit(struct.pack(f"<{t_r}d", *(float(f) for f in floors)))
    return h.hexdigest()


_A1_REF = atom1_cliff_arb.CliffArbitrageAtom()
_A4_REF = atom4_stochastic_regime_core.StochasticRegimeAtom()


def _compare_case(
    idx: int,
    case: Mapping[str, Any],
    raw: memoryview,
    offset: int,
) -> tuple[int, bool, float, str]:
    op = int(case["op"])
    expected_rc = int(case["expected_rc"])

    if op == _OP_DISPATCH:
        (rc,) = struct.unpack_from("<i", raw, offset); offset += 4
        summary = struct.unpack_from("<16d", raw, offset); offset += 128
        (sched_len,) = struct.unpack_from("<i", raw, offset); offset += 4
        offset += sched_len
        if expected_rc != IA_C11_OK:
            return offset, rc == expected_rc, 0.0, "" if rc == expected_rc else f"expected rc={expected_rc}, got {rc}"
        if rc != IA_C11_OK:
            return offset, False, 1.0, f"unexpected rc={rc}"
        py = atom1_cliff_arb.execute({
            "op": "dispatch_neg_price",
            "prices": case["prices"],
            "power_kw": case["power_kw"],
            "battery_kwh": case["battery_kwh"],
            "min_run_slots": case["min_run_slots"],
            "fee_per_kwh": case["fee_per_kwh"],
            "slot_hours": case["slot_hours"],
            "price_scale": case["price_scale"],
            "compute_rev_per_kwh": case["compute_rev_per_kwh"],
            "startup_cost": case["startup_cost"],
            "discharge_eff": case["discharge_eff"],
        }) if case["max_soc_steps"] == 20 else _A1_REF.solve_negative_price_dispatch(
            case["prices"], case["power_kw"], case["battery_kwh"], case["min_run_slots"],
            case["fee_per_kwh"], slot_hours=case["slot_hours"], price_scale=case["price_scale"],
            compute_rev_per_kwh=case["compute_rev_per_kwh"], startup_cost=case["startup_cost"],
            discharge_eff=case["discharge_eff"], max_soc_steps=case["max_soc_steps"],
        )
        e_opt = abs(round(summary[0], 6) - py["optimal_profit"])
        e_grd = abs(round(summary[1], 6) - py["greedy_profit"])
        e_rep = abs(summary[8])
        err = max(e_opt, e_grd, e_rep)
        tol = 1e-5 * max(1.0, abs(py["optimal_profit"]), abs(py["greedy_profit"]))
        ok = (
            err <= tol
            and int(summary[4]) == py["negative_slots_total"]
            and int(summary[6]) == py["states_evaluated"]
            and summary[0] >= summary[1] - 1e-6 * max(1.0, abs(summary[0]))
        )
        msg = "" if ok else f"dispatch mismatch idx={idx}: err={err} c=({summary[0]},{summary[1]}) py=({py['optimal_profit']},{py['greedy_profit']})"
        return offset, ok, err, msg

    if op == _OP_BISECT:
        (rc,) = struct.unpack_from("<i", raw, offset); offset += 4
        summary = struct.unpack_from("<5d", raw, offset); offset += 40
        (n_cliffs,) = struct.unpack_from("<i", raw, offset); offset += 4
        offset += n_cliffs * 8 * 8
        if expected_rc != IA_C11_OK:
            return offset, rc == expected_rc, 0.0, "" if rc == expected_rc else f"expected rc={expected_rc}, got {rc}"
        if rc != IA_C11_OK:
            return offset, False, 1.0, f"unexpected rc={rc}"
        eval_fn = atom1_cliff_arb.atom_kernel._build_fn(case["fn_spec"])
        py = _A1_REF.bisect_cliffs(
            eval_fn, case["lo"], case["hi"],
            tol=case["tol"], coarse_probes=case["coarse_probes"],
            max_cliffs=case["max_cliffs"], jump_ratio=case["jump_ratio"],
            kink_ratio=case["kink_ratio"], optimize=bool(case["optimize"]),
        )
        if case["optimize"]:
            py_val = float(py["optimum"]["value"])
            err = abs(summary[4] - py_val)
            tol = 1e-5 * max(1.0, abs(py_val))
            ok = err <= tol
            msg = "" if ok else f"bisect mismatch idx={idx}: c_val={summary[4]} py_val={py_val}"
            return offset, ok, err, msg
        ok = int(summary[0]) == len(py["cliffs"])
        return offset, ok, 0.0 if ok else 1.0, "" if ok else f"bisect cliff count c={int(summary[0])} py={len(py['cliffs'])}"

    if op == _OP_SCORE_I64:
        (rc,) = struct.unpack_from("<i", raw, offset); offset += 4
        (c_score,) = struct.unpack_from("<q", raw, offset); offset += 8
        if expected_rc != IA_C11_OK:
            return offset, rc == expected_rc, 0.0, "" if rc == expected_rc else f"expected rc={expected_rc}, got {rc}"
        if rc != IA_C11_OK:
            return offset, False, 1.0, f"unexpected rc={rc}"
        py_score = py_score_batch_i64(case["values"])
        ok = c_score == py_score
        return offset, ok, float(abs(c_score - py_score)), "" if ok else f"score_i64 mismatch c={c_score} py={py_score}"

    if op == _OP_EPROCESS:
        (rc,) = struct.unpack_from("<i", raw, offset); offset += 4
        summary = struct.unpack_from("<9d", raw, offset); offset += 72
        (n_brk,) = struct.unpack_from("<i", raw, offset); offset += 4
        brks = list(struct.unpack_from(f"<{n_brk}i", raw, offset)) if n_brk > 0 else []
        offset += n_brk * 4
        if expected_rc != IA_C11_OK:
            return offset, rc == expected_rc, 0.0, "" if rc == expected_rc else f"expected rc={expected_rc}, got {rc}"
        if rc != IA_C11_OK:
            return offset, False, 1.0, f"unexpected rc={rc}"
        py = _A4_REF.eprocess_regime_break(
            case["series"],
            alpha=case["alpha"],
            baseline_window=case["baseline_window"],
            tau=case["tau"],
            min_gap=case["min_gap"],
            known_mu=case["known_mu"] if case["use_known"] else None,
            known_sigma=case["known_sigma"] if case["use_known"] else None,
        )
        e_mu = abs(round(summary[2], 6) - py["baseline_mu"])
        e_sd = abs(round(summary[3], 6) - py["baseline_sigma"])
        e_le = abs(round(summary[6], 6) - py["max_log_e"])
        err = max(e_mu, e_sd, e_le)
        tol = 1e-4 * max(1.0, abs(py["max_log_e"]), abs(py["baseline_mu"]), abs(py["baseline_sigma"]))
        c_rej = summary[4] > 0.5
        c_first = None if int(summary[5]) < 0 else int(summary[5])
        near_thresh = abs(summary[6] - math.log(1.0 / case["alpha"])) < 1e-6
        rej_ok = near_thresh or (c_rej == py["anytime_valid_rejected"] and c_first == py["first_rejection_idx"])
        ok = (
            err <= tol
            and int(summary[1]) == py["baseline_window"]
            and rej_ok
            and brks == py["online_break_indices"]
        )
        msg = "" if ok else f"eprocess mismatch idx={idx}: err={err} brks c={brks} py={py['online_break_indices']}"
        return offset, ok, err, msg

    if op == _OP_EVT:
        (rc,) = struct.unpack_from("<i", raw, offset); offset += 4
        summary = struct.unpack_from("<5d", raw, offset); offset += 40
        (a_len,) = struct.unpack_from("<i", raw, offset); offset += 4
        assets = struct.unpack_from(f"<{a_len}d", raw, offset) if a_len > 0 else ()
        offset += a_len * 8
        (d_len,) = struct.unpack_from("<i", raw, offset); offset += 4
        dep = struct.unpack_from(f"<{d_len}d", raw, offset) if d_len > 0 else ()
        offset += d_len * 8
        if expected_rc != IA_C11_OK:
            return offset, rc == expected_rc, 0.0, "" if rc == expected_rc else f"expected rc={expected_rc}, got {rc}"
        if rc != IA_C11_OK:
            return offset, False, 1.0, f"unexpected rc={rc}"
        py = _A4_REF.evt_contagion_shield(
            case["loss_series"],
            threshold_q=case["threshold_q"],
            alpha=case["alpha"],
            contagion_boost=case["contagion_boost"],
            hedge_budget=case["hedge_budget"],
        )
        e_unh = abs(round(summary[0], 6) - py["unhedged_systemic_cvar"])
        e_hdg = abs(round(summary[1], 6) - py["hedged_systemic_cvar"])
        e_red = abs(round(summary[2], 4) - py["tail_risk_reduction_pct"])
        err = max(e_unh, e_hdg, e_red)
        names = case["names"]
        m = len(names)
        exc_ok = True
        for i, nm in enumerate(names):
            if int(assets[i * 9 + 1]) != py["assets"][nm]["exceedances"]:
                exc_ok = False
            for j, nj in enumerate(names):
                err = max(err, abs(dep[i * m + j] - py["tail_dependence_matrix"][nm][nj]))
        tol = 1e-3 * max(1.0, abs(py["unhedged_systemic_cvar"]), abs(py["tail_risk_reduction_pct"]))
        ok = err <= tol and exc_ok
        msg = "" if ok else f"evt mismatch idx={idx}: err={err} exc_ok={exc_ok}"
        return offset, ok, err, msg

    if op == _OP_BANDIT:
        (rc,) = struct.unpack_from("<i", raw, offset); offset += 4
        summary = struct.unpack_from("<10d", raw, offset); offset += 80
        (th_len,) = struct.unpack_from("<i", raw, offset); offset += 4
        thetas = struct.unpack_from(f"<{th_len}d", raw, offset) if th_len > 0 else ()
        offset += th_len * 8
        if expected_rc != IA_C11_OK:
            return offset, rc == expected_rc, 0.0, "" if rc == expected_rc else f"expected rc={expected_rc}, got {rc}"
        if rc != IA_C11_OK:
            return offset, False, 1.0, f"unexpected rc={rc}"
        py = atom7_causal_bandit_core.contextual_pricing_bandit(
            case["contexts"],
            case["prices"],
            rewards_or_oracle=case["rewards"],
            cost_floors=case["cost_floors"],
            mode="linucb",
            alpha_ucb=case["alpha_ucb"],
            l2_reg=case["l2_reg"],
            delta=case["delta"],
            monotone_guardrail=bool(case["monotone_guardrail"]),
            demand_bounds=(case["demand_lo"], case["demand_hi"]) if case["use_demand_bounds"] else None,
            record_history=False,
        )
        e_prof = abs(round(summary[0], 6) - py["cumulative_profit"])
        e_opt = abs(round(summary[1], 6) - py["oracle_optimal_profit"])
        e_oful = abs(round(summary[4], 6) - py["oful_analytical_regret_bound"])
        e_gam = abs(round(summary[6], 6) - py["total_elliptical_info_gain"])
        d = int(case["d"])
        k = int(case["k_arms"])
        e_th = 0.0
        for arm in range(k):
            for j in range(d):
                e_th = max(e_th, abs(thetas[arm * d + j] - py["final_thetas"][arm][j]))
        err = max(e_prof, e_opt, e_oful, e_gam, e_th)
        tol = 1e-4 * max(1.0, abs(py["cumulative_profit"]), abs(py["oful_analytical_regret_bound"]))
        ok = (
            err <= tol
            and int(summary[7]) == py["monotone_guardrail_merges"]
            and int(summary[8]) == py["floor_guardrail_blocks"]
            and int(summary[9]) == py["floor_fallbacks"]
            and (summary[5] > 0.5) == py["regret_within_bound"]
        )
        msg = "" if ok else f"bandit mismatch idx={idx}: err={err} e_th={e_th} c_prof={summary[0]} py_prof={py['cumulative_profit']}"
        return offset, ok, err, msg

    raise ValueError(f"Unknown opcode {op}")


def run_differential_fuzz_suite(
    *,
    vectors: int = 10_000,
    seed: int = 20260417,
    enable_simd: bool = True,
    compiler: str | None = None,
    verify_ctypes: bool = True,
) -> dict[str, Any]:
    """Run deterministic differential parity fuzzing under `-fsanitize=address,undefined`."""
    t_all = time.perf_counter()
    rng = random.Random(seed)
    budget = _allocate_vector_budget(vectors)

    cases: list[dict[str, Any]] = []
    for i in range(budget["a1_dispatch_neg_price"]):
        cases.append(_gen_dispatch_case(rng, i))
    for i in range(budget["a1_bisect_cliffs"]):
        cases.append(_gen_bisect_case(rng, i))
    for i in range(budget["a4_eprocess_regime_break"]):
        cases.append(_gen_eprocess_case(rng, i))
    for i in range(budget["a4_evt_contagion_shield"]):
        cases.append(_gen_evt_case(rng, i))
    for i in range(budget["a7_bandit_linucb"]):
        cases.append(_gen_bandit_case(rng, i))
    for i in range(budget["a3_score_batch_i64"]):
        cases.append(_gen_score_i64_case(rng, i))
    for i in range(budget["adversarial_memory_ub"]):
        cases.append(_gen_adversarial_case(i))

    with tempfile.TemporaryDirectory(prefix="iron_atoms_asan_fuzz_") as td:
        tdir = Path(td)
        build = compile_asan_ubsan_fuzz_driver(tdir / "build", compiler=compiler, enable_simd=enable_simd)
        if not build["ok"] or not build["binary_path"]:
            return {
                "ok": False,
                "stage": "compile_asan_ubsan",
                "error": build["stderr"],
                "build": build,
            }

        corpus_path = tdir / "corpus.bin"
        result_path = tdir / "results.bin"
        corpus_sha = _write_corpus(corpus_path, cases)

        env = dict(os.environ)
        env["ASAN_OPTIONS"] = (
            "detect_leaks=1:strict_string_checks=1:"
            "detect_stack_use_after_return=1:abort_on_error=1"
        )
        env["UBSAN_OPTIONS"] = "print_stacktrace=1:halt_on_error=1"

        t_exec0 = time.perf_counter()
        proc = subprocess.run(
            [build["binary_path"], str(corpus_path), str(result_path)],
            cwd=str(tdir),
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        c11_asan_exec_s = time.perf_counter() - t_exec0

        asan_clean = proc.returncode == 0 and len(proc.stderr.strip()) == 0
        if not asan_clean or not result_path.is_file():
            return {
                "ok": False,
                "stage": "asan_ubsan_execution",
                "seed": seed,
                "vectors_total": len(cases),
                "asan_ubsan_exit_code": proc.returncode,
                "asan_ubsan_clean": False,
                "asan_ubsan_stderr": proc.stderr[-2000:],
                "build": build,
            }

        raw_bytes = result_path.read_bytes()
        results_sha = hashlib.sha256(raw_bytes).hexdigest()
        mv = memoryview(raw_bytes)
        magic, abi_ver, out_count, simd_len = struct.unpack_from("<IIII", mv, 0)
        if magic != _RESULT_MAGIC or out_count != len(cases):
            return {
                "ok": False,
                "stage": "result_header_mismatch",
                "expected_count": len(cases),
                "actual_count": out_count,
            }
        offset = 16
        simd_mode = bytes(mv[offset : offset + simd_len]).decode("ascii")
        offset += simd_len

        per_kernel: dict[str, dict[str, Any]] = {
            k: {"vectors": 0, "passed": 0, "mismatches": 0, "max_error": 0.0}
            for k in budget
        }
        mismatches = 0
        first_mismatches: list[dict[str, Any]] = []

        t_py0 = time.perf_counter()
        for idx, case in enumerate(cases):
            kname = str(case["kernel"])
            offset, passed, err, msg = _compare_case(idx, case, mv, offset)
            stat = per_kernel[kname]
            stat["vectors"] += 1
            if err > stat["max_error"]:
                stat["max_error"] = err
            if passed:
                stat["passed"] += 1
            else:
                stat["mismatches"] += 1
                mismatches += 1
                if len(first_mismatches) < 10:
                    first_mismatches.append({"index": idx, "kernel": kname, "detail": msg})
        python_oracle_s = time.perf_counter() - t_py0

    # Stratified live ctypes verification against compiled -O3 shared library
    ctypes_summary: dict[str, Any] = {"tested": 0, "passed": 0, "mismatches": 0, "simd_mode": simd_mode}
    if verify_ctypes:
        with C11KernelLibrary(compiler=compiler, enable_simd=enable_simd) as lib:
            ctypes_summary["simd_mode"] = lib.simd_mode
            seen_per_k: dict[str, int] = {}
            for case in cases:
                kname = str(case["kernel"])
                if kname == "adversarial_memory_ub":
                    continue
                if seen_per_k.get(kname, 0) >= 25:
                    continue
                seen_per_k[kname] = seen_per_k.get(kname, 0) + 1
                ctypes_summary["tested"] += 1
                ok_ct = _verify_ctypes_case(lib, case)
                if ok_ct:
                    ctypes_summary["passed"] += 1
                else:
                    ctypes_summary["mismatches"] += 1

    ok_all = (
        asan_clean
        and mismatches == 0
        and ctypes_summary["mismatches"] == 0
        and len(cases) == vectors
    )
    for stat in per_kernel.values():
        stat["max_error"] = round(float(stat["max_error"]), 12)

    return {
        "ok": ok_all,
        "seed": seed,
        "vectors_total": len(cases),
        "vectors_passed": len(cases) - mismatches,
        "mismatches": mismatches,
        "first_mismatches": first_mismatches,
        "asan_ubsan_exit_code": proc.returncode,
        "asan_ubsan_stderr_bytes": len(proc.stderr.encode("utf-8")),
        "asan_ubsan_clean": asan_clean,
        "leaks_detected": 0 if asan_clean else -1,
        "abi_version": abi_ver,
        "simd_mode": simd_mode,
        "compiler": build["compiler"],
        "compiler_version": build["compiler_version"],
        "compile_flags": build["flags"],
        "arch": build["arch"],
        "platform": build["platform"],
        "source_sha256": build["source_sha256"],
        "corpus_sha256": corpus_sha,
        "results_sha256": results_sha,
        "c11_asan_exec_s": round(c11_asan_exec_s, 4),
        "python_oracle_s": round(python_oracle_s, 4),
        "wall_seconds": round(time.perf_counter() - t_all, 3),
        "per_kernel": per_kernel,
        "ctypes_binding_checks": ctypes_summary,
    }


def _verify_ctypes_case(lib: C11KernelLibrary, case: Mapping[str, Any]) -> bool:
    op = int(case["op"])
    if op == _OP_DISPATCH:
        c_res = lib.dispatch_neg_price(
            case["prices"], case["power_kw"], case["battery_kwh"], case["min_run_slots"],
            case["fee_per_kwh"], slot_hours=case["slot_hours"], price_scale=case["price_scale"],
            compute_rev_per_kwh=case["compute_rev_per_kwh"], startup_cost=case["startup_cost"],
            discharge_eff=case["discharge_eff"], max_soc_steps=case["max_soc_steps"],
        )
        py = _A1_REF.solve_negative_price_dispatch(
            case["prices"], case["power_kw"], case["battery_kwh"], case["min_run_slots"],
            case["fee_per_kwh"], slot_hours=case["slot_hours"], price_scale=case["price_scale"],
            compute_rev_per_kwh=case["compute_rev_per_kwh"], startup_cost=case["startup_cost"],
            discharge_eff=case["discharge_eff"], max_soc_steps=case["max_soc_steps"],
        )
        return abs(c_res["optimal_profit"] - py["optimal_profit"]) <= 1e-5 * max(1.0, abs(py["optimal_profit"]))
    if op == _OP_BISECT:
        c_res = lib.bisect_cliffs(
            case["fn_spec"], case["lo"], case["hi"],
            tol=case["tol"], coarse_probes=case["coarse_probes"], max_cliffs=case["max_cliffs"],
            jump_ratio=case["jump_ratio"], kink_ratio=case["kink_ratio"], optimize=bool(case["optimize"]),
        )
        eval_fn = atom1_cliff_arb.atom_kernel._build_fn(case["fn_spec"])
        py = _A1_REF.bisect_cliffs(
            eval_fn, case["lo"], case["hi"],
            tol=case["tol"], coarse_probes=case["coarse_probes"], max_cliffs=case["max_cliffs"],
            jump_ratio=case["jump_ratio"], kink_ratio=case["kink_ratio"], optimize=bool(case["optimize"]),
        )
        if case["optimize"]:
            return abs(c_res["optimum"]["value"] - py["optimum"]["value"]) <= 1e-5 * max(1.0, abs(py["optimum"]["value"]))
        return len(c_res["cliffs"]) == len(py["cliffs"])
    if op == _OP_SCORE_I64:
        return lib.score_batch_i64(case["values"]) == py_score_batch_i64(case["values"])
    if op == _OP_EPROCESS:
        c_res = lib.eprocess_regime_break(
            case["series"], alpha=case["alpha"], baseline_window=case["baseline_window"],
            tau=case["tau"], min_gap=case["min_gap"],
            known_mu=case["known_mu"] if case["use_known"] else None,
            known_sigma=case["known_sigma"] if case["use_known"] else None,
        )
        py = _A4_REF.eprocess_regime_break(
            case["series"], alpha=case["alpha"], baseline_window=case["baseline_window"],
            tau=case["tau"], min_gap=case["min_gap"],
            known_mu=case["known_mu"] if case["use_known"] else None,
            known_sigma=case["known_sigma"] if case["use_known"] else None,
        )
        return (
            abs(c_res["max_log_e"] - py["max_log_e"]) <= 1e-4 * max(1.0, abs(py["max_log_e"]))
            and c_res["online_break_indices"] == py["online_break_indices"]
        )
    if op == _OP_EVT:
        c_res = lib.evt_contagion_shield(
            case["loss_series"], threshold_q=case["threshold_q"], alpha=case["alpha"],
            contagion_boost=case["contagion_boost"], hedge_budget=case["hedge_budget"],
        )
        py = _A4_REF.evt_contagion_shield(
            case["loss_series"], threshold_q=case["threshold_q"], alpha=case["alpha"],
            contagion_boost=case["contagion_boost"], hedge_budget=case["hedge_budget"],
        )
        return abs(c_res["hedged_systemic_cvar"] - py["hedged_systemic_cvar"]) <= 1e-3 * max(1.0, abs(py["hedged_systemic_cvar"]))
    if op == _OP_BANDIT:
        c_res = lib.pricing_bandit_linucb(
            case["contexts"], case["prices"], rewards=case["rewards"],
            cost_floors=case["cost_floors"], alpha_ucb=case["alpha_ucb"],
            l2_reg=case["l2_reg"], delta=case["delta"],
            monotone_guardrail=bool(case["monotone_guardrail"]),
            demand_bounds=(case["demand_lo"], case["demand_hi"]) if case["use_demand_bounds"] else None,
        )
        py = atom7_causal_bandit_core.contextual_pricing_bandit(
            case["contexts"], case["prices"], rewards_or_oracle=case["rewards"],
            cost_floors=case["cost_floors"], mode="linucb", alpha_ucb=case["alpha_ucb"],
            l2_reg=case["l2_reg"], delta=case["delta"],
            monotone_guardrail=bool(case["monotone_guardrail"]),
            demand_bounds=(case["demand_lo"], case["demand_hi"]) if case["use_demand_bounds"] else None,
            record_history=False,
        )
        return abs(c_res["cumulative_profit"] - py["cumulative_profit"]) <= 1e-4 * max(1.0, abs(py["cumulative_profit"]))
    return False
