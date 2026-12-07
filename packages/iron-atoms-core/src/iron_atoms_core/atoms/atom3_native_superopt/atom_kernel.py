"""Atom 3 — 1mm Shared Core: Native Superoptimizer (`NativeSuperoptAtom`).

Universal zero-copy CPython C-API (`#include <Python.h>`) & Rust `cdylib` builder,
differential equivalence oracle, and Darwinian species racer supporting local
ARM64/x86_64 execution and optional pluggable cloud sandbox dispatch.
"""

from __future__ import annotations

import importlib.util
import json
import os
import platform
import shutil
import subprocess
import sys
import sysconfig
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from ...abi import (
    ABI_VERSION,
    KernelManifest,
    audit_hot_path_ast,
    compute_bundle_sha256,
    evaluate_guillotine,
    validate_kernel_bundle,
)

DEFAULT_CLOUD_SNAPSHOT = "standard-linux-fullstack"

_ORACLE_DRIVER_PY = (
    "import importlib.util, json, sys\n"
    "from pathlib import Path\n"
    "td = Path(sys.argv[1])\n"
    "def _ld(n, p):\n"
    "    s = importlib.util.spec_from_file_location(n, str(p))\n"
    "    m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m\n"
    "k, o = _ld('cand_k', td / 'live_kernel.py'), _ld('orc_m', td / 'oracle_replay.py')\n"
    "print(json.dumps(o.verify(k.execute), ensure_ascii=False))\n"
)


def _run_cmd(
    cmd: Sequence[str],
    *,
    cwd: Optional[Path] = None,
    env: Optional[Mapping[str, str]] = None,
    timeout: float = 45.0,
) -> Tuple[int, str, str, float]:
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            list(cmd),
            cwd=str(cwd) if cwd else None,
            env=dict(env) if env is not None else None,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        return proc.returncode, proc.stdout or "", proc.stderr or "", time.perf_counter() - t0
    except subprocess.TimeoutExpired as exc:
        err = exc.stderr.decode("utf-8", errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
        return 124, "", f"TIMEOUT({timeout}s): {err}", time.perf_counter() - t0
    except FileNotFoundError as exc:
        return 127, "", f"MISSING_BINARY: {exc}", time.perf_counter() - t0


def _pareto_frontier(survivors: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    frontier: List[Dict[str, Any]] = []
    for c in survivors:
        cr, cl = float(c.get("ratio_vs_sota", 0.0)), int(c.get("hot_path_loc", 9999))
        dom = any(
            o["species_id"] != c["species_id"]
            and float(o.get("ratio_vs_sota", 0.0)) >= cr
            and int(o.get("hot_path_loc", 9999)) <= cl
            and (float(o.get("ratio_vs_sota", 0.0)) > cr or int(o.get("hot_path_loc", 9999)) < cl)
            for o in survivors
        )
        if not dom:
            frontier.append({k: v for k, v in c.items() if not k.startswith("_")})
    frontier.sort(key=lambda x: (-float(x.get("ratio_vs_sota", 0.0)), int(x.get("hot_path_loc", 9999))))
    return frontier


class NativeSuperoptAtom:
    """Universal 1mm zero-copy CPython C-API / Rust native builder, oracle & species racer."""

    def __init__(self, *, snapshot: str = DEFAULT_CLOUD_SNAPSHOT) -> None:
        self.snapshot = snapshot

    def _build_receipt(
        self, kind: str, name: str, src: Path, lib: Path, compiler: str, cmd: Sequence[str], cwd: Path, timeout: float
    ) -> Dict[str, Any]:
        rc, out, err, dt = _run_cmd(cmd, cwd=cwd, timeout=timeout)
        ok = rc == 0 and lib.is_file()
        return {
            "ok": ok, "kind": kind, "name": name, "lib_path": str(lib) if ok else None,
            "source_path": str(src), "compiler": compiler, "platform": sys.platform,
            "arch": platform.machine(), "build_s": round(dt, 4), "stderr": (err or out)[:600],
        }

    def compile_cpython_ext(
        self, name: str, c_source: str, out_dir: Path | str, extra_flags: Optional[Sequence[str]] = None, *, timeout: float = 45.0
    ) -> Dict[str, Any]:
        """Build a zero-copy CPython C-API `.so` extension using sysconfig include & EXT_SUFFIX."""
        dest = Path(out_dir)
        dest.mkdir(parents=True, exist_ok=True)
        c_path = dest / f"{name}.c"
        c_path.write_text(c_source, encoding="utf-8")
        out_lib = dest / f"{name}{sysconfig.get_config_var('EXT_SUFFIX') or '.so'}"
        compiler = shutil.which("clang") or shutil.which("gcc") or "cc"
        cmd = [compiler, "-O3", "-shared", "-fPIC", f"-I{sysconfig.get_path('include')}"]
        if sys.platform == "darwin":
            cmd.extend(["-undefined", "dynamic_lookup"])
        cmd.extend([*[str(f) for f in (extra_flags or [])], str(c_path), "-o", str(out_lib)])
        if sys.platform != "darwin":
            cmd.append("-lm")
        return self._build_receipt("c_cpython_ext", name, c_path, out_lib, compiler, cmd, dest, timeout)

    def compile_c_ctypes(
        self, name: str, c_source: str, out_dir: Path | str, extra_flags: Optional[Sequence[str]] = None, *, timeout: float = 45.0
    ) -> Dict[str, Any]:
        """Build a shared C library loadable via `ctypes.CDLL`."""
        dest = Path(out_dir)
        dest.mkdir(parents=True, exist_ok=True)
        c_path = dest / f"{name}.c"
        c_path.write_text(c_source, encoding="utf-8")
        out_lib = dest / f"lib{name}{'.dylib' if sys.platform == 'darwin' else '.so'}"
        compiler = shutil.which("clang") or shutil.which("gcc") or "cc"
        cmd = [compiler, "-O3", "-shared", "-fPIC", *[str(f) for f in (extra_flags or [])], str(c_path), "-o", str(out_lib)]
        if sys.platform != "darwin":
            cmd.append("-lm")
        return self._build_receipt("c_ctypes", name, c_path, out_lib, compiler, cmd, dest, timeout)

    def compile_rust_cdylib(
        self, name: str, rust_source: str, out_dir: Path | str, extra_flags: Optional[Sequence[str]] = None, *, timeout: float = 60.0
    ) -> Dict[str, Any]:
        """Build a Rust `cdylib` shared library using `rustc -O --crate-type=cdylib`."""
        dest = Path(out_dir)
        dest.mkdir(parents=True, exist_ok=True)
        rs_path = dest / f"{name}.rs"
        rs_path.write_text(rust_source, encoding="utf-8")
        out_lib = dest / f"lib{name}{'.dylib' if sys.platform == 'darwin' else '.so'}"
        rustc = shutil.which("rustc") or "rustc"
        cmd = [rustc, "-O", "--crate-type=cdylib", *[str(f) for f in (extra_flags or [])], str(rs_path), "-o", str(out_lib)]
        return self._build_receipt("rust_cdylib", name, rs_path, out_lib, rustc, cmd, dest, timeout)

    @staticmethod
    def load_cpython_ext(name: str, lib_path: Path | str) -> Any:
        """Load a compiled CPython C-API extension `.so` into the current interpreter."""
        spec = importlib.util.spec_from_file_location(name, str(lib_path))
        if spec is None or spec.loader is None:
            raise RuntimeError(f"Cannot load CPython extension spec from {lib_path}")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    @staticmethod
    def verify_equivalence(
        candidate_fn: Callable[[Any], Any], reference_fn: Callable[[Any], Any], cases: Sequence[Any], *, eq_fn: Optional[Callable[[Any, Any], bool]] = None
    ) -> Dict[str, Any]:
        """Differential equivalence oracle enforcing 0 divergence across randomized + edge cases."""
        cmp_fn = eq_fn or (lambda a, b: a == b)
        divs, first_bad = 0, None
        for idx, case in enumerate(cases):
            ref_out, cand_out = reference_fn(case), candidate_fn(case)
            if not cmp_fn(ref_out, cand_out):
                divs += 1
                if first_bad is None:
                    first_bad = {"case_index": idx, "reference": repr(ref_out)[:220], "candidate": repr(cand_out)[:220]}
        total = len(cases)
        return {
            "equivalence_passed": divs == 0 and total > 0, "cases_tested": total, "divergences": divs,
            "measured_error": float(divs) / float(max(1, total)), "max_allowed_error": 0.0, "first_mismatch": first_bad,
        }

    def _measure_baseline_live(self, baseline: Mapping[str, Any], timeout: float) -> Dict[str, Any]:
        info = dict(baseline)
        code = str(baseline.get("code") or "").strip()
        if code:
            with tempfile.TemporaryDirectory(prefix="atom3_base_") as td:
                p = Path(td) / "baseline.py"
                p.write_text(code, encoding="utf-8")
                rc, out, _err, _dt = _run_cmd([sys.executable, str(p)], cwd=Path(td), timeout=timeout)
                if rc == 0:
                    lines = [ln for ln in out.splitlines() if ln.strip()]
                    if lines:
                        parsed = json.loads(lines[-1])
                        if isinstance(parsed, dict) and "baseline_latency_ms" in parsed:
                            info["measured_latency_ms"] = float(parsed["baseline_latency_ms"])
                            info["baseline_extra"] = parsed
        info.setdefault("measured_latency_ms", float(baseline.get("reference_latency_ms", 0.0) or 0.0))
        return info

    def _eval_species(self, species: Mapping[str, Any], oracle_code: str, base_info: Mapping[str, Any], timeout: float) -> Dict[str, Any]:
        sid, lang = str(species.get("species_id") or "unknown"), str(species.get("lang") or "python")
        arch, pdo = str(species.get("arch_family") or "unspecified"), str(species.get("pdo_tag") or "PDO-02")
        td = Path(tempfile.mkdtemp(prefix=f"atom3_sp_{sid}_"))
        def _dead(stage: str, err: str, loc: int = 0) -> Dict[str, Any]:
            return {"species_id": sid, "arch_family": arch, "pdo_tag": pdo, "lang": lang, "alive": False, "crowned": False, "kill_stage": stage, "error": err[:400], "hot_path_loc": loc, "ratio_vs_sota": 0.0, "_work_dir": str(td)}
        try:
            kpath = td / "live_kernel.py"
            kpath.write_text(str(species.get("live_kernel_py") or ""), encoding="utf-8")
            ast_rep = audit_hot_path_ast(kpath)
            if not ast_rep["passed"]:
                return _dead("ast_audit", "; ".join(ast_rep["violations"]), ast_rep["loc"])
            src, flags = str(species.get("native_source") or ""), [str(f) for f in (species.get("build_flags") or [])]
            ext_name = str(species.get("ext_name") or "omega_cext")
            build: Dict[str, Any] = {"ok": True, "lib_path": None, "build_s": 0.0, "stderr": ""}
            if src.strip() and lang == "c_cpython_ext":
                build = self.compile_cpython_ext(ext_name, src, td / "native", flags, timeout=timeout)
            elif src.strip() and lang == "c_ctypes":
                build = self.compile_c_ctypes("kernel", src, td / "native", flags, timeout=timeout)
            elif src.strip() and lang == "rust_cdylib":
                build = self.compile_rust_cdylib("kernel", src, td / "native", flags, timeout=timeout)
            if not build["ok"]:
                return _dead("compile", str(build["stderr"]), ast_rep["loc"])
            (td / "oracle_replay.py").write_text(oracle_code, encoding="utf-8")
            drv = td / "_run_oracle.py"
            drv.write_text(_ORACLE_DRIVER_PY, encoding="utf-8")
            env = dict(os.environ)
            if build.get("lib_path"):
                env["OMEGA_NATIVE_LIB"] = str(build["lib_path"])
            env["OMEGA_BASELINE_MS"] = str(base_info.get("measured_latency_ms", 0.0))
            rc, out, err, dt = _run_cmd([sys.executable, str(drv), str(td)], cwd=td, env=env, timeout=timeout)
            if rc != 0:
                return _dead("oracle_runtime", err or out, ast_rep["loc"])
            ores = json.loads([ln for ln in out.splitlines() if ln.strip()][-1])
            cand_ms = float(ores.get("candidate_latency_ms", 0.0) or 0.0)
            base_ms = float(ores.get("baseline_latency_ms") or base_info.get("measured_latency_ms") or 0.0)
            ratio = float(ores.get("measured_ratio_vs_sota") or (base_ms / cand_ms if cand_ms > 0 and base_ms > 0 else 0.0))
            sb = {
                "baseline_class": base_info.get("baseline_class", "global_sota"),
                "global_sota_baseline": base_info.get("description", ""),
                "measured_ratio_vs_sota": round(ratio, 4),
                "equivalence_passed": bool(ores.get("equivalence_passed", False)),
                "equivalence_metric": str(ores.get("equivalence_metric", "bit_exact")),
                "measured_error": float(ores.get("measured_error", 0.0) or 0.0),
                "max_allowed_error": float(ores.get("max_allowed_error", 0.0) or 0.0),
                "omega_axes_count": int(ores.get("omega_axes_count", 5) or 5),
                "global_sota_rigor": float(ores.get("global_sota_rigor", 9.5) or 9.5),
                "diamond_hardness": float(ores.get("diamond_hardness", 9.5) or 9.5),
                "self_bootstrap_multiplier": float(ores.get("self_bootstrap_multiplier", 1.5) or 1.5),
                "candidate_latency_ms": round(cand_ms, 6), "baseline_latency_ms": round(base_ms, 6),
            }
            guil = evaluate_guillotine(sb)
            killed = guil["verdict"] in {"KILLED_STRAWMAN_BASELINE", "KILLED_EQUIVALENCE_VIOLATION"}
            return {
                "species_id": sid, "arch_family": arch, "pdo_tag": pdo, "lang": lang, "alive": not killed,
                "crowned": bool(guil["crowned"]), "kill_stage": "guillotine" if killed else None,
                "verdict": guil["verdict"], "ratio_vs_sota": round(ratio, 4), "omega_score": guil["omega_score"],
                "candidate_latency_ms": round(cand_ms, 6), "baseline_latency_ms": round(base_ms, 6),
                "hot_path_loc": ast_rep["loc"], "build_s": build["build_s"], "eval_s": round(dt, 4),
                "scoreboard": sb, "guillotine": guil, "oracle_extra": ores.get("extra", {}),
                "error": "; ".join(guil.get("reasons") or []) if not guil["crowned"] else "", "_work_dir": str(td),
            }
        except Exception as exc:
            return _dead("exception", str(exc))

    def _materialize_bundle(
        self, winner: Mapping[str, Any], out_dir: Path, wish_id: str, mold_id: str, gen: int, meta: Mapping[str, Any], counts: Tuple[int, int]
    ) -> Tuple[str, Dict[str, Any], Dict[str, Any]]:
        bdir = out_dir / wish_id
        if bdir.exists():
            shutil.rmtree(bdir)
        bdir.mkdir(parents=True, exist_ok=True)
        src = Path(winner["_work_dir"])
        for fn in ("live_kernel.py", "oracle_replay.py"):
            if (src / fn).is_file():
                shutil.copy2(src / fn, bdir / fn)
        if (src / "native").is_dir():
            shutil.copytree(src / "native", bdir / "native")
        sb_out = {**winner["scoreboard"], "wish_id": wish_id, "mold_id": mold_id, "generation": gen, "winning_species_id": winner["species_id"], "arch_family": winner["arch_family"], "pdo_tag": winner["pdo_tag"], "guillotine_verdict": winner["verdict"], "omega_score": winner["omega_score"], "species_evaluated": counts[0], "species_survived": counts[1]}
        (bdir / "SOTA_SCOREBOARD.json").write_text(json.dumps(sb_out, indent=2, ensure_ascii=False), encoding="utf-8")
        privacy = str(meta.get("privacy_class", "PUBLIC_OPEN_SOURCE"))
        manifest = KernelManifest(
            abi_version=ABI_VERSION, wish_id=wish_id, mold_id=mold_id, track=str(meta.get("track", "recursive_bootstrap")),
            privacy_class=privacy, is_public=0 if privacy == "RESTRICTED_INTERNAL" else int(meta.get("is_public", 1)),
            target_organ_slot=str(meta.get("target_organ_slot", "slot_03_native_superopt")),
            truth_tier=str(meta.get("truth_tier", "T1_REPLAY_VERIFIED")), hot_path_loc=int(winner["hot_path_loc"]),
            runtime_deps=("stdlib", "native") if (bdir / "native").is_dir() else ("stdlib",),
            receipt_sha256=compute_bundle_sha256(bdir), codename=str(meta.get("codename", wish_id)), generation=gen,
        )
        (bdir / "kernel_manifest.json").write_text(json.dumps(manifest.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
        return str(bdir), sb_out, validate_kernel_bundle(bdir)

    def race_species_local_or_cloud(
        self, batch_dict: Mapping[str, Any], use_cloud: bool = False, *, output_dir: Optional[Path | str] = None, per_species_timeout: float = 45.0, job_meta: Optional[Mapping[str, Any]] = None, cloud_executor: Optional[Any] = None
    ) -> Dict[str, Any]:
        """Race candidate C-API/Rust/Python species locally or via a pluggable cloud executor."""
        if use_cloud:
            if cloud_executor is None:
                raise ValueError("cloud_executor must be supplied when use_cloud=True")
            res = cloud_executor.run_colosseum(
                batch_dict, output_dir=Path(output_dir) if output_dir else None, per_species_timeout=per_species_timeout, job_meta=job_meta
            )
            sm = res.get("summary") or {}
            return {
                "ok": bool(res.get("ok")), "mode": "pluggable_cloud", "snapshot": self.snapshot, "wish_id": batch_dict.get("wish_id", ""),
                "ratio_vs_sota": float(sm.get("best_ratio_vs_sota", 0.0) or 0.0), "pareto_frontier": list(sm.get("pareto_top_k") or []),
                "crowned": bool(sm.get("crowned", False)), "best_verdict": sm.get("best_verdict", "CLOUD_ERROR"),
                "omega_score": float(sm.get("best_omega_score", 0.0) or 0.0), "materialized_bundle": sm.get("materialized_bundle"), "cloud_receipt": res,
            }
        t0, wish_id = time.perf_counter(), str(batch_dict["wish_id"])
        mold_id, gen = str(batch_dict.get("mold_id", "mold_c_darwinian_colosseum")), int(batch_dict.get("generation", 1))
        oracle_code = str(batch_dict["oracle_code"])
        base_info = self._measure_baseline_live(batch_dict.get("sota_baseline") or {}, per_species_timeout)
        results: List[Dict[str, Any]] = []
        try:
            for sp in batch_dict.get("species") or []:
                results.append(self._eval_species(sp, oracle_code, base_info, per_species_timeout))
            survivors = [r for r in results if r.get("alive")]
            frontier = _pareto_frontier(survivors)
            winner = max(survivors, key=lambda r: (float(r["ratio_vs_sota"]), -int(r["hot_path_loc"]))) if survivors else None
            mat_bundle, bval, sb_out = None, None, (dict(winner["scoreboard"]) if winner else {})
            if winner is not None:
                sb_out.update({"wish_id": wish_id, "mold_id": mold_id, "generation": gen, "winning_species_id": winner["species_id"], "arch_family": winner["arch_family"], "guillotine_verdict": winner["verdict"], "omega_score": winner["omega_score"]})
                if output_dir is not None:
                    mat_bundle, sb_out, bval = self._materialize_bundle(winner, Path(output_dir), wish_id, mold_id, gen, job_meta or {}, (len(results), len(survivors)))
            return {
                "ok": winner is not None, "mode": f"local_{sys.platform}_{platform.machine()}", "wish_id": wish_id, "mold_id": mold_id,
                "generation": gen, "wall_seconds": round(time.perf_counter() - t0, 3), "species_total": len(results),
                "species_survived": len(survivors), "species_killed": len(results) - len(survivors),
                "crowned": bool(winner and winner.get("crowned")), "best_verdict": winner["verdict"] if winner else "ALL_SPECIES_KILLED",
                "ratio_vs_sota": winner["ratio_vs_sota"] if winner else 0.0, "omega_score": winner["omega_score"] if winner else 0.0,
                "baseline_latency_ms": winner["baseline_latency_ms"] if winner else base_info.get("measured_latency_ms", 0.0),
                "candidate_latency_ms": winner["candidate_latency_ms"] if winner else 0.0, "pareto_frontier": frontier, "scoreboard": sb_out,
                "winner": {k: v for k, v in winner.items() if not k.startswith("_")} if winner else None,
                "species_results": [{k: v for k, v in r.items() if not k.startswith("_")} for r in results],
                "materialized_bundle": mat_bundle, "bundle_validation": bval,
            }
        finally:
            for r in results:
                wd = r.pop("_work_dir", None)
                if wd:
                    shutil.rmtree(wd, ignore_errors=True)


_DEFAULT_ATOM = NativeSuperoptAtom()


def compile_cpython_ext(name: str, c_source: str, out_dir: Path | str, extra_flags: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    return _DEFAULT_ATOM.compile_cpython_ext(name, c_source, out_dir, extra_flags)


def compile_c_ctypes(name: str, c_source: str, out_dir: Path | str, extra_flags: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    return _DEFAULT_ATOM.compile_c_ctypes(name, c_source, out_dir, extra_flags)


def compile_rust_cdylib(name: str, rust_source: str, out_dir: Path | str, extra_flags: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    return _DEFAULT_ATOM.compile_rust_cdylib(name, rust_source, out_dir, extra_flags)


def race_species_local_or_cloud(
    batch_dict: Mapping[str, Any], use_cloud: bool = False, *, output_dir: Optional[Path | str] = None, per_species_timeout: float = 45.0, job_meta: Optional[Mapping[str, Any]] = None, cloud_executor: Optional[Any] = None
) -> Dict[str, Any]:
    return _DEFAULT_ATOM.race_species_local_or_cloud(batch_dict, use_cloud=use_cloud, output_dir=output_dir, per_species_timeout=per_species_timeout, job_meta=job_meta, cloud_executor=cloud_executor)


def execute(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Unified Kernel ABI entrypoint for Atom 3 (`atom3_native_superopt`)."""
    action = str(payload.get("action") or ("race" if "batch" in payload or "species" in payload else "capabilities"))
    atom = NativeSuperoptAtom(snapshot=str(payload.get("snapshot") or DEFAULT_CLOUD_SNAPSHOT))
    if action == "compile_cpython_ext":
        return atom.compile_cpython_ext(str(payload["name"]), str(payload["c_source"]), payload["out_dir"], payload.get("extra_flags"))
    if action == "compile_rust_cdylib":
        return atom.compile_rust_cdylib(str(payload["name"]), str(payload["rust_source"]), payload["out_dir"], payload.get("extra_flags"))
    if action == "compile_c_ctypes":
        return atom.compile_c_ctypes(str(payload["name"]), str(payload["c_source"]), payload["out_dir"], payload.get("extra_flags"))
    if action == "race":
        batch = payload["batch"] if "batch" in payload else payload
        return atom.race_species_local_or_cloud(
            batch, use_cloud=bool(payload.get("use_cloud", False)), cloud_executor=payload.get("cloud_executor"), output_dir=payload.get("output_dir"),
            per_species_timeout=float(payload.get("per_species_timeout", 45.0)), job_meta=payload.get("job_meta"),
        )
    return {
        "ok": True, "atom_id": "atom3_native_superopt", "abi_version": ABI_VERSION, "platform": sys.platform,
        "arch": platform.machine(), "python": sys.version.split()[0],
        "c_compiler": shutil.which("clang") or shutil.which("gcc") or "cc", "rustc": shutil.which("rustc"), "cloud_snapshot": atom.snapshot,
    }
