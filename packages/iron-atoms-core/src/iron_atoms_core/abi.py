"""Unified Kernel ABI v5, AST Anti-Cheat Auditor, and Anti-Incremental Guillotine.

100% Python 3 standard library — self-contained with zero external filesystem dependencies.
"""

from __future__ import annotations

import ast
import hashlib
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, FrozenSet, List, Mapping, Optional, Tuple

ABI_VERSION = "5.0.0"

VALID_MOLDS: FrozenSet[str] = frozenset({
    "mold_a_compile_out",
    "mold_b_formal_hunter",
    "mold_c_darwinian_colosseum",
})

VALID_TRACKS: FrozenSet[str] = frozenset({
    "recursive_bootstrap",
    "fast_cash",
    "dual_reactor",
    "open_source_core",
})

VALID_PRIVACY_CLASSES: FrozenSet[str] = frozenset({
    "PUBLIC_OPEN_SOURCE",
    "PUBLIC_FOUNDRY",
    "RESTRICTED_INTERNAL",
})

VALID_TRUTH_TIERS: FrozenSet[str] = frozenset({
    "T1_REPLAY_VERIFIED",
    "T2_EXTERNAL_BLIND_SEALED",
})

VALID_ORGAN_SLOTS: FrozenSet[str] = frozenset({
    "slot_01_distill_router",
    "slot_02_verifier_accel",
    "slot_03_native_superopt",
    "slot_04_compute_quota_arb",
    "slot_05_general_capability",
    "none",
})

MAX_HOT_PATH_LOC = 400
MAX_POC_LINES = 10

STRAWMAN_PATTERNS: Tuple[str, ...] = (
    "naive python",
    "naive loop",
    "pure python nested loop",
    "deliberately slow",
    "unoptimized loop",
    "unoptimized python",
    "toy baseline",
    "toy loop",
    "bubble sort",
    "strawman",
    "dummy baseline",
    "mock baseline",
    "sleep-padded",
    "manual spreadsheet",
    "intern by hand",
    "naive human",
)

CHEAT_PATTERNS: Tuple[str, ...] = (
    "skip verification",
    "ignore accuracy",
    "trade accuracy for speed",
    "drop precision",
    "approximate without bound",
    "no equivalence check",
    "unchecked approximation",
    "hardcoded cache",
    "fake benchmark",
    "relax correctness",
)

FORBIDDEN_HOT_PATH_IMPORTS: FrozenSet[str] = frozenset({
    "requests",
    "httpx",
    "aiohttp",
    "urllib",
    "http",
    "openai",
    "anthropic",
    "google",
})

FORBIDDEN_HOT_PATH_CALLS: FrozenSet[str] = frozenset({
    "sleep",
    "eval",
    "exec",
})


@dataclass(frozen=True)
class KernelManifest:
    """Canonical metadata manifest for every Kernel ABI v5 artifact."""

    wish_id: str
    mold_id: str
    track: str
    privacy_class: str = "PUBLIC_OPEN_SOURCE"
    is_public: int = 1
    target_organ_slot: str = "none"
    truth_tier: str = "T1_REPLAY_VERIFIED"
    abi_version: str = ABI_VERSION
    hot_path_loc: int = 0
    runtime_deps: Tuple[str, ...] = ("stdlib",)
    receipt_sha256: str = ""
    codename: str = ""
    generation: int = 1

    def to_dict(self) -> Dict[str, Any]:
        raw = asdict(self)
        raw["runtime_deps"] = list(self.runtime_deps)
        return raw

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "KernelManifest":
        return cls(
            abi_version=str(data.get("abi_version", ABI_VERSION)),
            wish_id=str(data.get("wish_id", "")).strip(),
            mold_id=str(data.get("mold_id", "")).strip(),
            track=str(data.get("track", "")).strip(),
            privacy_class=str(data.get("privacy_class", "PUBLIC_OPEN_SOURCE")).strip(),
            is_public=int(data.get("is_public", 1)),
            target_organ_slot=str(data.get("target_organ_slot", "none")).strip(),
            truth_tier=str(data.get("truth_tier", "T1_REPLAY_VERIFIED")).strip(),
            hot_path_loc=int(data.get("hot_path_loc", 0)),
            runtime_deps=tuple(str(x) for x in (data.get("runtime_deps") or ("stdlib",))),
            receipt_sha256=str(data.get("receipt_sha256", "")).strip(),
            codename=str(data.get("codename", "")).strip(),
            generation=int(data.get("generation", 1)),
        )


def count_effective_loc(source: str) -> int:
    """Count non-empty, non-comment source lines."""
    count = 0
    for line in source.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        count += 1
    return count


def audit_hot_path_ast(
    path: Path,
    *,
    max_loc: int = MAX_HOT_PATH_LOC,
    forbid_z3: bool = False,
    require_execute_fn: bool = True,
) -> Dict[str, Any]:
    """Static AST audit enforcing 1mm LOC ceiling, execute() ABI, and anti-cheat rules."""
    violations: List[str] = []
    warnings: List[str] = []

    if not path.is_file():
        return {
            "passed": False,
            "loc": 0,
            "has_execute": False,
            "imports": [],
            "violations": [f"MISSING_FILE:{path.name}"],
            "warnings": [],
        }

    source = path.read_text(encoding="utf-8", errors="replace")
    loc = count_effective_loc(source)
    if loc > max_loc:
        violations.append(f"HOT_PATH_LOC_EXCEEDED:{loc}>{max_loc}")

    try:
        tree = ast.parse(source, filename=str(path))
    except SyntaxError as exc:
        return {
            "passed": False,
            "loc": loc,
            "has_execute": False,
            "imports": [],
            "violations": [f"SYNTAX_ERROR:line_{exc.lineno}:{exc.msg}"],
            "warnings": [],
        }

    imports: List[str] = []
    has_execute = False

    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "execute":
            has_execute = True
        elif isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                imports.append(root)
                if root in FORBIDDEN_HOT_PATH_IMPORTS:
                    violations.append(f"FORBIDDEN_HOT_PATH_IMPORT:{root}")
                if forbid_z3 and root == "z3":
                    violations.append("FORBIDDEN_Z3_IN_REPLAY_SANDBOX")
        elif isinstance(node, ast.ImportFrom):
            root = (node.module or "").split(".")[0]
            if root:
                imports.append(root)
                if root in FORBIDDEN_HOT_PATH_IMPORTS:
                    violations.append(f"FORBIDDEN_HOT_PATH_IMPORT:{root}")
                if forbid_z3 and root == "z3":
                    violations.append("FORBIDDEN_Z3_IN_REPLAY_SANDBOX")
        elif isinstance(node, ast.Call):
            fn_name = ""
            if isinstance(node.func, ast.Name):
                fn_name = node.func.id
            elif isinstance(node.func, ast.Attribute):
                fn_name = node.func.attr
            if fn_name in FORBIDDEN_HOT_PATH_CALLS:
                violations.append(f"FORBIDDEN_HOT_PATH_CALL:{fn_name}")

    if require_execute_fn and not has_execute:
        violations.append("MISSING_EXECUTE_ENTRYPOINT")

    return {
        "passed": len(violations) == 0,
        "loc": loc,
        "has_execute": has_execute,
        "imports": sorted(set(imports)),
        "violations": violations,
        "warnings": warnings,
    }


def compute_omega_score(
    *,
    omega_axes_count: int,
    ratio_vs_sota: float,
    global_sota_rigor: float = 9.0,
    diamond_hardness: float = 9.0,
    self_bootstrap_multiplier: float = 1.0,
) -> float:
    """Bounded OmegaScore formula in [0.0, 1000.0]."""
    if omega_axes_count <= 0 or ratio_vs_sota <= 1.0:
        return 0.0
    axis_term = (3.0 + min(7, omega_axes_count)) / 10.0
    order_term = min(3.0, math.log10(max(1.0, float(ratio_vs_sota))))
    rigor = max(0.0, min(10.0, float(global_sota_rigor)))
    hardness = max(0.0, min(10.0, float(diamond_hardness)))
    boot = max(1.0, min(2.0, float(self_bootstrap_multiplier)))
    raw = 3.0 * axis_term * order_term * rigor * hardness * boot
    return round(min(1000.0, raw), 2)


def evaluate_guillotine(scoreboard: Mapping[str, Any]) -> Dict[str, Any]:
    """Deterministic 5-state Anti-Incremental Guillotine evaluator.

    Never trusts a self-reported verdict; recomputes directly from primary fields.
    """
    baseline_class = str(scoreboard.get("baseline_class", "global_sota")).strip().lower()
    baseline_text = " ".join([
        str(scoreboard.get("global_sota_baseline", "")),
        json.dumps(scoreboard.get("baseline_metric_1x", ""), ensure_ascii=False),
    ]).lower()
    equiv_text = " ".join([
        str(scoreboard.get("equivalence_metric", "")),
        str(scoreboard.get("notes", "")),
    ]).lower()

    ratio = float(scoreboard.get("measured_ratio_vs_sota", 0.0) or 0.0)
    equiv_passed = bool(scoreboard.get("equivalence_passed", False))
    measured_error = float(scoreboard.get("measured_error", 0.0) or 0.0)
    max_allowed_error = float(scoreboard.get("max_allowed_error", 0.0) or 0.0)
    axes_count = int(scoreboard.get("omega_axes_count", 3) or 3)
    sota_rigor = float(scoreboard.get("global_sota_rigor", 9.0) or 9.0)
    diamond_hardness = float(scoreboard.get("diamond_hardness", 9.0) or 9.0)
    boot_mult = float(scoreboard.get("self_bootstrap_multiplier", 1.2) or 1.2)

    matched_straw = [p for p in STRAWMAN_PATTERNS if p in baseline_text]
    if baseline_class == "strawman" or not baseline_text.strip() or matched_straw:
        return {
            "verdict": "KILLED_STRAWMAN_BASELINE",
            "kill_code": "STRAWMAN_BASELINE_KILLED",
            "crowned": False,
            "effective_ratio": 0.0,
            "omega_score": 0.0,
            "gap_to_100x": 100.0,
            "reasons": [f"strawman_pattern:{p}" for p in matched_straw] or ["missing_or_strawman_baseline"],
            "directive": "REPLACE_WITH_REAL_GLOBAL_SOTA_DENOMINATOR",
        }

    matched_cheat = [p for p in CHEAT_PATTERNS if p in equiv_text]
    if (not equiv_passed) or (measured_error > max_allowed_error + 1e-12) or matched_cheat:
        reasons = []
        if not equiv_passed:
            reasons.append("equivalence_passed_false")
        if measured_error > max_allowed_error + 1e-12:
            reasons.append(f"error_exceeded:{measured_error}>{max_allowed_error}")
        reasons.extend(f"cheat_pattern:{p}" for p in matched_cheat)
        return {
            "verdict": "KILLED_EQUIVALENCE_VIOLATION",
            "kill_code": "CHEAT_REJECTED",
            "crowned": False,
            "effective_ratio": 0.0,
            "omega_score": 0.0,
            "gap_to_100x": 100.0,
            "reasons": reasons,
            "directive": "FIX_EQUIVALENCE_ORACLE_ZERO_DEGRADATION",
        }

    score = compute_omega_score(
        omega_axes_count=axes_count,
        ratio_vs_sota=ratio,
        global_sota_rigor=sota_rigor,
        diamond_hardness=diamond_hardness,
        self_bootstrap_multiplier=boot_mult,
    )

    if ratio < 5.0:
        return {
            "verdict": "GUILLOTINED_PRIMITIVE_INCREMENTALISM",
            "kill_code": "INCREMENTALISM_KILLED",
            "crowned": False,
            "effective_ratio": ratio,
            "omega_score": score,
            "gap_to_100x": round(100.0 / max(ratio, 0.01), 2),
            "reasons": [f"ratio_below_5x:{ratio:.3f}"],
            "directive": "PARADIGM_DEMOLITION_REQUIRED",
        }

    if ratio < 100.0:
        return {
            "verdict": "PHASE_TRANSITION_IN_PROGRESS",
            "kill_code": None,
            "crowned": False,
            "effective_ratio": ratio,
            "omega_score": score,
            "gap_to_100x": round(100.0 / ratio, 2),
            "reasons": [f"remaining_multiplier_gap:{100.0 / ratio:.2f}x"],
            "directive": "APPLY_ORTHOGONAL_SECOND_STAGE_PDO",
        }

    return {
        "verdict": "OMEGA_100X_CROWNED",
        "kill_code": None,
        "crowned": True,
        "effective_ratio": ratio,
        "omega_score": score,
        "gap_to_100x": 1.0,
        "reasons": [],
        "directive": "PROMOTE_TO_RELEASE",
    }


def compute_bundle_sha256(bundle_dir: Path) -> str:
    """Compute deterministic SHA-256 digest over canonical files in a kernel bundle."""
    h = hashlib.sha256()
    root = Path(bundle_dir)
    for rel in sorted(p.relative_to(root) for p in root.rglob("*") if p.is_file()):
        if "__pycache__" in rel.parts or rel.name == "kernel_manifest.json":
            continue
        h.update(str(rel.as_posix()).encode("utf-8"))
        h.update(b"\0")
        h.update((root / rel).read_bytes())
        h.update(b"\0")
    return h.hexdigest()


def validate_kernel_bundle(bundle_dir: Path) -> Dict[str, Any]:
    """Validate a Kernel ABI v5 bundle directory end-to-end."""
    root = Path(bundle_dir)
    errors: List[str] = []
    warnings: List[str] = []

    manifest_path = root / "kernel_manifest.json"
    live_kernel_path = root / "live_kernel.py"
    oracle_path = root / "oracle_replay.py"
    scoreboard_path = root / "SOTA_SCOREBOARD.json"

    for req in (manifest_path, live_kernel_path, oracle_path, scoreboard_path):
        if not req.is_file():
            errors.append(f"MISSING_REQUIRED_FILE:{req.name}")

    manifest: Optional[KernelManifest] = None
    if manifest_path.is_file():
        try:
            manifest = KernelManifest.from_dict(json.loads(manifest_path.read_text(encoding="utf-8")))
            if not manifest.wish_id:
                errors.append("MANIFEST_EMPTY_WISH_ID")
            if manifest.mold_id not in VALID_MOLDS:
                errors.append(f"MANIFEST_INVALID_MOLD:{manifest.mold_id}")
            if manifest.track not in VALID_TRACKS:
                errors.append(f"MANIFEST_INVALID_TRACK:{manifest.track}")
            if manifest.privacy_class not in VALID_PRIVACY_CLASSES:
                errors.append(f"MANIFEST_INVALID_PRIVACY:{manifest.privacy_class}")
            if manifest.privacy_class == "RESTRICTED_INTERNAL" and manifest.is_public != 0:
                errors.append("PRIVACY_ISOLATION_VIOLATION:RESTRICTED_MUST_HAVE_IS_PUBLIC_0")
            if manifest.target_organ_slot not in VALID_ORGAN_SLOTS:
                errors.append(f"MANIFEST_INVALID_ORGAN_SLOT:{manifest.target_organ_slot}")
            if manifest.truth_tier not in VALID_TRUTH_TIERS:
                errors.append(f"MANIFEST_INVALID_TRUTH_TIER:{manifest.truth_tier}")
        except Exception as exc:
            errors.append(f"MANIFEST_PARSE_ERROR:{exc}")

    ast_report = audit_hot_path_ast(live_kernel_path)
    if not ast_report["passed"]:
        errors.extend(f"AST:{v}" for v in ast_report["violations"])

    formal_report: Dict[str, Any] = {}
    if manifest and manifest.mold_id == "mold_b_formal_hunter":
        formal_dir = root / "formal"
        if not formal_dir.is_dir():
            errors.append("MOLD_B_MISSING_FORMAL_DIR")
        else:
            sandbox_py = formal_dir / "protocol_sandbox.py"
            if sandbox_py.is_file():
                sb_ast = audit_hot_path_ast(
                    sandbox_py, max_loc=800, forbid_z3=True, require_execute_fn=False
                )
                formal_report["sandbox_ast"] = sb_ast
                if not sb_ast["passed"]:
                    errors.extend(f"MOLD_B_SANDBOX:{v}" for v in sb_ast["violations"])
            poc_files = sorted(formal_dir.glob("poc*.py"))
            if not poc_files:
                warnings.append("MOLD_B_NO_POC_FILE_FOUND")
            for poc in poc_files:
                poc_loc = count_effective_loc(poc.read_text(encoding="utf-8", errors="replace"))
                if poc_loc > MAX_POC_LINES:
                    errors.append(f"MOLD_B_POC_TOO_LONG:{poc.name}:{poc_loc}>{MAX_POC_LINES}")

    guillotine_report: Dict[str, Any] = {}
    if scoreboard_path.is_file():
        try:
            sb = json.loads(scoreboard_path.read_text(encoding="utf-8"))
            guillotine_report = evaluate_guillotine(sb)
        except Exception as exc:
            errors.append(f"SCOREBOARD_PARSE_ERROR:{exc}")

    actual_sha = compute_bundle_sha256(root) if root.is_dir() else ""
    if manifest and manifest.receipt_sha256 and manifest.receipt_sha256 != actual_sha:
        errors.append("RECEIPT_SHA256_MISMATCH")

    return {
        "valid": len(errors) == 0,
        "crowned": len(errors) == 0 and bool(guillotine_report.get("crowned", False)),
        "bundle_dir": str(root),
        "manifest": manifest.to_dict() if manifest else None,
        "ast_report": ast_report,
        "formal_report": formal_report,
        "guillotine": guillotine_report,
        "actual_sha256": actual_sha,
        "errors": errors,
        "warnings": warnings,
    }
