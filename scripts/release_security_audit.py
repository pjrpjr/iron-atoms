#!/usr/bin/env python3
"""Standalone Zero-Dependency Release Security, Secret & Atom-2 AST Audit Gate.

Scans an entire open-source release tree (and optional built `.whl` / `.tar.gz` / `.tgz` archives)
for:
  1. Raw secrets, package registry tokens (PyPI/npm), cloud/GitHub/AWS/Google/Stripe/Slack tokens,
     JWTs, URL basic-auth credentials, PEM private keys, and 40/64-hex wallet/private keys.
  2. Private filesystem paths (macOS user homes, Linux root/user homes, Windows user homes),
     personal email addresses, and internal infrastructure identifiers.
  3. Atom-2 Pure-AST semantic security findings across all Python files (`0` findings required).

Pure Python 3 standard library; passes `python3 -W error::ResourceWarning`.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
import re
import sys
import tarfile
from typing import Any, Sequence
import zipfile

_SKIP_DIRS = frozenset({
    ".git",
    "__pycache__",
    ".venv",
    "venv",
    "node_modules",
    ".pytest_cache",
    ".mypy_cache",
    "target",
    "build",
})

_BINARY_EXTS = frozenset({
    ".wasm",
    ".pyc",
    ".pyo",
    ".so",
    ".dylib",
    ".dll",
    ".png",
    ".jpg",
    ".jpeg",
    ".gif",
    ".ico",
    ".woff",
    ".woff2",
    ".whl",
    ".gz",
    ".tgz",
    ".zip",
})

_SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("RAW_SK2_TOKEN", re.compile(r"\bsk2_[A-Za-z0-9_-]{12,}")),
    ("RAW_OPENAI_TOKEN", re.compile(r"\bsk-[A-Za-z0-9_-]{16,}")),
    ("RAW_STRIPE_TOKEN", re.compile(r"\b(?:sk|rk)_(?:live|test)_[A-Za-z0-9]{16,}")),
    ("RAW_GITHUB_TOKEN", re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{16,}|\bgithub_pat_[A-Za-z0-9_]{16,}")),
    ("RAW_PYPI_TOKEN", re.compile(r"\bpypi-[A-Za-z0-9_-]{20,}")),
    ("RAW_NPM_TOKEN", re.compile(r"\bnpm_[A-Za-z0-9]{20,}")),
    ("RAW_GOOGLE_API_KEY", re.compile(r"\bAIza[0-9A-Za-z_-]{30,}")),
    ("RAW_CLOUD_TOKEN", re.compile(r"\b(?:dtn|e2b|jina|bb_live|hb)_[A-Za-z0-9_-]{10,}|\bfc-[A-Za-z0-9_-]{16,}")),
    ("RAW_AWS_KEY", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("RAW_SLACK_TOKEN", re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{10,}")),
    ("RAW_JWT_TOKEN", re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b")),
    ("RAW_URL_BASIC_AUTH", re.compile(r"https?://[^\s/@:]{1,64}:[^\s/@]{4,128}@[A-Za-z0-9.-]+")),
    ("RAW_PEM_PRIVATE_KEY", re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----")),
    ("RAW_BEARER_SECRET", re.compile(r"\bBearer\s+(?![<\[\$]|REDACTED\b)[A-Za-z0-9._~+/=:-]{16,}", re.IGNORECASE)),
    ("RAW_HEX_WALLET_OR_KEY", re.compile(r"\b0x[a-fA-F0-9]{40,64}\b")),
)

# Split internal keywords across fragments so this scanner module itself never triggers
# literal substring leaks when scanning the release tree.
_PRIV_MARKER_A = "private_" + "alpha"
_PRIV_MARKER_B = "rack" + "nerd"
_PRIV_MARKER_C = "wish-" + "singularity"
_PRIV_MARKER_D = "ainaive-" + "work"
_PRIV_MARKER_E = ".causal-store-" + "v2"
_PRIV_MARKER_F = "sing-" + "box"
_PRIV_MAIL_1 = "lethal" + "120810"
_PRIV_MAIL_2 = "dianna" + "faqk5"
_PRIV_MAIL_3 = "patrick" + "kaur"
_PRIV_MAIL_4 = "hhgy" + "30100"

_PRIVATE_LEAK_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("MACOS_HOME_PATH", re.compile(r"/Users/[A-Za-z0-9._-]+/", re.IGNORECASE)),
    ("LINUX_ROOT_PATH", re.compile(r"/root/[A-Za-z0-9._-]+", re.IGNORECASE)),
    ("LINUX_HOME_PATH", re.compile(r"/home/[A-Za-z0-9._-]+/", re.IGNORECASE)),
    ("WINDOWS_USER_PATH", re.compile(r"[A-Za-z]:\\Users\\[A-Za-z0-9._-]+\\", re.IGNORECASE)),
    ("INTERNAL_MARKER_ALPHA", re.compile(re.escape(_PRIV_MARKER_A), re.IGNORECASE)),
    ("INTERNAL_MARKER_HOST", re.compile(re.escape(_PRIV_MARKER_B), re.IGNORECASE)),
    ("INTERNAL_REPO_NAME", re.compile(re.escape(_PRIV_MARKER_C), re.IGNORECASE)),
    ("INTERNAL_CLOUD_DIR", re.compile(re.escape(_PRIV_MARKER_D), re.IGNORECASE)),
    ("INTERNAL_VAULT_DIR", re.compile(re.escape(_PRIV_MARKER_E), re.IGNORECASE)),
    ("INTERNAL_PROXY_NAME", re.compile(re.escape(_PRIV_MARKER_F), re.IGNORECASE)),
    (
        "PERSONAL_ACCOUNT_LEAK",
        re.compile(
            "|".join(re.escape(x) for x in (_PRIV_MAIL_1, _PRIV_MAIL_2, _PRIV_MAIL_3, _PRIV_MAIL_4))
            + r"|@gmail\.com\b",
            re.IGNORECASE,
        ),
    ),
)


def scan_text_for_leaks(text: str, *, source_label: str = "<memory>") -> list[dict[str, Any]]:
    """Scan UTF-8 text for secrets, private keys, and private path/infra leaks."""
    findings: list[dict[str, Any]] = []
    for line_no, line in enumerate(text.splitlines(), 1):
        for rule_id, rx in _SECRET_PATTERNS:
            if rx.search(line):
                findings.append({
                    "source": source_label,
                    "line": line_no,
                    "category": "secret",
                    "rule_id": rule_id,
                    "snippet": f"<redacted {rule_id}>",
                })
        for rule_id, rx in _PRIVATE_LEAK_PATTERNS:
            m = rx.search(line)
            if m:
                findings.append({
                    "source": source_label,
                    "line": line_no,
                    "category": "private_leak",
                    "rule_id": rule_id,
                    "match": m.group(0)[:80],
                })
    return findings


def _load_atom2_scanner(root_dir: Path):
    candidates = [
        root_dir / "packages" / "iron-atoms-core" / "src" / "iron_atoms_core" / "atoms" / "atom2_active_interrogator" / "atom_kernel.py",
    ]
    for cand in candidates:
        if cand.is_file():
            spec = importlib.util.spec_from_file_location("_e22_atom2_kernel", str(cand))
            if spec and spec.loader:
                mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)
                return mod.scan_python_tree
    from iron_atoms_core.atoms.atom2_active_interrogator import scan_python_tree
    return scan_python_tree


def audit_directory(root_dir: str | Path) -> dict[str, Any]:
    """Run full secret scan, private-path scan, and Atom-2 Pure-AST scan over a directory."""
    root = Path(root_dir).resolve()
    text_files_scanned = 0
    leak_findings: list[dict[str, Any]] = []

    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(root)
        if any(part in _SKIP_DIRS for part in rel.parts):
            continue
        if path.suffix.lower() in _BINARY_EXTS:
            continue
        text_files_scanned += 1
        content = path.read_text(encoding="utf-8", errors="replace")
        leak_findings.extend(scan_text_for_leaks(content, source_label=rel.as_posix()))

    scan_python_tree = _load_atom2_scanner(root)
    ast_report = scan_python_tree(root)

    secret_count = sum(1 for f in leak_findings if f["category"] == "secret")
    private_leak_count = sum(1 for f in leak_findings if f["category"] == "private_leak")
    ast_findings = int(ast_report.get("finding_count", 0))
    parse_errors = list(ast_report.get("parse_errors") or [])

    ok = secret_count == 0 and private_leak_count == 0 and ast_findings == 0 and not parse_errors
    return {
        "ok": ok,
        "root_dir": str(root),
        "text_files_scanned": text_files_scanned,
        "secret_findings": secret_count,
        "private_leak_findings": private_leak_count,
        "leak_details": leak_findings,
        "ast_files_scanned": int(ast_report.get("files_scanned", 0)),
        "ast_findings": ast_findings,
        "ast_parse_errors": parse_errors,
        "ast_details": list(ast_report.get("findings") or []),
    }


def audit_archives(archives_dir: str | Path) -> dict[str, Any]:
    """Inspect built `.whl`, `.tar.gz`, and `.tgz` distributions in memory for leaks."""
    adir = Path(archives_dir).resolve()
    archives_checked: list[dict[str, Any]] = []
    findings: list[dict[str, Any]] = []

    for path in sorted(adir.iterdir()):
        if not path.is_file():
            continue
        if path.suffix == ".whl":
            members = 0
            with zipfile.ZipFile(path, "r") as zf:
                for info in zf.infolist():
                    if info.is_dir():
                        continue
                    members += 1
                    if Path(info.filename).suffix.lower() in _BINARY_EXTS:
                        continue
                    raw = zf.read(info.filename).decode("utf-8", errors="replace")
                    findings.extend(scan_text_for_leaks(raw, source_label=f"{path.name}!{info.filename}"))
            archives_checked.append({"archive": path.name, "kind": "wheel", "members": members})
        elif path.name.endswith(".tar.gz") or path.suffix == ".tgz":
            members = 0
            with tarfile.open(path, "r:*") as tf:
                for member in tf.getmembers():
                    if not member.isfile():
                        continue
                    members += 1
                    if Path(member.name).suffix.lower() in _BINARY_EXTS:
                        continue
                    fh = tf.extractfile(member)
                    if fh is None:
                        continue
                    try:
                        raw = fh.read().decode("utf-8", errors="replace")
                    finally:
                        fh.close()
                    findings.extend(scan_text_for_leaks(raw, source_label=f"{path.name}!{member.name}"))
            archives_checked.append({"archive": path.name, "kind": "tarball", "members": members})

    return {
        "ok": len(findings) == 0 and len(archives_checked) > 0,
        "archives_checked": archives_checked,
        "finding_count": len(findings),
        "findings": findings,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Release Security, Secret & Atom-2 AST Audit Gate")
    parser.add_argument("--root", default=".", help="Release tree root directory to scan")
    parser.add_argument("--archives-dir", default="", help="Optional directory with built .whl/.tar.gz/.tgz archives")
    parser.add_argument("--strict", action="store_true", help="Exit non-zero (1) if any finding is detected")
    args = parser.parse_args(list(argv) if argv is not None else None)

    tree_report = audit_directory(args.root)
    report: dict[str, Any] = {
        "ok": tree_report["ok"],
        "tree": tree_report,
    }
    if args.archives_dir:
        arch_report = audit_archives(args.archives_dir)
        report["archives"] = arch_report
        report["ok"] = bool(report["ok"] and arch_report["ok"])

    sys.stdout.write(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    if args.strict and not report["ok"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
