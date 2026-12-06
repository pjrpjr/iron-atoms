"""Packaged asset loader, pure-Python WASM binary inspector, and SHA-256 manifest verifier.

100% Python standard library (`importlib.resources`). Works cleanly from source checkouts,
installed wheels, and ephemeral isolated virtualenvs.
"""
from __future__ import annotations

import hashlib
from importlib import resources
import json
from pathlib import Path
from typing import Any

WASM_MAGIC = b"\x00asm\x01\x00\x00\x00"
WASM_MAX_BYTES = 65536

REQUIRED_WASM_EXPORTS: tuple[str, ...] = (
    "memory",
    "wasm_abi_version",
    "wasm_io_ptr",
    "wasm_io_cap",
    "wasm_scratch_cap",
    "wasm_used_bytes",
    "wasm_reset",
    "wasm_alloc",
    "a1_bisect_cliffs",
    "a1_dispatch_neg_price",
    "a2_audit_policy_fsm",
    "a4_eprocess_regime_break",
    "a4_evt_contagion_shield",
)

WASM_EXPORT_FILES: tuple[tuple[str, str], ...] = (
    ("wasm/iron_atoms_core.wasm", "iron_atoms_core.wasm"),
    ("wasm/iron_atoms_wasm.mjs", "iron_atoms_wasm.mjs"),
    ("wasm/cf_worker.js", "cf_worker.js"),
)


def _asset_traversable(rel_path: str) -> Any:
    clean = str(rel_path).replace("\\", "/").lstrip("/")
    parts = [p for p in clean.split("/") if p]
    if not parts or any(p in (".", "..") for p in parts):
        raise ValueError(f"Invalid asset path: {rel_path!r}")
    node = resources.files("iron_atoms_core").joinpath("assets")
    for part in parts:
        node = node.joinpath(part)
    return node


def get_asset_bytes(rel_path: str) -> bytes:
    """Read raw bytes of a packaged asset relative to `iron_atoms_core/assets/`."""
    return _asset_traversable(rel_path).read_bytes()


def get_asset_text(rel_path: str) -> str:
    """Read UTF-8 text of a packaged asset relative to `iron_atoms_core/assets/`."""
    return get_asset_bytes(rel_path).decode("utf-8")


def load_openapi_schema() -> dict[str, Any]:
    """Load the bundled OpenAPI 3.1.0 specification."""
    return json.loads(get_asset_text("openapi.json"))


def load_mcp_schema() -> dict[str, Any]:
    """Load the bundled MCP Streamable HTTP tool schema."""
    return json.loads(get_asset_text("mcp_tools_schema.json"))


def load_sha256_manifest() -> dict[str, Any]:
    """Load `SHA256SUMS.json` covering all packaged binaries and schemas."""
    return json.loads(get_asset_text("SHA256SUMS.json"))


def _read_uleb128(data: bytes, offset: int) -> tuple[int, int]:
    result = 0
    shift = 0
    n = len(data)
    while offset < n:
        byte = data[offset]
        offset += 1
        result |= (byte & 0x7F) << shift
        if (byte & 0x80) == 0:
            return result, offset
        shift += 7
        if shift > 35:
            raise ValueError("Malformed LEB128 integer in WASM binary")
    raise ValueError("Unexpected EOF while decoding LEB128 in WASM binary")


def inspect_wasm_binary(raw: bytes | None = None) -> dict[str, Any]:
    """Pure-Python WASM v1 binary verifier (size, magic, zero host imports, required exports)."""
    data = raw if raw is not None else get_asset_bytes("wasm/iron_atoms_core.wasm")
    size = len(data)
    sha256 = hashlib.sha256(data).hexdigest()
    magic_ok = data[:8] == WASM_MAGIC
    if not magic_ok:
        return {
            "ok": False,
            "bytes": size,
            "kb": round(size / 1024.0, 2),
            "under_64kb": size < WASM_MAX_BYTES,
            "sha256": sha256,
            "magic_ok": False,
            "imports_count": -1,
            "exports": [],
            "missing_exports": list(REQUIRED_WASM_EXPORTS),
        }

    offset = 8
    n = len(data)
    imports_count = 0
    exports: list[str] = []
    sections: list[int] = []

    while offset < n:
        sec_id = data[offset]
        offset += 1
        sec_len, offset = _read_uleb128(data, offset)
        sec_end = offset + sec_len
        if sec_end > n:
            raise ValueError(f"Truncated WASM section id={sec_id}")
        sections.append(sec_id)
        if sec_id == 2:
            cnt, _ = _read_uleb128(data, offset)
            imports_count += cnt
        elif sec_id == 7:
            cnt, cur = _read_uleb128(data, offset)
            for _ in range(cnt):
                name_len, cur = _read_uleb128(data, cur)
                if cur + name_len + 1 > sec_end:
                    raise ValueError("Malformed export entry in WASM binary")
                name = data[cur : cur + name_len].decode("utf-8", errors="replace")
                cur += name_len + 1
                _, cur = _read_uleb128(data, cur)
                exports.append(name)
        offset = sec_end

    export_set = set(exports)
    missing = [name for name in REQUIRED_WASM_EXPORTS if name not in export_set]
    ok = magic_ok and size < WASM_MAX_BYTES and imports_count == 0 and not missing
    return {
        "ok": ok,
        "bytes": size,
        "kb": round(size / 1024.0, 2),
        "under_64kb": size < WASM_MAX_BYTES,
        "sha256": sha256,
        "magic_ok": magic_ok,
        "imports_count": imports_count,
        "section_ids": sections,
        "exports": exports,
        "missing_exports": missing,
    }


def verify_bundle_integrity() -> dict[str, Any]:
    """Verify every packaged asset matches `SHA256SUMS.json` and WASM invariants hold."""
    manifest = load_sha256_manifest()
    files_spec = manifest.get("files") if isinstance(manifest.get("files"), dict) else {}
    checked: dict[str, dict[str, Any]] = {}
    mismatches: list[str] = []

    for rel_path, meta in sorted(files_spec.items()):
        expected_sha = str(meta.get("sha256") or "")
        expected_bytes = int(meta.get("bytes") or 0)
        try:
            raw = get_asset_bytes(rel_path)
            actual_sha = hashlib.sha256(raw).hexdigest()
            match = actual_sha == expected_sha and len(raw) == expected_bytes
        except Exception as exc:
            checked[rel_path] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
            mismatches.append(rel_path)
            continue
        checked[rel_path] = {
            "ok": match,
            "bytes": len(raw),
            "expected_bytes": expected_bytes,
            "sha256": actual_sha,
        }
        if not match:
            mismatches.append(rel_path)

    wasm_info = inspect_wasm_binary()
    oa = load_openapi_schema()
    mcp = load_mcp_schema()
    ok = (
        bool(files_spec)
        and not mismatches
        and wasm_info["ok"]
        and oa.get("openapi") == "3.1.0"
        and bool(mcp.get("card_tool_presets"))
    )
    return {
        "ok": ok,
        "bundle_version": str(manifest.get("bundle_version") or "1.0.0"),
        "assets_checked": len(checked),
        "mismatches": mismatches,
        "wasm": wasm_info,
        "openapi_paths": len(oa.get("paths") or {}),
        "mcp_card_presets": len(mcp.get("card_tool_presets") or []),
        "files": checked,
    }


def export_wasm_bundle(target_dir: str | Path) -> dict[str, Any]:
    """Extract standalone `<64KB` WASM binary, ESM wrapper, and Cloudflare Worker entry."""
    out_dir = Path(target_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    written: dict[str, dict[str, Any]] = {}
    for src_rel, dst_name in WASM_EXPORT_FILES:
        data = get_asset_bytes(src_rel)
        dst = (out_dir / dst_name).resolve()
        if dst.parent != out_dir:
            raise ValueError(f"Refusing path escape for {dst_name!r}")
        dst.write_bytes(data)
        written[dst_name] = {
            "path": str(dst),
            "bytes": len(data),
            "sha256": hashlib.sha256(data).hexdigest(),
        }
    return {
        "ok": True,
        "target_dir": str(out_dir),
        "files": written,
    }
