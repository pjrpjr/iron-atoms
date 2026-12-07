"""Zero-Dependency Pure-Python STDIO MCP Server for Iron-Router & Iron Atoms (`v2.2.2`).

Implements Model Context Protocol (`2025-06-18`) JSON-RPC 2.0 over stdin/stdout with zero
third-party dependencies. Supports both newline-delimited JSON-RPC and `Content-Length`
LSP-style framing so it works seamlessly with Claude Desktop, Cursor, Windsurf, VS Code,
Glama, and standard MCP harnesses.
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path
from typing import Any, BinaryIO, Mapping

from .atoms import ATOM_REGISTRY, execute_atom
from .clearing import compute_exact_clearing_quote, sign_clearing_receipt_ed25519
from .router import IronRouterEngine, PricingCatalog

MCP_PROTOCOL_VERSION = "2025-06-18"
SERVER_NAME = "io.github.pjrpjr/iron-atoms"
SERVER_VERSION = "2.2.2"
MAX_FRAME_BYTES = 4 * 1024 * 1024

_TOOLS_SPEC: list[dict[str, Any]] = [
    {
        "name": "iron_router_route",
        "description": (
            "Compute the exact O(N log N) Pareto cost-cliff route across 455 OpenRouter LLM models "
            "and 458 multi-cloud GPU offers to cut LLM API spend 60-95% while enforcing quality floors "
            "and 3-deep automatic failover."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "model": {
                    "type": "string",
                    "description": "Requested baseline model ID or alias (e.g. anthropic/claude-sonnet-4.6, gpt-4o)",
                    "default": "anthropic/claude-sonnet-4.6",
                },
                "prompt": {
                    "type": "string",
                    "description": "Sample prompt or task description used to classify workload complexity",
                    "default": "Implement merge_intervals in Python with full pytest coverage.",
                },
                "policy": {
                    "type": "string",
                    "enum": ["auto", "economy", "balanced", "coding", "reasoning", "frontier"],
                    "default": "coding",
                },
                "max_tokens": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 8192,
                    "default": 1024,
                },
                "allow_models": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional allowlist of OpenRouter model IDs",
                },
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "iron_router_clearing_quote",
        "description": (
            "Generate an exact-Fraction (zero float drift) monthly & annual LLM routing savings quote, "
            "Base Mainnet USDC x402 settlement descriptor, and optional offline-verifiable Ed25519 receipt."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "baseline_model": {
                    "type": "string",
                    "default": "anthropic/claude-sonnet-4.6",
                },
                "policy": {
                    "type": "string",
                    "enum": ["auto", "economy", "balanced", "coding", "reasoning", "frontier"],
                    "default": "coding",
                },
                "monthly_requests": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 100000000,
                    "default": 100000,
                },
                "avg_prompt_tokens": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 2000000,
                    "default": 1800,
                },
                "avg_completion_tokens": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 200000,
                    "default": 600,
                },
                "clearing_fee_bps": {
                    "type": "integer",
                    "minimum": 0,
                    "maximum": 2500,
                    "default": 500,
                },
                "sign": {
                    "type": "boolean",
                    "default": True,
                    "description": "Attach offline-verifiable Ed25519 cryptographic receipt",
                },
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "iron_atoms_execute_kernel",
        "description": (
            "Execute any of the 8 zero-dependency deterministic mathematical micro-kernels "
            "(atom1_cliff_arb through atom8_streaming_spectral_core)."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "atom": {
                    "type": "string",
                    "description": f"Registered atom name or alias ({', '.join(sorted(ATOM_REGISTRY.keys()))})",
                },
                "payload": {
                    "type": "object",
                    "description": "JSON input payload passed to the selected mathematical atom",
                },
            },
            "required": ["atom", "payload"],
            "additionalProperties": False,
        },
    },
    {
        "name": "iron_atoms_ast_security_scan",
        "description": (
            "Run Atom-2 zero-regex Pure-AST Python security audit on a Python source snippet "
            "(detects shell=True injection, unsafe deserialization, broad silent excepts, and unclosed FDs)."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "source": {
                    "type": "string",
                    "description": "Python source code to scan via Pure-AST",
                },
                "filename": {
                    "type": "string",
                    "default": "snippet.py",
                },
            },
            "required": ["source"],
            "additionalProperties": False,
        },
    },
]

_SHARED_CATALOG: PricingCatalog | None = None


def _get_catalog() -> PricingCatalog:
    global _SHARED_CATALOG
    if _SHARED_CATALOG is None:
        _SHARED_CATALOG = PricingCatalog()
    return _SHARED_CATALOG


def _dispatch_tool(name: str, arguments: Mapping[str, Any]) -> dict[str, Any]:
    args = dict(arguments or {})
    if name == "iron_router_route":
        cat = _get_catalog()
        policy = str(args.get("policy") or "coding").strip().lower()
        allow = args.get("allow_models")
        engine = IronRouterEngine(
            catalog=cat,
            default_policy=(policy if policy != "auto" else "balanced"),
            dry_run_route=True,
            allow_models=(allow if isinstance(allow, list) else None),
        )
        decision = engine.route(
            {
                "model": str(args.get("model") or "anthropic/claude-sonnet-4.6"),
                "max_tokens": int(args.get("max_tokens") or 1024),
                "messages": [
                    {
                        "role": "user",
                        "content": str(
                            args.get("prompt")
                            or "Implement merge_intervals in Python with full pytest coverage."
                        ),
                    }
                ],
            },
            policy_override=(None if policy == "auto" else policy),
        )
        return {
            "ok": True,
            "decision": decision.to_dict(),
            "headers": decision.response_headers(),
            "gpu_build_vs_buy_hint": cat.gpu_build_vs_buy_hint(),
            "x402_clearing_upgrade": {
                "card_id": "iron_router_compile_out_spend_clearing_v1",
                "gateway": "https://bazaar.fastmesh.dev/x402/cards/iron_router_compile_out_spend_clearing_v1/mcp",
                "fiat_checkout_wallet": "https://bazaar.fastmesh.dev/wallet",
                "fiat_tiers_usd": [9, 19, 49, 79, 199, 249],
                "homepage": "https://pjrpjr.github.io/iron-atoms/",
            },
        }

    if name == "iron_router_clearing_quote":
        quote = compute_exact_clearing_quote(
            baseline_model=str(args.get("baseline_model") or "anthropic/claude-sonnet-4.6"),
            policy=str(args.get("policy") or "coding"),
            monthly_requests=int(args.get("monthly_requests") or 100_000),
            avg_prompt_tokens=int(args.get("avg_prompt_tokens") or 1800),
            avg_completion_tokens=int(args.get("avg_completion_tokens") or 600),
            clearing_fee_bps=int(args.get("clearing_fee_bps") if args.get("clearing_fee_bps") is not None else 500),
            catalog=_get_catalog(),
        )
        if bool(args.get("sign", True)):
            quote["verifiable_savings_receipt"] = sign_clearing_receipt_ed25519(quote["financial_clearing"])
        return quote

    if name == "iron_atoms_execute_kernel":
        atom_id = str(args.get("atom") or "").strip()
        payload = args.get("payload")
        if not atom_id or not isinstance(payload, Mapping):
            raise ValueError("Both 'atom' (str) and 'payload' (object) are required")
        return execute_atom(atom_id, dict(payload))

    if name == "iron_atoms_ast_security_scan":
        source = args.get("source")
        if not isinstance(source, str) or len(source) > 512_000:
            raise ValueError("'source' must be a Python code string <= 512 KB")
        fname = Path(str(args.get("filename") or "snippet.py")).name
        if not fname.endswith(".py"):
            fname = "snippet.py"
        with tempfile.TemporaryDirectory(prefix="iron_ast_") as td:
            target = Path(td) / fname
            target.write_text(source, encoding="utf-8")
            return execute_atom("atom2_active_interrogator", {"op": "scan_python_tree", "root_dir": td})

    raise KeyError(f"Unknown tool: {name}")


def handle_jsonrpc_message(msg: Mapping[str, Any]) -> dict[str, Any] | None:
    """Process one JSON-RPC 2.0 MCP message and return response dict (or None for notifications)."""
    method = msg.get("method")
    msg_id = msg.get("id")
    params = msg.get("params") if isinstance(msg.get("params"), Mapping) else {}

    if method == "notifications/initialized" or (msg_id is None and isinstance(method, str) and method.startswith("notifications/")):
        return None

    def _ok(result: Any) -> dict[str, Any]:
        return {"jsonrpc": "2.0", "id": msg_id, "result": result}

    def _err(code: int, message: str) -> dict[str, Any]:
        return {"jsonrpc": "2.0", "id": msg_id, "error": {"code": code, "message": message}}

    if method == "initialize":
        req_ver = str(params.get("protocolVersion") or MCP_PROTOCOL_VERSION)
        return _ok({
            "protocolVersion": req_ver if req_ver else MCP_PROTOCOL_VERSION,
            "capabilities": {"tools": {"listChanged": False}},
            "serverInfo": {
                "name": SERVER_NAME,
                "version": SERVER_VERSION,
            },
        })

    if method == "ping":
        return _ok({})

    if method == "tools/list":
        return _ok({"tools": _TOOLS_SPEC})

    if method == "tools/call":
        tname = str(params.get("name") or "")
        targs = params.get("arguments") if isinstance(params.get("arguments"), Mapping) else {}
        try:
            out = _dispatch_tool(tname, targs)
            return _ok({
                "content": [{"type": "text", "text": json.dumps(out, ensure_ascii=False)}],
                "structuredContent": out,
                "isError": False,
            })
        except KeyError as exc:
            return _err(-32601, str(exc))
        except Exception as exc:
            err_doc = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
            return _ok({
                "content": [{"type": "text", "text": json.dumps(err_doc, ensure_ascii=False)}],
                "isError": True,
            })

    return _err(-32601, f"Method not found: {method!r}")


def _read_message(stream: BinaryIO) -> tuple[dict[str, Any] | None, str]:
    """Read either a Content-Length framed message or a newline-delimited JSON-RPC message."""
    while True:
        line = stream.readline(MAX_FRAME_BYTES)
        if not line:
            return None, "jsonl"
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.lower().startswith(b"content-length:"):
            length = int(stripped.split(b":", 1)[1].strip())
            if length < 0 or length > MAX_FRAME_BYTES:
                raise ValueError(f"Frame size out of bounds: {length}")
            while True:
                hdr = stream.readline(8192)
                if not hdr or hdr in (b"\r\n", b"\n"):
                    break
            body = stream.read(length)
            return json.loads(body.decode("utf-8")), "lsp"
        return json.loads(stripped.decode("utf-8")), "jsonl"


def _write_message(stream: BinaryIO, payload: Mapping[str, Any], mode: str) -> None:
    raw = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    if mode == "lsp":
        header = f"Content-Length: {len(raw)}\r\n\r\n".encode("ascii")
        stream.write(header + raw)
    else:
        stream.write(raw + b"\n")
    stream.flush()


def serve_stdio(
    in_stream: BinaryIO | None = None,
    out_stream: BinaryIO | None = None,
) -> int:
    """Run blocking STDIO JSON-RPC 2.0 MCP server loop until EOF."""
    inp = in_stream if in_stream is not None else sys.stdin.buffer
    out = out_stream if out_stream is not None else sys.stdout.buffer
    while True:
        try:
            msg, mode = _read_message(inp)
        except Exception as exc:
            _write_message(
                out,
                {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": f"Parse error: {exc}"}},
                "jsonl",
            )
            continue
        if msg is None:
            return 0
        if not isinstance(msg, Mapping):
            _write_message(
                out,
                {"jsonrpc": "2.0", "id": None, "error": {"code": -32600, "message": "Invalid Request"}},
                mode,
            )
            continue
        resp = handle_jsonrpc_message(msg)
        if resp is not None:
            _write_message(out, resp, mode)
