"""Zero-Dependency Python 3.12+ SDK for the Iron Atoms Public Causal Bazaar Fleet.

Covers all 7 live public cards on Causal Bazaar (https://store-v2.206.189.67.53.sslip.io):
  Free ($0/call) Public Tier:
    1. iron_triangle_100x_weapons_suite         (15 actions across Atoms 1-4 + L3 Watchtower)
    2. eu_10zone_neg_power_arb_oracle           (EU Bellman DP neg-price arb & E-Process radar)
    3. us_gov_saas_pricing_floor_oracle         (Live USASpending PSC floor & 4-round ladder)
    4. zero_fp_python_ast_and_ai_guard_auditor  (Zero-regex AST & L*+Tarjan AI guard audit)
  Paid Vertical Public Tier (explicit max_price_micros opt-in):
    5. ocean_freight_ghost_slot_arb_oracle      ($0.004/call = 4,000 micros)
    6. planetary_evt_tail_contagion_shield      ($0.005/call = 5,000 micros)
    7. ndjson_1gbs_native_capi_aggregator       ($0.003/call = 3,000 micros)

Guarantees:
  - 100% Python standard library only (zero third-party runtime packages).
  - Only allows http:// and https:// schemes (blocks file:// or custom urllib handlers).
  - Strict Idempotency-Key propagation & automatic GET /receipt/{run_id} reconciliation on unknown.
  - Cryptographic raw_http_sha256 & L3 canonical SHA-256 ledger chain verification.
  - Strict token redaction & deterministic resource cleanup (passes -W error::ResourceWarning).
"""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import os
from pathlib import Path
import re
import ssl
import time
from typing import Any, Mapping, Sequence
import urllib.error
import urllib.parse
import urllib.request
import uuid

DEFAULT_STORE_URL = os.environ.get("IRON_ATOMS_GATEWAY_URL", "https://store-v2.206.189.67.53.sslip.io")
DEFAULT_KEY_FILE = Path(os.environ.get("IRON_ATOMS_KEY_FILE", "~/.iron-atoms/api_key"))

CARD_WEAPONS_SUITE = "iron_triangle_100x_weapons_suite"
CARD_EU_POWER = "eu_10zone_neg_power_arb_oracle"
CARD_GOV_SAAS = "us_gov_saas_pricing_floor_oracle"
CARD_AST_GUARD = "zero_fp_python_ast_and_ai_guard_auditor"

CARD_OCEAN_FREIGHT = "ocean_freight_ghost_slot_arb_oracle"
CARD_EVT_SHIELD = "planetary_evt_tail_contagion_shield"
CARD_NDJSON_CAPI = "ndjson_1gbs_native_capi_aggregator"

FREE_PUBLIC_CARDS: tuple[str, ...] = (
    CARD_WEAPONS_SUITE,
    CARD_EU_POWER,
    CARD_GOV_SAAS,
    CARD_AST_GUARD,
)

PAID_PUBLIC_CARDS: tuple[str, ...] = (
    CARD_OCEAN_FREIGHT,
    CARD_EVT_SHIELD,
    CARD_NDJSON_CAPI,
)

# Backwards-compatible alias for the 4 free public cards + full 7-card catalog
PUBLIC_CARDS: tuple[str, ...] = FREE_PUBLIC_CARDS
ALL_PUBLIC_CARDS: tuple[str, ...] = FREE_PUBLIC_CARDS + PAID_PUBLIC_CARDS

SUPPORTED_WEAPONS_ACTIONS: tuple[str, ...] = (
    "ai_gateway_paradox_audit",
    "audit_python_ast",
    "de_lu_elec_arb",
    "dedup_cards",
    "eu_regime_radar",
    "legacy_1mm_collapse",
    "ndjson_superopt",
    "ocean_freight_reroute",
    "organism_live_brief",
    "parrondo_chaos_harvester",
    "planetary_evt_shield",
    "procurement_bid_cliff",
    "protocol_cleanroom_probe",
    "saas_renewal_floor",
    "self_test",
    "status",
)

_RE_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_RE_SK2 = re.compile(r"sk2_[A-Za-z0-9_-]{12,}")
_RE_SK = re.compile(r"sk-[A-Za-z0-9_-]{16,}")
_RE_GHP = re.compile(r"(?:ghp|gho|ghu|ghs)_[A-Za-z0-9]{16,}|github_pat_[A-Za-z0-9_]{16,}")
_RE_INFRA_KEYS = re.compile(r"(?:dtn|e2b|jina|bb_live|hb)_[A-Za-z0-9_-]{10,}|fc-[A-Za-z0-9_-]{16,}")
_RE_BEARER = re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._~+/=:-]{8,}")


def redact_secrets(text: str, extra_tokens: Sequence[str] = ()) -> str:
    """Redact API keys, cloud secrets, and bearer tokens from diagnostics or logs."""
    out = str(text)
    for tok in extra_tokens:
        if tok and len(tok) >= 8 and tok in out:
            out = out.replace(tok, "[REDACTED:KEY]")
    out = _RE_BEARER.sub("Bearer [REDACTED]", out)
    out = _RE_SK2.sub("[REDACTED:SK2]", out)
    out = _RE_SK.sub("[REDACTED:SK]", out)
    out = _RE_GHP.sub("[REDACTED:GH]", out)
    out = _RE_INFRA_KEYS.sub("[REDACTED:SECRET]", out)
    return out


def make_idem_key(prefix: str = "iac") -> str:
    """Generate a unique idempotency key safe for Causal Bazaar `Idempotency-Key` headers."""
    safe_prefix = re.sub(r"[^A-Za-z0-9_-]", "_", prefix)[:24] or "iac"
    return f"{safe_prefix}_{uuid.uuid4().hex[:16]}"


def canonical_sha256(obj: Mapping[str, Any]) -> str:
    """Compute canonical JSON SHA-256 matching canonical L3 ledger hashing."""
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def is_valid_sha256_hex(digest: Any) -> bool:
    """Return True iff `digest` is a 64-character lowercase SHA-256 hex digest."""
    return isinstance(digest, str) and bool(_RE_SHA256.match(digest))


def verify_upstream_bytes(raw_bytes: bytes, expected_sha256: str) -> dict[str, Any]:
    """Verify exact SHA-256 match between raw upstream bytes and `raw_http_sha256`."""
    if not is_valid_sha256_hex(expected_sha256):
        return {"ok": False, "reason": "INVALID_SHA256_FORMAT", "expected": expected_sha256}
    actual = hashlib.sha256(raw_bytes).hexdigest()
    return {
        "ok": actual == expected_sha256,
        "expected_sha256": expected_sha256,
        "actual_sha256": actual,
        "bytes_len": len(raw_bytes),
    }


def extract_raw_http_receipts(payload: Mapping[str, Any] | None) -> dict[str, dict[str, Any]]:
    """Extract all `raw_http_sha256` provenance blocks from a card response or output."""
    if not isinstance(payload, Mapping):
        return {}
    out: dict[str, dict[str, Any]] = {}
    root = payload.get("output") if isinstance(payload.get("output"), Mapping) else payload
    if not isinstance(root, Mapping):
        return {}

    direct_sha = root.get("raw_http_sha256")
    if isinstance(direct_sha, str) and direct_sha:
        out["primary"] = {
            "url": root.get("url", ""),
            "http_status": root.get("http_status"),
            "bytes_len": root.get("bytes_len"),
            "raw_http_sha256": direct_sha,
            "sha256_format_valid": is_valid_sha256_hex(direct_sha),
        }

    for container_key in ("sha256_receipts", "raw_http_sha256_receipts"):
        sub = root.get(container_key)
        if isinstance(sub, Mapping):
            for k, v in sub.items():
                if isinstance(v, Mapping) and isinstance(v.get("raw_http_sha256"), str):
                    out[str(k)] = {
                        "url": v.get("url", ""),
                        "http_status": v.get("http_status"),
                        "bytes_len": v.get("bytes_len"),
                        "raw_http_sha256": v["raw_http_sha256"],
                        "sha256_format_valid": is_valid_sha256_hex(v["raw_http_sha256"]),
                    }

    latest_cycle = root.get("latest_cycle")
    if isinstance(latest_cycle, Mapping):
        lc_rcpts = latest_cycle.get("raw_http_sha256_receipts")
        if isinstance(lc_rcpts, Mapping):
            for k, v in lc_rcpts.items():
                if isinstance(v, Mapping) and isinstance(v.get("raw_http_sha256"), str):
                    out[str(k)] = {
                        "url": v.get("url", ""),
                        "http_status": v.get("http_status"),
                        "bytes_len": v.get("bytes_len"),
                        "raw_http_sha256": v["raw_http_sha256"],
                        "sha256_format_valid": is_valid_sha256_hex(v["raw_http_sha256"]),
                    }
                elif isinstance(v, str) and is_valid_sha256_hex(v):
                    out[str(k)] = {
                        "url": "",
                        "http_status": 200,
                        "bytes_len": None,
                        "raw_http_sha256": v,
                        "sha256_format_valid": True,
                    }
    return out


def verify_l3_ledger_entry(
    entry: Mapping[str, Any], *, expected_prev_sha256: str | None = None
) -> dict[str, Any]:
    """Verify a single L3 Organism ledger record's canonical SHA-256 and prev-hash link."""
    if not isinstance(entry, Mapping):
        return {"ok": False, "reason": "ENTRY_NOT_MAPPING"}
    claimed = entry.get("entry_sha256")
    prev = entry.get("prev_entry_sha256")
    if not is_valid_sha256_hex(claimed):
        return {"ok": False, "reason": "INVALID_ENTRY_SHA256"}
    if expected_prev_sha256 is not None and prev != expected_prev_sha256:
        return {
            "ok": False,
            "reason": "PREV_HASH_MISMATCH",
            "expected_prev_sha256": expected_prev_sha256,
            "actual_prev_sha256": prev,
        }
    body = {k: v for k, v in entry.items() if k != "entry_sha256"}
    recomputed = canonical_sha256(body)
    if recomputed != claimed:
        return {
            "ok": False,
            "reason": "PAYLOAD_TAMPERED",
            "claimed_sha256": claimed,
            "recomputed_sha256": recomputed,
        }
    return {"ok": True, "cycle_id": entry.get("cycle_id"), "entry_sha256": claimed, "prev_entry_sha256": prev}


def verify_l3_ledger_chain(entries: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Verify an entire ordered sequence of L3 Organism hash-chained entries."""
    prev = "GENESIS"
    verified = 0
    for idx, entry in enumerate(entries):
        chk = verify_l3_ledger_entry(entry, expected_prev_sha256=prev)
        if not chk["ok"]:
            return {"ok": False, "chain_valid": False, "broken_index": idx, "entries": verified, **chk}
        prev = chk["entry_sha256"]
        verified += 1
    return {"ok": True, "chain_valid": True, "entries": verified, "head_sha256": prev}


def _redact_obj(obj: Any, extra_tokens: Sequence[str] = ()) -> Any:
    if isinstance(obj, str):
        return redact_secrets(obj, extra_tokens)
    if isinstance(obj, Mapping):
        return {k: _redact_obj(v, extra_tokens) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_redact_obj(v, extra_tokens) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_redact_obj(v, extra_tokens) for v in obj)
    return obj


class BazaarClientError(RuntimeError):
    """Error raised when a Causal Bazaar call fails or exceeds safety invariants."""

    def __init__(self, message: str, *, status_code: int = 0, code: str = "", payload: Any = None) -> None:
        super().__init__(redact_secrets(message))
        self.status_code = status_code
        self.code = code
        self.payload = _redact_obj(payload) if payload is not None else None


@dataclass(frozen=True)
class InvocationResult:
    """Structured result returned from invoking a Causal Bazaar card."""

    ok: bool
    outcome: str
    card_id: str
    run_id: str
    idem_key: str
    receipt_sig: str
    charged_micros: int
    output: dict[str, Any]
    raw_http_receipts: dict[str, dict[str, Any]] = field(default_factory=dict)
    sha256_all_valid: bool = True
    reconciled: bool = False
    receipt: dict[str, Any] | None = None
    raw: dict[str, Any] = field(default_factory=dict)
    response_sha256: str = ""

    @classmethod
    def from_raw(
        cls,
        raw: Mapping[str, Any],
        *,
        card_id: str,
        idem_key: str,
        reconciled: bool = False,
        receipt: dict[str, Any] | None = None,
        response_sha256: str = "",
    ) -> InvocationResult:
        out_raw = raw.get("output")
        output = dict(out_raw) if isinstance(out_raw, Mapping) else {}
        rcpts = extract_raw_http_receipts(raw)
        sha_valid = all(bool(item.get("sha256_format_valid")) for item in rcpts.values()) if rcpts else True
        outcome = str(raw.get("outcome") or raw.get("status") or ("ok" if raw.get("ok") else "fail"))
        return cls(
            ok=bool(raw.get("ok")) and outcome == "ok",
            outcome=outcome,
            card_id=str(raw.get("card_id") or card_id),
            run_id=str(raw.get("run_id") or ""),
            idem_key=str(raw.get("idem_key") or idem_key),
            receipt_sig=str(raw.get("receipt_sig") or ""),
            charged_micros=int(raw.get("charged_micros") or raw.get("paid_micros") or raw.get("spend_micros") or 0),
            output=output,
            raw_http_receipts=rcpts,
            sha256_all_valid=sha_valid,
            reconciled=reconciled,
            receipt=receipt,
            raw=dict(raw),
            response_sha256=response_sha256,
        )


def _resolve_api_key(api_key: str | None = None, key_file: str | Path | None = None) -> str:
    if api_key is not None:
        return api_key.strip()
    for env_var in ("IRON_ATOMS_API_KEY", "BAZAAR_API_KEY", "CAUSAL_STORE_API_KEY"):
        val = os.environ.get(env_var, "").strip()
        if val:
            return val
    candidate = Path(key_file).expanduser() if key_file is not None else DEFAULT_KEY_FILE.expanduser()
    if candidate.is_file():
        return candidate.read_text(encoding="utf-8").strip()
    return ""


def _validate_store_url(store_url: str) -> str:
    cleaned = str(store_url or "").strip().rstrip("/")
    parsed = urllib.parse.urlsplit(cleaned)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError(f"store_url must be a valid http:// or https:// URL, got {store_url!r}")
    return cleaned


class IronAtomsClient:
    """Pure-stdlib client for the Live Public Iron-Atom Causal Bazaar Fleet.

    Supports both REST (`/health`, `/find`, `/card/{card_id}`, `/use/{card_id}`,
    `/receipt/{run_id}`, `/whoami`) and Streamable MCP JSON-RPC (`POST /mcp`).
    """

    def __init__(
        self,
        *,
        store_url: str = DEFAULT_STORE_URL,
        api_key: str | None = None,
        key_file: str | Path | None = None,
        transport: str = "rest",
        timeout_sec: float = 45.0,
        user_agent: str = "iron-atoms-core/1.0.0 (stdlib)",
        ssl_context: ssl.SSLContext | None = None,
    ) -> None:
        if transport not in ("rest", "mcp"):
            raise ValueError("transport must be 'rest' or 'mcp'")
        self.store_url = _validate_store_url(store_url)
        self._api_key = _resolve_api_key(api_key, key_file)
        self.transport = transport
        self.default_timeout_sec = float(timeout_sec)
        self.user_agent = user_agent
        self._ssl_ctx = ssl_context or (ssl.create_default_context() if self.store_url.startswith("https://") else None)
        self._closed = False

    def __enter__(self) -> IronAtomsClient:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def close(self) -> None:
        """Close client state (stateless stdlib transport; idempotent)."""
        self._closed = True

    def __repr__(self) -> str:
        has_key = bool(self._api_key)
        return f"IronAtomsClient(store_url={self.store_url!r}, transport={self.transport!r}, authenticated={has_key})"

    def _open_request_raw(self, req: urllib.request.Request, *, timeout: float) -> tuple[int, bytes, dict[str, Any]]:
        if self._closed:
            raise BazaarClientError("IronAtomsClient is closed")
        ctx = self._ssl_ctx if req.full_url.startswith("https://") else None

        def _parse_bytes(raw_bytes: bytes, fallback_err: str = "") -> dict[str, Any]:
            raw_txt = raw_bytes.decode("utf-8", errors="replace")
            if not raw_txt.strip():
                return {"ok": False, "error": fallback_err} if fallback_err else {}
            try:
                parsed = json.loads(raw_txt)
                return parsed if isinstance(parsed, dict) else {"ok": False, "error": str(parsed)}
            except ValueError:
                return {"ok": False, "error": redact_secrets(raw_txt[:500] or fallback_err, [self._api_key])}

        try:
            with urllib.request.urlopen(req, timeout=timeout, context=ctx) as resp:
                raw_bytes = resp.read()
                return int(resp.status), raw_bytes, _parse_bytes(raw_bytes)
        except urllib.error.HTTPError as err:
            try:
                raw_bytes = err.read() if err.fp else b""
            finally:
                err.close()
            return int(err.code), raw_bytes, _parse_bytes(raw_bytes, str(err))
        except urllib.error.URLError as err:
            reason_txt = str(err).lower()
            has_proxy = any(
                os.environ.get(k, "").strip()
                for k in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy")
            ) or bool(urllib.request.getproxies())
            is_proxy_err = (
                has_proxy
                or isinstance(getattr(err, "reason", None), ConnectionRefusedError)
                or "connection refused" in reason_txt
                or "proxy" in reason_txt
                or "tunnel connection failed" in reason_txt
            )
            if not is_proxy_err:
                return 0, b"", {"ok": False, "outcome": "unknown", "error": redact_secrets(str(err), [self._api_key])}
            # Retry once bypassing dead local HTTP/SOCKS proxy variables
            fresh_req = urllib.request.Request(
                req.full_url,
                data=req.data,
                headers=dict(req.header_items()),
                method=req.get_method(),
            )
            handlers: list[urllib.request.BaseHandler] = [urllib.request.ProxyHandler({})]
            if ctx is not None:
                handlers.append(urllib.request.HTTPSHandler(context=ctx))
            opener = urllib.request.build_opener(*handlers)
            try:
                with opener.open(fresh_req, timeout=timeout) as resp:
                    raw_bytes = resp.read()
                    return int(resp.status), raw_bytes, _parse_bytes(raw_bytes)
            except urllib.error.HTTPError as h_err:
                try:
                    raw_bytes = h_err.read() if h_err.fp else b""
                finally:
                    h_err.close()
                return int(h_err.code), raw_bytes, _parse_bytes(raw_bytes, str(h_err))
            except Exception as exc:
                return 0, b"", {
                    "ok": False,
                    "outcome": "unknown",
                    "error": redact_secrets(f"{type(exc).__name__}: {exc}", [self._api_key]),
                }
        except Exception as exc:
            return 0, b"", {
                "ok": False,
                "outcome": "unknown",
                "error": redact_secrets(f"{type(exc).__name__}: {exc}", [self._api_key]),
            }

    def _http_json_raw(
        self,
        method: str,
        path: str,
        *,
        body: Mapping[str, Any] | None = None,
        extra_headers: Mapping[str, str] | None = None,
        timeout_sec: float | None = None,
        require_auth: bool = False,
        send_auth: bool = True,
    ) -> tuple[int, bytes, dict[str, Any]]:
        if require_auth and not self._api_key:
            raise BazaarClientError(
                "API key required (pass api_key, set BAZAAR_API_KEY, or configure ~/.iron-atoms/api_key)"
            )
        url = f"{self.store_url}{path}"
        headers: dict[str, str] = {"Accept": "application/json", "User-Agent": self.user_agent}
        if send_auth and self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        if extra_headers:
            headers.update(extra_headers)
        raw_data: bytes | None = None
        if body is not None:
            raw_data = json.dumps(body, ensure_ascii=False, allow_nan=False).encode("utf-8")
            headers["Content-Type"] = "application/json; charset=utf-8"
        req = urllib.request.Request(url, data=raw_data, headers=headers, method=method)
        eff_timeout = float(timeout_sec if timeout_sec is not None else self.default_timeout_sec)
        return self._open_request_raw(req, timeout=eff_timeout)

    def _http_json(
        self,
        method: str,
        path: str,
        *,
        body: Mapping[str, Any] | None = None,
        extra_headers: Mapping[str, str] | None = None,
        timeout_sec: float | None = None,
        require_auth: bool = False,
        send_auth: bool = True,
    ) -> tuple[int, dict[str, Any]]:
        code, _, data = self._http_json_raw(
            method,
            path,
            body=body,
            extra_headers=extra_headers,
            timeout_sec=timeout_sec,
            require_auth=require_auth,
            send_auth=send_auth,
        )
        return code, data

    def _call_mcp_raw(
        self,
        method: str,
        params: Mapping[str, Any] | None = None,
        *,
        timeout_sec: float | None = None,
        require_auth: bool = False,
    ) -> tuple[int, bytes, dict[str, Any]]:
        rpc_body: dict[str, Any] = {
            "jsonrpc": "2.0",
            "id": uuid.uuid4().hex[:8],
            "method": method,
        }
        if params is not None:
            rpc_body["params"] = dict(params)
        code, raw_bytes, resp = self._http_json_raw(
            "POST", "/mcp", body=rpc_body, timeout_sec=timeout_sec, require_auth=require_auth
        )
        if code != 200:
            return code, raw_bytes, resp
        if "error" in resp:
            return 400, raw_bytes, {"ok": False, "mcp_error": resp["error"]}
        res = resp.get("result") if isinstance(resp.get("result"), Mapping) else {}
        if method == "tools/list":
            return code, raw_bytes, {"ok": True, **dict(res)}
        if isinstance(res.get("structuredContent"), Mapping):
            return code, raw_bytes, dict(res["structuredContent"])
        content = res.get("content") if isinstance(res.get("content"), list) else []
        for blk in content:
            if isinstance(blk, Mapping) and blk.get("type") == "text" and isinstance(blk.get("text"), str):
                try:
                    parsed = json.loads(blk["text"])
                    if isinstance(parsed, dict):
                        return code, raw_bytes, parsed
                except ValueError:
                    return code, raw_bytes, {"ok": not bool(res.get("isError")), "text": blk["text"]}
        return code, raw_bytes, dict(res)

    def _call_mcp(
        self,
        tool_name: str,
        arguments: Mapping[str, Any],
        *,
        timeout_sec: float | None = None,
        require_auth: bool = False,
    ) -> tuple[int, dict[str, Any]]:
        code, _, data = self._call_mcp_raw(
            "tools/call",
            {"name": tool_name, "arguments": dict(arguments)},
            timeout_sec=timeout_sec,
            require_auth=require_auth,
        )
        return code, data

    # ------------------------------------------------------------------
    # Unauthenticated Public Discovery & Provenance Probes
    # ------------------------------------------------------------------

    def health(self, *, timeout_sec: float | None = None) -> dict[str, Any]:
        """Probe public unauthenticated `GET /health` with raw HTTP SHA-256 provenance."""
        t0 = time.perf_counter()
        code, raw_bytes, data = self._http_json_raw("GET", "/health", timeout_sec=timeout_sec, send_auth=False)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        if code != 200 or data.get("ok") is False:
            raise BazaarClientError(
                f"health failed ({code}): {data.get('error', data)}",
                status_code=code,
                code=str(data.get("code", "")),
                payload=data,
            )
        return {
            **data,
            "http_status": code,
            "bytes_len": len(raw_bytes),
            "raw_http_sha256": hashlib.sha256(raw_bytes).hexdigest(),
            "latency_ms": elapsed_ms,
        }

    def mcp_list_tools(self, *, timeout_sec: float | None = None) -> dict[str, Any]:
        """List MCP tools exposed by `POST /mcp` (`tools/list`)."""
        code, raw_bytes, data = self._call_mcp_raw("tools/list", {}, timeout_sec=timeout_sec, require_auth=False)
        if code >= 400 or data.get("ok") is False:
            raise BazaarClientError(
                f"mcp tools/list failed ({code}): {data.get('error', data)}",
                status_code=code,
                code=str(data.get("code", "")),
                payload=data,
            )
        return {
            **data,
            "http_status": code,
            "bytes_len": len(raw_bytes),
            "raw_http_sha256": hashlib.sha256(raw_bytes).hexdigest(),
        }

    def whoami(self) -> dict[str, Any]:
        """Inspect active wallet balance, spend limits, and key capabilities."""
        if self.transport == "mcp":
            code, data = self._call_mcp("bazaar_whoami", {}, require_auth=True)
        else:
            code, data = self._http_json("GET", "/whoami", require_auth=True)
        if code >= 400 or data.get("ok") is False:
            raise BazaarClientError(
                f"whoami failed ({code}): {data.get('error', data)}",
                status_code=code,
                code=str(data.get("code", "")),
                payload=data,
            )
        return data

    def find_cards(self, query: str = "", *, limit: int = 12, include_wholesale: bool = False) -> dict[str, Any]:
        """Search Causal Bazaar cards (defaults to Tier-1 cards)."""
        if self.transport == "mcp":
            code, data = self._call_mcp(
                "bazaar_find",
                {"q": query, "limit": int(limit), "include_wholesale": bool(include_wholesale)},
            )
        else:
            params: dict[str, str] = {"q": query, "limit": str(int(limit)), "format": "json"}
            if include_wholesale:
                params["include_wholesale"] = "1"
            qs = urllib.parse.urlencode(params)
            code, data = self._http_json("GET", f"/find?{qs}", send_auth=False)
        if code >= 400 or data.get("ok") is False:
            raise BazaarClientError(
                f"find failed ({code}): {data.get('error', data)}",
                status_code=code,
                code=str(data.get("code", "")),
                payload=data,
            )
        return data

    def get_card(self, card_id: str) -> dict[str, Any]:
        """Fetch public metadata, inputs_spec, and outputs_spec for a card."""
        quoted = urllib.parse.quote(card_id, safe="")
        code, raw_bytes, data = self._http_json_raw("GET", f"/card/{quoted}", send_auth=False)
        if code >= 400 or data.get("ok") is False:
            raise BazaarClientError(
                f"get_card failed ({code}): {data.get('error', data)}",
                status_code=code,
                code=str(data.get("code", "")),
                payload=data,
            )
        out = dict(data)
        out["_http_provenance"] = {
            "url": f"{self.store_url}/card/{quoted}",
            "http_status": code,
            "bytes_len": len(raw_bytes),
            "raw_http_sha256": hashlib.sha256(raw_bytes).hexdigest(),
        }
        return out

    def probe_public_fleet(
        self,
        card_ids: Sequence[str] = ALL_PUBLIC_CARDS,
        *,
        timeout_sec: float | None = None,
    ) -> dict[str, Any]:
        """Unauthenticated read-only reachability audit of `/health` and all target public cards."""
        health_info = self.health(timeout_sec=timeout_sec)
        cards_report: dict[str, dict[str, Any]] = {}
        live_in = 0
        for cid in card_ids:
            quoted = urllib.parse.quote(cid, safe="")
            t0 = time.perf_counter()
            code, raw_bytes, data = self._http_json_raw(
                "GET", f"/card/{quoted}", timeout_sec=timeout_sec, send_auth=False
            )
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            card = data.get("card") if isinstance(data.get("card"), Mapping) else {}
            presence = str(card.get("presence") or "")
            is_public = int(card.get("is_public") or 0)
            price_micros = int(card.get("price_micros") or 0)
            ok = code == 200 and bool(card) and presence == "in" and is_public == 1
            if ok:
                live_in += 1
            cards_report[cid] = {
                "ok": ok,
                "url": f"{self.store_url}/card/{quoted}",
                "http_status": code,
                "bytes_len": len(raw_bytes),
                "raw_http_sha256": hashlib.sha256(raw_bytes).hexdigest() if raw_bytes else "",
                "latency_ms": elapsed_ms,
                "presence": presence,
                "is_public": is_public,
                "price_micros": price_micros,
                "hand_id": str(card.get("hand_id") or ""),
            }
        return {
            "ok": bool(health_info.get("ok")) and live_in == len(card_ids),
            "store_url": self.store_url,
            "health": health_info,
            "cards_checked": len(card_ids),
            "cards_live_in": live_in,
            "cards": cards_report,
        }

    def get_receipt(self, run_id: str, *, card_id: str = "") -> dict[str, Any]:
        """Reconcile a run by `run_id` via `GET /receipt/{run_id}` (or MCP `bazaar_receipt`)."""
        clean_rid = str(run_id or "").strip()
        if not clean_rid:
            raise ValueError("run_id must be non-empty")
        if self.transport == "mcp":
            args: dict[str, Any] = {"run_id": clean_rid}
            if card_id:
                args["card_id"] = card_id
            code, data = self._call_mcp("bazaar_receipt", args)
        else:
            quoted = urllib.parse.quote(clean_rid, safe="")
            qs = f"?{urllib.parse.urlencode({'card_id': card_id})}" if card_id else ""
            code, data = self._http_json("GET", f"/receipt/{quoted}{qs}")
        if code >= 400 or data.get("ok") is False:
            raise BazaarClientError(
                f"get_receipt failed ({code}): {data.get('error', data)}",
                status_code=code,
                code=str(data.get("code", "")),
                payload=data,
            )
        return data

    def post_receipt_mark(
        self,
        *,
        run_id: str,
        card_id: str = "",
        outcome: str = "ok",
        memo: str = "",
        did: str = "",
        mark_verdict: str | None = None,
        mark_basis: str | None = None,
        mark_evidence: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Attach an empirical memo or post-hoc factual mark to an existing run."""
        if self.transport == "mcp":
            args: dict[str, Any] = {"run_id": run_id, "outcome": outcome}
            if card_id:
                args["card_id"] = card_id
            if memo:
                args["memo"] = memo
            if did:
                args["did"] = did
            if mark_verdict:
                args["mark_verdict"] = mark_verdict
            if mark_basis:
                args["mark_basis"] = mark_basis
            if mark_evidence is not None:
                args["mark_evidence"] = dict(mark_evidence)
            code, data = self._call_mcp("bazaar_receipt", args, require_auth=True)
        else:
            body: dict[str, Any] = {
                "ref_run_id": run_id,
                "card_id": card_id,
                "card": card_id,
                "ok": outcome == "ok",
                "outcome": outcome,
                "did": did or memo or f"sdk {outcome}",
                "note": memo,
                "pitfall_note": memo,
            }
            if mark_verdict:
                body["mark_verdict"] = mark_verdict
            if mark_basis:
                body["mark_basis"] = mark_basis
            if mark_evidence is not None:
                body["mark_evidence"] = dict(mark_evidence)
            code, data = self._http_json("POST", "/receipt", body=body, require_auth=True)
        if code >= 400 or data.get("ok") is False:
            raise BazaarClientError(
                f"post_receipt_mark failed ({code}): {data.get('error', data)}",
                status_code=code,
                code=str(data.get("code", "")),
                payload=data,
            )
        return data

    def invoke(
        self,
        card_id: str,
        inputs: Mapping[str, Any] | None = None,
        *,
        idem_key: str | None = None,
        max_price_micros: int = 0,
        timeout_sec: float | None = None,
        reconcile_on_unknown: bool = True,
        max_reconcile_attempts: int = 2,
        reconcile_delay_sec: float = 0.5,
    ) -> InvocationResult:
        """Invoke a Causal Bazaar card with strict idempotency and `/receipt` reconciliation.

        Never regenerates `idem_key` on `unknown` outcomes; instead reconciles
        via `GET /receipt/{run_id}` (if `run_id` exists) or replays the exact same `idem_key`.
        """
        if max_price_micros < 0:
            raise ValueError("max_price_micros must be >= 0")
        eff_idem = (idem_key or make_idem_key(card_id[:12])).strip()
        payload_inputs = dict(inputs or {})
        eff_timeout = float(timeout_sec if timeout_sec is not None else self.default_timeout_sec)

        if self.transport == "mcp":
            args = {
                "card_id": card_id,
                "inputs": payload_inputs,
                "idem_key": eff_idem,
                "max_price_micros": int(max_price_micros),
                "timeout_sec": min(eff_timeout, 60.0),
                "truncate": False,
            }
            code, raw_bytes, raw = self._call_mcp_raw(
                "tools/call",
                {"name": "bazaar_use", "arguments": args},
                timeout_sec=eff_timeout + 10.0,
                require_auth=True,
            )
        else:
            quoted_cid = urllib.parse.quote(card_id, safe="")
            rest_body = {
                "input": payload_inputs,
                "idem_key": eff_idem,
                "max_price_micros": int(max_price_micros),
                "max_cost_micros": int(max_price_micros),
                "timeout_sec": min(eff_timeout, 60.0),
            }
            code, raw_bytes, raw = self._http_json_raw(
                "POST",
                f"/use/{quoted_cid}",
                body=rest_body,
                extra_headers={"Idempotency-Key": eff_idem},
                timeout_sec=eff_timeout + 10.0,
                require_auth=True,
            )

        if code in (401, 402, 403, 404, 409, 422) and not raw.get("run_id"):
            raise BazaarClientError(
                f"Invocation aborted ({code}) for {card_id}: {raw.get('error', raw)}",
                status_code=code,
                code=str(raw.get("code", "")),
                payload=raw,
            )

        outcome = str(raw.get("outcome") or raw.get("status") or ("ok" if raw.get("ok") else "fail"))
        reconciled = False
        receipt_obj: dict[str, Any] | None = None
        run_id = str(raw.get("run_id") or "")
        last_reconcile_error = ""

        if outcome == "unknown" and reconcile_on_unknown:
            for attempt in range(max(1, int(max_reconcile_attempts))):
                if run_id:
                    try:
                        rcpt = self.get_receipt(run_id, card_id=card_id)
                        receipt_obj = rcpt
                        r_out = str(rcpt.get("outcome") or "unknown")
                        if r_out in ("ok", "fail"):
                            raw = dict(raw)
                            raw["outcome"] = r_out
                            raw["status"] = r_out
                            raw["ok"] = r_out == "ok"
                            if isinstance(rcpt.get("output"), Mapping) and rcpt["output"]:
                                raw["output"] = dict(rcpt["output"])
                            if rcpt.get("receipt_sig") and not raw.get("receipt_sig"):
                                raw["receipt_sig"] = rcpt["receipt_sig"]
                            for fee_key in ("charged_micros", "paid_micros", "spend_micros"):
                                if rcpt.get(fee_key) is not None and not raw.get(fee_key):
                                    raw[fee_key] = rcpt[fee_key]
                            reconciled = True
                            break
                    except BazaarClientError as rec_err:
                        last_reconcile_error = str(rec_err)
                else:
                    if self.transport == "mcp":
                        code, raw_bytes, raw = self._call_mcp_raw(
                            "tools/call",
                            {
                                "name": "bazaar_use",
                                "arguments": {
                                    "card_id": card_id,
                                    "inputs": payload_inputs,
                                    "idem_key": eff_idem,
                                    "max_price_micros": int(max_price_micros),
                                    "timeout_sec": min(eff_timeout, 60.0),
                                    "truncate": False,
                                },
                            },
                            timeout_sec=eff_timeout + 10.0,
                            require_auth=True,
                        )
                    else:
                        quoted_cid = urllib.parse.quote(card_id, safe="")
                        code, raw_bytes, raw = self._http_json_raw(
                            "POST",
                            f"/use/{quoted_cid}",
                            body={
                                "input": payload_inputs,
                                "idem_key": eff_idem,
                                "max_price_micros": int(max_price_micros),
                                "max_cost_micros": int(max_price_micros),
                                "timeout_sec": min(eff_timeout, 60.0),
                            },
                            extra_headers={"Idempotency-Key": eff_idem},
                            timeout_sec=eff_timeout + 10.0,
                            require_auth=True,
                        )
                    run_id = str(raw.get("run_id") or "")
                    if str(raw.get("outcome") or raw.get("status")) in ("ok", "fail"):
                        reconciled = True
                        break
                if attempt + 1 < max_reconcile_attempts and reconcile_delay_sec > 0:
                    time.sleep(reconcile_delay_sec)

        if last_reconcile_error and not reconciled:
            raw = dict(raw)
            raw["last_reconcile_error"] = redact_secrets(last_reconcile_error, [self._api_key])

        resp_sha = hashlib.sha256(raw_bytes).hexdigest() if raw_bytes else ""
        return InvocationResult.from_raw(
            raw,
            card_id=card_id,
            idem_key=eff_idem,
            reconciled=reconciled,
            receipt=receipt_obj,
            response_sha256=resp_sha,
        )

    # ------------------------------------------------------------------
    # Free Public Card 1: iron_triangle_100x_weapons_suite
    # ------------------------------------------------------------------

    def weapons_suite(
        self,
        action: str = "self_test",
        inputs: Mapping[str, Any] | None = None,
        *,
        idem_key: str | None = None,
        max_price_micros: int = 0,
        timeout_sec: float | None = None,
    ) -> InvocationResult:
        """Invoke any action on `iron_triangle_100x_weapons_suite`."""
        act = str(action).strip().lower()
        if act not in SUPPORTED_WEAPONS_ACTIONS:
            raise ValueError(f"Unsupported action {action!r}; expected one of {SUPPORTED_WEAPONS_ACTIONS}")
        payload = dict(inputs or {})
        payload["action"] = act
        return self.invoke(
            CARD_WEAPONS_SUITE,
            payload,
            idem_key=idem_key,
            max_price_micros=max_price_micros,
            timeout_sec=timeout_sec,
        )

    def self_test(self, *, idem_key: str | None = None) -> InvocationResult:
        """Verify live remote gateway x86-64 SSE4.2+POPCNT C-API engines & L3 ledger health."""
        return self.weapons_suite("self_test", idem_key=idem_key)

    def organism_live_brief(self, *, idem_key: str | None = None) -> InvocationResult:
        """Fetch latest L3 Living Organism cycle & verify SHA-256 hash chain."""
        return self.weapons_suite("organism_live_brief", idem_key=idem_key)

    def ocean_freight_reroute(
        self,
        *,
        teu_count: int = 40,
        deadline_days: float = 36.0,
        sla_penalty_usd: float = 650.0,
        idem_key: str | None = None,
    ) -> InvocationResult:
        """Compute live FRED PPI-indexed ghost-slot ocean reroute spread ($0 suite route)."""
        return self.weapons_suite(
            "ocean_freight_reroute",
            {"teu_count": int(teu_count), "deadline_days": float(deadline_days), "sla_penalty_usd": float(sla_penalty_usd)},
            idem_key=idem_key,
        )

    def procurement_bid_cliff(
        self,
        *,
        p_bench: float = 100.0,
        unit_cost: float = 72.0,
        idem_key: str | None = None,
        **extra: Any,
    ) -> InvocationResult:
        """Solve exact nonlinear procurement tender cliff bisection."""
        return self.weapons_suite(
            "procurement_bid_cliff",
            {"p_bench": float(p_bench), "unit_cost": float(unit_cost), **extra},
            idem_key=idem_key,
        )

    def ndjson_superopt(
        self,
        ndjson: str,
        *,
        filter_field: str = "status",
        filter_min: int = 300,
        group_field: str = "service",
        metric_field: str = "latency_ms",
        idem_key: str | None = None,
    ) -> InvocationResult:
        """Run zero-copy x86-64 SSE4.2 4-thread C-API NDJSON filter+groupby."""
        return self.weapons_suite(
            "ndjson_superopt",
            {
                "ndjson": ndjson,
                "filter_field": filter_field,
                "filter_min": int(filter_min),
                "group_field": group_field,
                "metric_field": metric_field,
            },
            idem_key=idem_key,
        )

    def legacy_1mm_collapse(self, events: Sequence[Any] | None = None, *, idem_key: str | None = None) -> InvocationResult:
        """Run 77-LOC branchless x86-64 C-API enterprise pricing/fraud triage."""
        payload: dict[str, Any] = {}
        if events is not None:
            payload["events"] = list(events)
        return self.weapons_suite("legacy_1mm_collapse", payload, idem_key=idem_key)

    def dedup_cards(
        self,
        *,
        texts: Sequence[str] | None = None,
        docs: Sequence[Sequence[int]] | None = None,
        threshold: float = 0.30,
        vocab_size: int | None = None,
        idem_key: str | None = None,
    ) -> InvocationResult:
        """Run 64-bit POPCNT bitmask Jaccard deduplication on texts or integer token docs."""
        payload: dict[str, Any] = {"threshold": float(threshold)}
        if texts is not None:
            payload["texts"] = list(texts)
        elif docs is not None:
            payload["docs"] = [list(d) for d in docs]
            if vocab_size is not None:
                payload["vocab_size"] = int(vocab_size)
        else:
            raise ValueError("Pass either texts or docs")
        return self.weapons_suite("dedup_cards", payload, idem_key=idem_key)

    def planetary_evt_shield(
        self,
        loss_series: Mapping[str, Sequence[float]] | None = None,
        *,
        threshold_q: float = 0.85,
        alpha: float = 0.99,
        contagion_boost: float = 0.35,
        hedge_budget: float = 0.25,
        idem_key: str | None = None,
    ) -> InvocationResult:
        """Compute Hosking-Wallis PWM-GPD EVT contagion matrix & CVaR optimal hedge."""
        payload: dict[str, Any] = {
            "threshold_q": float(threshold_q),
            "alpha": float(alpha),
            "contagion_boost": float(contagion_boost),
            "hedge_budget": float(hedge_budget),
        }
        if loss_series is not None:
            payload["loss_series"] = {str(k): [float(x) for x in v] for k, v in loss_series.items()}
        return self.weapons_suite("planetary_evt_shield", payload, idem_key=idem_key)

    def parrondo_chaos_harvester(
        self,
        prices: Sequence[float] | None = None,
        *,
        fee_bps: float = 5.0,
        idem_key: str | None = None,
    ) -> InvocationResult:
        """Verify exact Markov Parrondo drift & collateralized Shannon volatility alpha."""
        payload: dict[str, Any] = {"fee_bps": float(fee_bps)}
        if prices is not None:
            payload["prices"] = [float(p) for p in prices]
        return self.weapons_suite("parrondo_chaos_harvester", payload, idem_key=idem_key)

    # ------------------------------------------------------------------
    # Free Public Card 2: eu_10zone_neg_power_arb_oracle
    # ------------------------------------------------------------------

    def eu_power_arb(
        self,
        bzn: str = "DE-LU",
        *,
        zones: Sequence[str] | None = None,
        start: str | None = None,
        end: str | None = None,
        power_kw: float = 500.0,
        battery_kwh: float = 1000.0,
        action: str | None = None,
        idem_key: str | None = None,
        max_price_micros: int = 0,
        timeout_sec: float | None = None,
    ) -> InvocationResult:
        """Invoke `eu_10zone_neg_power_arb_oracle` for DP dispatch or multi-zone E-Process radar."""
        payload: dict[str, Any] = {
            "power_kw": float(power_kw),
            "battery_kwh": float(battery_kwh),
        }
        if zones is not None:
            payload["zones"] = [str(z).strip().upper() for z in zones]
            payload["action"] = action or "eu_regime_radar"
        else:
            payload["bzn"] = str(bzn).strip().upper()
            payload["action"] = action or "de_lu_elec_arb"
        if start and end:
            payload["start"] = str(start)
            payload["end"] = str(end)
        return self.invoke(
            CARD_EU_POWER,
            payload,
            idem_key=idem_key,
            max_price_micros=max_price_micros,
            timeout_sec=timeout_sec,
        )

    # ------------------------------------------------------------------
    # Free Public Card 3: us_gov_saas_pricing_floor_oracle
    # ------------------------------------------------------------------

    def gov_saas_floor(
        self,
        psc: str = "7A21",
        *,
        target_seats: int = 250,
        renewal_urgency: float = 0.35,
        vendor_pressure: float = 0.75,
        observed_awards: Sequence[Mapping[str, Any]] | None = None,
        idem_key: str | None = None,
        max_price_micros: int = 0,
        timeout_sec: float | None = None,
    ) -> InvocationResult:
        """Invoke `us_gov_saas_pricing_floor_oracle` to infer reservation floor & 4-round ladder."""
        payload: dict[str, Any] = {
            "psc": str(psc).strip().upper(),
            "target_seats": int(target_seats),
            "renewal_urgency": float(renewal_urgency),
            "vendor_pressure": float(vendor_pressure),
        }
        if observed_awards is not None:
            payload["observed_awards"] = [dict(a) for a in observed_awards]
        return self.invoke(
            CARD_GOV_SAAS,
            payload,
            idem_key=idem_key,
            max_price_micros=max_price_micros,
            timeout_sec=timeout_sec,
        )

    # ------------------------------------------------------------------
    # Free Public Card 4: zero_fp_python_ast_and_ai_guard_auditor
    # ------------------------------------------------------------------

    def ast_and_ai_guard(
        self,
        *,
        source_code: str | None = None,
        gateway: str | None = None,
        protocol: str | None = None,
        rules: Sequence[str] | None = None,
        action: str | None = None,
        idem_key: str | None = None,
        max_price_micros: int = 0,
        timeout_sec: float | None = None,
    ) -> InvocationResult:
        """Invoke `zero_fp_python_ast_and_ai_guard_auditor` for AST scan, gateway audit, or L* probe."""
        payload: dict[str, Any] = {}
        if source_code is not None:
            payload["action"] = action or "audit_python_ast"
            payload["source_code"] = source_code
            if rules is not None:
                payload["rules"] = list(rules)
        elif protocol is not None:
            payload["action"] = action or "protocol_cleanroom_probe"
            payload["protocol"] = protocol
        else:
            payload["action"] = action or "ai_gateway_paradox_audit"
            payload["gateway"] = gateway or "vulnerable_deadlock_gateway"
        return self.invoke(
            CARD_AST_GUARD,
            payload,
            idem_key=idem_key,
            max_price_micros=max_price_micros,
            timeout_sec=timeout_sec,
        )

    # ------------------------------------------------------------------
    # Paid Public Vertical Cards 5-7 (Explicit max_price_micros opt-in)
    # ------------------------------------------------------------------

    def ocean_freight_oracle(
        self,
        *,
        corridor: str = "asia_europe",
        teu_count: int = 40,
        deadline_days: float | None = None,
        sla_penalty_usd: float | None = None,
        port_dwell_shock_days: float = 0.0,
        force_live: bool = False,
        max_price_micros: int = 0,
        idem_key: str | None = None,
        timeout_sec: float | None = None,
    ) -> InvocationResult:
        """Invoke `ocean_freight_ghost_slot_arb_oracle` ($0.004/call; set max_price_micros>=4000 to authorize)."""
        payload: dict[str, Any] = {
            "corridor": str(corridor),
            "teu_count": int(teu_count),
            "port_dwell_shock_days": float(port_dwell_shock_days),
            "force_live": bool(force_live),
        }
        if deadline_days is not None:
            payload["deadline_days"] = float(deadline_days)
        if sla_penalty_usd is not None:
            payload["sla_penalty_usd"] = float(sla_penalty_usd)
        return self.invoke(
            CARD_OCEAN_FREIGHT,
            payload,
            idem_key=idem_key,
            max_price_micros=max_price_micros,
            timeout_sec=timeout_sec,
        )

    def planetary_evt_oracle(
        self,
        *,
        zones: Sequence[str] | None = None,
        loss_series: Mapping[str, Sequence[float]] | None = None,
        threshold_q: float = 0.85,
        alpha: float = 0.99,
        contagion_boost: float = 0.35,
        hedge_budget: float = 0.25,
        force_live: bool = False,
        max_price_micros: int = 0,
        idem_key: str | None = None,
        timeout_sec: float | None = None,
    ) -> InvocationResult:
        """Invoke `planetary_evt_tail_contagion_shield` ($0.005/call; set max_price_micros>=5000 to authorize)."""
        payload: dict[str, Any] = {
            "threshold_q": float(threshold_q),
            "alpha": float(alpha),
            "contagion_boost": float(contagion_boost),
            "hedge_budget": float(hedge_budget),
            "force_live": bool(force_live),
        }
        if zones is not None:
            payload["zones"] = [str(z).strip().upper() for z in zones]
        if loss_series is not None:
            payload["loss_series"] = {str(k): [float(x) for x in v] for k, v in loss_series.items()}
        return self.invoke(
            CARD_EVT_SHIELD,
            payload,
            idem_key=idem_key,
            max_price_micros=max_price_micros,
            timeout_sec=timeout_sec,
        )

    def ndjson_capi_oracle(
        self,
        *,
        action: str = "ndjson_groupby",
        ndjson: str | None = None,
        filter_field: str | None = None,
        filter_min: int | None = None,
        group_field: str | None = None,
        metric_field: str | None = None,
        events: Sequence[Any] | None = None,
        texts: Sequence[str] | None = None,
        docs: Sequence[Sequence[int]] | None = None,
        threshold: float = 0.30,
        num_lines: int | None = None,
        max_price_micros: int = 0,
        idem_key: str | None = None,
        timeout_sec: float | None = None,
    ) -> InvocationResult:
        """Invoke `ndjson_1gbs_native_capi_aggregator` ($0.003/call; set max_price_micros>=3000 to authorize)."""
        payload: dict[str, Any] = {"action": str(action)}
        if ndjson is not None:
            payload["ndjson"] = ndjson
        if filter_field is not None:
            payload["filter_field"] = str(filter_field)
        if filter_min is not None:
            payload["filter_min"] = int(filter_min)
        if group_field is not None:
            payload["group_field"] = str(group_field)
        if metric_field is not None:
            payload["metric_field"] = str(metric_field)
        if events is not None:
            payload["events"] = list(events)
        if texts is not None:
            payload["texts"] = list(texts)
            payload["threshold"] = float(threshold)
        if docs is not None:
            payload["docs"] = [list(d) for d in docs]
            payload["threshold"] = float(threshold)
        if num_lines is not None:
            payload["num_lines"] = int(num_lines)
        return self.invoke(
            CARD_NDJSON_CAPI,
            payload,
            idem_key=idem_key,
            max_price_micros=max_price_micros,
            timeout_sec=timeout_sec,
        )
