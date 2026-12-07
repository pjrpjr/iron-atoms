"""Iron-Router: Zero-Dependency Compile-Out-Spend OpenAI-Compatible Proxy & Pareto Cost-Cliff Engine.

Drop-in 1-line cost reduction for any OpenAI-compatible SDK or AI agent:

    OPENAI_BASE_URL=http://127.0.0.1:8787/v1

Mathematical Core:
  - Live + offline-cached OpenRouter LLM & multi-cloud GPU pricing snapshot (455 LLM models + 458 GPU offers).
  - Exact O(N log N) 2D Pareto frontier (min USD/1M tokens vs max capability quality score) coupled with
    Atom 1 (`atom1_cliff_arb.bisect_cliffs`) to localize the exact piecewise cost-per-quality cliff knee.
  - Atom 4 (`atom4_stochastic_regime_core.eprocess_regime_break`) Ville anytime-valid E-Process circuit
    breaker for real-time upstream latency spikes & price-surge drift failover.
  - Strict zero-secret passthrough: caller `Authorization` / `X-API-Key` is forwarded ONLY in memory
    to the pinned HTTPS upstream (no redirects, no disk/log persistence, full redaction on errors).
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import os
import re
import ssl
import statistics
import threading
import time
from typing import Any, Callable, Mapping, Sequence
import urllib.error
import urllib.parse
import urllib.request

from .atoms.atom1_cliff_arb import atom_kernel as _atom1
from .atoms.atom4_stochastic_regime_core import atom_kernel as _atom4
from .bundle import get_asset_text
from .sdk import redact_secrets

DEFAULT_UPSTREAM_BASE_URL = "https://openrouter.ai/api/v1"
OPENROUTER_MODELS_URL = "https://openrouter.ai/api/v1/models"
MAX_REQUEST_BODY_BYTES = 16 * 1024 * 1024
MAX_UPSTREAM_RESPONSE_BYTES = 32 * 1024 * 1024
MAX_CATALOG_BYTES = 8 * 1024 * 1024
DEFAULT_REFRESH_TTL_SEC = 900.0
DEFAULT_CIRCUIT_COOLDOWN_SEC = 120.0
DEFAULT_HTTP_TIMEOUT_SEC = 60.0

_CATALOG_ALLOWLIST_HOSTS = frozenset({"openrouter.ai"})
_SENSITIVE_HEADERS = frozenset({
    "authorization",
    "x-api-key",
    "api-key",
    "cookie",
    "set-cookie",
    "proxy-authorization",
})
_HOP_BY_HOP_HEADERS = frozenset({
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailers",
    "transfer-encoding",
    "upgrade",
    "host",
    "content-length",
})
_NON_CHAT_KEYWORDS = (
    "embed",
    "rerank",
    "moderation",
    "safeguard",
    "guard",
    "whisper",
    "tts",
    "audio",
    "speech",
    "image",
    "flux",
    "dall-e",
    "sora",
    "veo",
    "music",
)
_EXCLUDED_SUFFIXES = (":free", ":batch", ":nitro", ":floor", ":extended", ":exacto", ":thinking")
_EXCLUDED_PREFIXES = ("~", "stealth/", "openrouter/")

_MODEL_ALIASES: dict[str, tuple[str, ...]] = {
    "gpt-4o": ("openai/gpt-4o", "openai/gpt-4o-2024-11-20"),
    "gpt-4o-mini": ("openai/gpt-4o-mini",),
    "gpt-4-turbo": ("openai/gpt-4o",),
    "gpt-4": ("openai/gpt-4o",),
    "gpt-5": ("openai/gpt-5", "openai/gpt-5.4", "openai/gpt-5.1"),
    "gpt-5-mini": ("openai/gpt-5-mini", "openai/gpt-5.4-mini", "openai/gpt-5-nano"),
    "o1": ("openai/o1", "openai/o3", "openai/gpt-5.6-cyber"),
    "o3": ("openai/o3", "openai/o3-mini", "openai/gpt-5.6-cyber"),
    "claude-3.5-sonnet": ("anthropic/claude-sonnet-4.6", "anthropic/claude-sonnet-4.5"),
    "claude-3-5-sonnet": ("anthropic/claude-sonnet-4.6", "anthropic/claude-sonnet-4.5"),
    "claude-sonnet-4": ("anthropic/claude-sonnet-4.6", "anthropic/claude-sonnet-4.5"),
    "claude-opus-4": ("anthropic/claude-opus-4.8", "anthropic/claude-opus-4.6"),
    "gemini-2.5-pro": ("google/gemini-2.5-pro-preview",),
    "gemini-2.5-flash": ("google/gemini-2.5-flash-lite",),
    "deepseek-chat": ("deepseek/deepseek-v4-flash", "deepseek/deepseek-chat"),
    "deepseek-reasoner": ("deepseek/deepseek-r1", "deepseek/deepseek-v4-flash"),
}

_POLICY_MIN_QUALITY: dict[str, float] = {
    "economy": 72.0,
    "balanced": 81.0,
    "coding": 85.0,
    "reasoning": 90.0,
    "frontier": 94.0,
}

_VIRTUAL_POLICIES: dict[str, str] = {
    "iron/auto": "auto",
    "iron/economy": "economy",
    "iron/balanced": "balanced",
    "iron/coding": "coding",
    "iron/reasoning": "reasoning",
    "iron/frontier": "frontier",
}

_RE_CODE_HINT = re.compile(
    r"(```|\bdef\s+\w+|\bclass\s+\w+|\bfn\s+\w+|\bSELECT\s+.+\s+FROM\b|\bimport\s+\w+|\brefactor\b|\bdebug\b|\bregex\b|\bpytest\b|\bcargo\b)",
    re.IGNORECASE,
)
_RE_REASONING_HINT = re.compile(
    r"(\bprove\b|\btheorem\b|\bformal\b|\blean\s*4\b|\bderive\b|\bstep[\s-]by[\s-]step\b|\bmathematical\b|\barbitrage\b|\bliquidation\b|\bverify\b)",
    re.IGNORECASE,
)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def validate_upstream_base_url(url: str) -> str:
    """Validate upstream OpenAI-compatible base URL (HTTPS required for non-localhost; no creds)."""
    if not isinstance(url, str) or not url.strip():
        raise ValueError("upstream_base_url must be a non-empty string")
    raw = url.strip()
    if any(ch in raw for ch in ("\r", "\n", "\t", " ", "\x00")):
        raise ValueError("upstream_base_url contains forbidden control/whitespace characters")
    parsed = urllib.parse.urlsplit(raw)
    if parsed.username or parsed.password:
        raise ValueError("credentials embedded in upstream_base_url are forbidden")
    if parsed.query or parsed.fragment:
        raise ValueError("upstream_base_url must not contain query or fragment")
    scheme = (parsed.scheme or "").lower()
    host = (parsed.hostname or "").lower()
    if not host:
        raise ValueError("upstream_base_url missing host")
    if scheme == "https":
        return raw.rstrip("/")
    if scheme == "http" and host in ("127.0.0.1", "localhost", "::1"):
        return raw.rstrip("/")
    raise ValueError(f"Refusing insecure non-HTTPS remote upstream URL: scheme={scheme!r} host={host!r}")


def _sanitize_header_value(value: Any, *, max_len: int = 256) -> str:
    """Strip CR, LF, and NUL bytes to prevent HTTP response splitting / header injection."""
    clean = str(value or "").replace("\r", "").replace("\n", "").replace("\x00", "").strip()
    return clean[:max_len]


def _close_fp_safely(fp: Any) -> None:
    if fp is not None and hasattr(fp, "close"):
        try:
            fp.close()
        except OSError:
            return


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Fail-closed redirect blocker preventing Authorization leaks to third-party hosts."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):  # type: ignore[override]
        _close_fp_safely(fp)
        raise urllib.error.HTTPError(
            req.full_url,
            code,
            f"Upstream redirect ({code}) blocked by Iron-Router zero-secret guard",
            headers,
            None,
        )


class _CatalogAllowlistRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):  # type: ignore[override]
        resolved = urllib.parse.urljoin(req.full_url, newurl)
        parsed = urllib.parse.urlsplit(resolved)
        if parsed.scheme != "https" or (parsed.hostname or "").lower() not in _CATALOG_ALLOWLIST_HOSTS:
            _close_fp_safely(fp)
            raise ValueError(f"Catalog redirect outside allowlist rejected: {resolved!r}")
        return super().redirect_request(req, fp, code, msg, headers, resolved)


@dataclass(frozen=True)
class ModelQuote:
    model_id: str
    name: str
    context_length: int
    prompt_usd_per_1m: float
    completion_usd_per_1m: float
    cache_read_usd_per_1m: float | None
    is_open_weight: bool
    is_free_tier: bool
    created_ts: int
    params_b: float | None
    quality_score: float
    supports_coding: bool
    supports_reasoning: bool
    supports_vision: bool
    routable: bool

    def estimate_usd(self, prompt_tokens: int, completion_tokens: int) -> float:
        return (
            (max(0, prompt_tokens) * self.prompt_usd_per_1m)
            + (max(0, completion_tokens) * self.completion_usd_per_1m)
        ) / 1_000_000.0

    def blended_usd_per_1m(self, prompt_ratio: float = 0.75) -> float:
        pr = max(0.0, min(1.0, prompt_ratio))
        return pr * self.prompt_usd_per_1m + (1.0 - pr) * self.completion_usd_per_1m


def _score_model_capability(
    model_id: str,
    *,
    ctx: int,
    p_in: float,
    p_out: float,
    is_open_weight: bool,
    created_ts: int,
    params_b: float | None,
) -> tuple[float, bool, bool, bool, bool]:
    """Deterministic capability quality score (0..100) from structural model traits."""
    low = model_id.lower()
    routable = True
    if any(low.startswith(pref) for pref in _EXCLUDED_PREFIXES):
        routable = False
    if any(low.endswith(suf) for suf in _EXCLUDED_SUFFIXES):
        routable = False
    if any(kw in low for kw in _NON_CHAT_KEYWORDS):
        routable = False
    if p_in <= 0.0 or p_out <= 0.0:
        routable = False
    if ctx < 4096:
        routable = False

    score = 52.0
    # Provider / architecture generation prior
    if low.startswith(("anthropic/claude-opus-4", "openai/o3", "openai/gpt-5.6-cyber")):
        score += 38.0
    elif low.startswith(("anthropic/claude-sonnet-4", "openai/gpt-5.4", "openai/gpt-5.2", "openai/gpt-5.1", "openai/gpt-5", "openai/o1")):
        score += 32.0
    elif low.startswith(("google/gemini-2.5-pro", "openai/gpt-4o", "x-ai/grok-4", "qwen/qwen3.8-max", "qwen/qwen3.8-2.4t")):
        score += 29.0
    elif low.startswith(("deepseek/deepseek-r1", "deepseek/deepseek-v4", "deepseek/deepseek-v3", "deepseek/deepseek-chat")):
        score += 26.0
    elif low.startswith(("qwen/qwen3", "google/gemini-2.5-flash", "google/gemini-2.0-flash", "openai/gpt-4o-mini")):
        score += 22.0
    elif low.startswith(("meta-llama/llama-4", "meta-llama/llama-3.3", "mistralai/mistral-large", "mistralai/codestral")):
        score += 20.0
    elif low.startswith(("mistralai/mistral-small", "mistralai/devstral", "moonshotai/", "z-ai/", "minimax/")):
        score += 18.0
    else:
        score += 10.0

    # Tier modifiers
    if any(t in low for t in ("codex", "coder", "devstral", "codestral")):
        score += 5.0
    if any(t in low for t in ("pro", "max", "sonnet", "opus")):
        score += 4.0
    if any(t in low for t in ("nano", "lite", "3b", "4b", "7b", "8b", "9b")):
        score -= 7.0
    elif any(t in low for t in ("mini", "flash", "small", "haiku")):
        score -= 3.0

    # Context window bonus (saturating log)
    if ctx >= 1_000_000:
        score += 5.0
    elif ctx >= 200_000:
        score += 3.5
    elif ctx >= 128_000:
        score += 2.0

    # Explicit parameter count bonus when declared
    if params_b is not None:
        if params_b >= 200.0:
            score += 4.5
        elif params_b >= 70.0:
            score += 2.5
        elif params_b >= 24.0:
            score += 1.0
        elif params_b < 12.0:
            score -= 3.0

    # Recency bonus (2025-2026 releases)
    if created_ts >= 1_760_000_000:
        score += 3.0
    elif created_ts >= 1_735_000_000:
        score += 1.5

    # Open-weight slightly penalized only for unverified tiny shards; strong open models stay high
    if is_open_weight and params_b is not None and params_b < 14.0:
        score -= 2.0

    clamped = round(max(10.0, min(99.0, score)), 2)
    supports_coding = clamped >= 70.0 or any(t in low for t in ("code", "codex", "coder", "devstral", "deepseek", "qwen3", "sonnet", "gpt-5", "gpt-4o"))
    supports_reasoning = clamped >= 74.0 or any(t in low for t in ("o1", "o3", "r1", "reason", "opus", "sonnet", "gpt-5", "pro", "max", "deepseek-v4"))
    supports_vision = any(t in low for t in ("gpt-4o", "gpt-5", "claude-", "gemini-2", "gemini-3", "vl", "omni", "vision", "pixtral", "llama-4"))
    return clamped, supports_coding, supports_reasoning, supports_vision, routable


class PricingCatalog:
    """Thread-safe catalog of live + offline-cached OpenRouter LLM models and GPU offers."""

    def __init__(self, snapshot: Mapping[str, Any] | None = None) -> None:
        self._lock = threading.RLock()
        raw = dict(snapshot) if snapshot is not None else json.loads(get_asset_text("pricing_snapshot.json"))
        self._fetched_at_utc = str(raw.get("fetched_at_utc") or _utc_now_iso())
        self._last_refresh_mono = time.monotonic()
        self._source_mode = "offline_snapshot"
        self._receipts: list[dict[str, Any]] = list(raw.get("receipts") or [])
        self._gpu_offers: list[dict[str, Any]] = list(raw.get("gpu_offers") or [])
        self._models: dict[str, ModelQuote] = {}
        self._load_llm_entries(raw.get("llm_models") or [])

    def _load_llm_entries(self, entries: Sequence[Mapping[str, Any]]) -> None:
        parsed: dict[str, ModelQuote] = {}
        for item in entries:
            mid = str(item.get("id") or item.get("model_id") or "").strip()
            if not mid:
                continue
            p_in = float(item.get("in", item.get("prompt_usd_per_1m", -1.0)))
            p_out = float(item.get("out", item.get("completion_usd_per_1m", -1.0)))
            if not (math.isfinite(p_in) and math.isfinite(p_out)) or p_in < 0.0 or p_out < 0.0:
                continue
            ctx = max(0, int(item.get("ctx", item.get("context_length", 0)) or 0))
            created = max(0, int(item.get("created", item.get("created_ts", 0)) or 0))
            is_ow = bool(item.get("ow", item.get("is_open_weight", False)))
            is_free = bool(item.get("free", item.get("is_free_tier", p_in == 0.0 and p_out == 0.0)))
            raw_pb = item.get("params_b", item.get("inferred_params_b"))
            params_b = float(raw_pb) if isinstance(raw_pb, (int, float)) and math.isfinite(float(raw_pb)) else None
            raw_cache = item.get("cache", item.get("cache_read_usd_per_1m"))
            cache_val = float(raw_cache) if isinstance(raw_cache, (int, float)) and math.isfinite(float(raw_cache)) else None
            q_score, sup_code, sup_reas, sup_vis, routable = _score_model_capability(
                mid,
                ctx=ctx,
                p_in=p_in,
                p_out=p_out,
                is_open_weight=is_ow,
                created_ts=created,
                params_b=params_b,
            )
            parsed[mid] = ModelQuote(
                model_id=mid,
                name=str(item.get("name") or mid)[:96],
                context_length=ctx,
                prompt_usd_per_1m=round(p_in, 6),
                completion_usd_per_1m=round(p_out, 6),
                cache_read_usd_per_1m=cache_val,
                is_open_weight=is_ow,
                is_free_tier=is_free,
                created_ts=created,
                params_b=params_b,
                quality_score=q_score,
                supports_coding=sup_code,
                supports_reasoning=sup_reas,
                supports_vision=sup_vis,
                routable=routable,
            )
        self._models = parsed

    @property
    def model_count(self) -> int:
        with self._lock:
            return len(self._models)

    @property
    def gpu_offer_count(self) -> int:
        with self._lock:
            return len(self._gpu_offers)

    @property
    def metadata(self) -> dict[str, Any]:
        with self._lock:
            return {
                "source_mode": self._source_mode,
                "fetched_at_utc": self._fetched_at_utc,
                "openrouter_models": len(self._models),
                "routable_paid_models": sum(1 for m in self._models.values() if m.routable),
                "gpu_offers": len(self._gpu_offers),
                "receipts_count": len(self._receipts),
            }

    def list_models(self, *, routable_only: bool = False) -> list[ModelQuote]:
        with self._lock:
            vals = list(self._models.values())
        if routable_only:
            vals = [m for m in vals if m.routable]
        return vals

    def resolve_baseline(self, requested_model: str) -> ModelQuote | None:
        raw = str(requested_model or "").strip()
        if not raw:
            return None
        with self._lock:
            if raw in self._models:
                return self._models[raw]
            low = raw.lower()
            for k, v in self._models.items():
                if k.lower() == low:
                    return v
            # Exact alias lookup FIRST, then longest-prefix match (prevents gpt-4o shadowing gpt-4o-mini)
            if low in _MODEL_ALIASES:
                for cand in _MODEL_ALIASES[low]:
                    if cand in self._models:
                        return self._models[cand]
            for alias_key in sorted(_MODEL_ALIASES, key=len, reverse=True):
                if low.startswith(alias_key + "-"):
                    for cand in _MODEL_ALIASES[alias_key]:
                        if cand in self._models:
                            return self._models[cand]
            # Suffix / substring match preferring canonical paid chat model
            matches = [v for k, v in self._models.items() if low in k.lower() and v.prompt_usd_per_1m > 0.0]
            if matches:
                matches.sort(key=lambda m: (len(m.model_id), -m.quality_score))
                return matches[0]
            # Virtual iron/* alias baseline defaults to openai/gpt-4o (or median flagship)
            if low in _VIRTUAL_POLICIES:
                for flagship in ("openai/gpt-4o", "anthropic/claude-sonnet-4.6", "google/gemini-2.5-pro-preview"):
                    if flagship in self._models:
                        return self._models[flagship]
            return None

    def gpu_build_vs_buy_hint(self) -> dict[str, Any]:
        with self._lock:
            offers = list(self._gpu_offers)
        if not offers:
            return {"gpu_offers": 0}
        a100_spot = [
            float(o["usd_hr"]) / max(1, int(o.get("n") or 1))
            for o in offers
            if "A100" in str(o.get("gpu", "")).upper() and float(o.get("usd_hr") or 0.0) > 0.0
        ]
        h100_all = [
            float(o["usd_hr"]) / max(1, int(o.get("n") or 1))
            for o in offers
            if "H100" in str(o.get("gpu", "")).upper() and float(o.get("usd_hr") or 0.0) > 0.0
        ]
        rtx4090_all = [
            float(o["usd_hr"]) / max(1, int(o.get("n") or 1))
            for o in offers
            if "4090" in str(o.get("gpu", "")).upper() and float(o.get("usd_hr") or 0.0) > 0.0
        ]
        return {
            "gpu_offers": len(offers),
            "min_a100_usd_per_gpu_hr": round(min(a100_spot), 4) if a100_spot else None,
            "min_h100_usd_per_gpu_hr": round(min(h100_all), 4) if h100_all else None,
            "min_rtx4090_usd_per_gpu_hr": round(min(rtx4090_all), 4) if rtx4090_all else None,
        }

    def refresh_live_openrouter(self, *, timeout_sec: float = 10.0) -> dict[str, Any]:
        """Refresh LLM catalog directly from public OpenRouter /api/v1/models (zero-auth, HTTPS-pinned)."""
        t0 = time.monotonic()
        req = urllib.request.Request(
            OPENROUTER_MODELS_URL,
            headers={"User-Agent": "iron-atoms-router/2.0.0", "Accept": "application/json"},
            method="GET",
        )
        ctx = ssl.create_default_context()
        opener = urllib.request.build_opener(
            _CatalogAllowlistRedirectHandler(),
            urllib.request.HTTPSHandler(context=ctx),
        )
        try:
            with opener.open(req, timeout=timeout_sec) as resp:
                raw = resp.read(MAX_CATALOG_BYTES + 1)
                status = int(getattr(resp, "status", 200))
        except (urllib.error.URLError, TimeoutError, http.client.HTTPException, OSError, ValueError) as exc:
            return {
                "ok": False,
                "error": redact_secrets(f"{type(exc).__name__}: {exc}"),
                "latency_ms": round((time.monotonic() - t0) * 1000.0, 2),
                "retained_models": self.model_count,
            }
        finally:
            opener.close()

        if len(raw) > MAX_CATALOG_BYTES:
            return {"ok": False, "error": "catalog_response_exceeds_cap", "retained_models": self.model_count}
        sha = hashlib.sha256(raw).hexdigest()
        try:
            payload = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, ValueError) as exc:
            return {"ok": False, "error": f"invalid_catalog_json: {exc}", "retained_models": self.model_count}
        data = payload.get("data") if isinstance(payload, Mapping) else None
        if not isinstance(data, list) or not data:
            return {"ok": False, "error": "empty_catalog_data", "retained_models": self.model_count}

        entries: list[dict[str, Any]] = []
        for item in data:
            if not isinstance(item, Mapping):
                continue
            mid = str(item.get("id") or "").strip()
            pricing = item.get("pricing")
            if not mid or not isinstance(pricing, Mapping):
                continue
            try:
                p_in = float(pricing.get("prompt")) * 1_000_000.0
                p_out = float(pricing.get("completion")) * 1_000_000.0
            except (TypeError, ValueError):
                continue
            if not (math.isfinite(p_in) and math.isfinite(p_out)) or p_in < 0.0 or p_out < 0.0:
                continue
            raw_cache = pricing.get("input_cache_read")
            cache_val: float | None = None
            if raw_cache is not None:
                try:
                    cv = float(raw_cache) * 1_000_000.0
                    if math.isfinite(cv) and cv >= 0.0:
                        cache_val = round(cv, 6)
                except (TypeError, ValueError):
                    cache_val = None
            entries.append({
                "id": mid,
                "name": str(item.get("name") or mid)[:96],
                "ctx": int(item.get("context_length") or 0),
                "in": round(p_in, 6),
                "out": round(p_out, 6),
                "cache": cache_val,
                "ow": bool(item.get("is_open_weight", False)),
                "free": bool(p_in == 0.0 and p_out == 0.0),
                "created": int(item.get("created") or 0),
            })

        if not entries:
            return {"ok": False, "error": "no_valid_models_parsed", "retained_models": self.model_count}

        now_iso = _utc_now_iso()
        with self._lock:
            self._load_llm_entries(entries)
            self._fetched_at_utc = now_iso
            self._last_refresh_mono = time.monotonic()
            self._source_mode = "live_openrouter_refreshed"
            self._receipts.append({
                "source": "openrouter",
                "http_status": status,
                "bytes": len(raw),
                "raw_http_sha256": sha,
                "fetched_at_utc": now_iso,
            })
            self._receipts = self._receipts[-16:]

        return {
            "ok": True,
            "http_status": status,
            "models_loaded": len(entries),
            "raw_http_sha256": sha,
            "latency_ms": round((time.monotonic() - t0) * 1000.0, 2),
        }


class EProcessCircuitBreaker:
    """Atom 4 Ville Anytime-Valid E-Process circuit breaker for upstream latency & price-surge drift."""

    def __init__(
        self,
        *,
        alpha: float = 0.01,
        baseline_window: int = 8,
        cooldown_sec: float = DEFAULT_CIRCUIT_COOLDOWN_SEC,
        failure_threshold: int = 3,
        max_history: int = 96,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.alpha = float(alpha)
        self.baseline_window = max(4, int(baseline_window))
        self.cooldown_sec = max(1.0, float(cooldown_sec))
        self.failure_threshold = max(1, int(failure_threshold))
        self.max_history = max(16, int(max_history))
        self._clock = clock
        self._lock = threading.RLock()
        self._latencies: dict[str, deque[float]] = {}
        self._prices: dict[str, deque[float]] = {}
        self._consec_failures: dict[str, int] = {}
        self._open_until: dict[str, float] = {}
        self._trip_reasons: dict[str, dict[str, Any]] = {}

    def is_open(self, model_id: str) -> bool:
        now = self._clock()
        with self._lock:
            until = self._open_until.get(model_id, 0.0)
            if until <= now:
                if model_id in self._open_until:
                    del self._open_until[model_id]
                return False
            return True

    def record_observation(
        self,
        model_id: str,
        *,
        latency_ms: float | None = None,
        unit_usd_per_1m: float | None = None,
        http_status: int = 200,
    ) -> dict[str, Any]:
        """Record latency, observed price, or HTTP error; evaluate Atom 4 Ville E-Process."""
        now = self._clock()
        with self._lock:
            if http_status in (429, 500, 502, 503, 504) or http_status <= 0:
                fails = self._consec_failures.get(model_id, 0) + 1
                self._consec_failures[model_id] = fails
                if fails >= self.failure_threshold:
                    self._open_until[model_id] = now + self.cooldown_sec
                    reason = {
                        "tripped": True,
                        "kind": "consecutive_upstream_errors",
                        "http_status": http_status,
                        "consecutive_failures": fails,
                        "cooldown_sec": self.cooldown_sec,
                    }
                    self._trip_reasons[model_id] = reason
                    return reason
                return {"tripped": False, "consecutive_failures": fails}

            self._consec_failures[model_id] = 0

            if latency_ms is not None and math.isfinite(latency_ms) and latency_ms >= 0.0:
                buf = self._latencies.setdefault(model_id, deque(maxlen=self.max_history))
                buf.append(float(latency_ms))
                if len(buf) >= self.baseline_window + 4:
                    trip = self._eval_eprocess_series(
                        model_id,
                        list(buf),
                        kind="latency_regime_spike",
                        min_ratio=1.5,
                        now=now,
                    )
                    if trip["tripped"]:
                        return trip

            if unit_usd_per_1m is not None and math.isfinite(unit_usd_per_1m) and unit_usd_per_1m > 0.0:
                pbuf = self._prices.setdefault(model_id, deque(maxlen=self.max_history))
                pbuf.append(float(unit_usd_per_1m))
                if len(pbuf) >= self.baseline_window + 4:
                    trip = self._eval_eprocess_series(
                        model_id,
                        list(pbuf),
                        kind="price_surge_regime_break",
                        min_ratio=1.25,
                        now=now,
                    )
                    if trip["tripped"]:
                        return trip

            return {"tripped": False, "state": "CLOSED"}

    def _eval_eprocess_series(
        self,
        model_id: str,
        series: list[float],
        *,
        kind: str,
        min_ratio: float,
        now: float,
    ) -> dict[str, Any]:
        bw = min(self.baseline_window, max(4, len(series) // 2))
        ep = _atom4.execute({
            "op": "eprocess_regime_break",
            "series": series,
            "alpha": self.alpha,
            "baseline_window": bw,
            "tau": 0.5,
            "min_gap": 2,
        })
        base_mean = sum(series[:bw]) / bw
        tail = series[max(bw, len(series) - max(4, bw // 2)):]
        tail_mean = sum(tail) / max(1, len(tail))
        if bool(ep.get("anytime_valid_rejected")) and base_mean > 0.0 and (tail_mean / base_mean) >= min_ratio:
            self._open_until[model_id] = now + self.cooldown_sec
            reason = {
                "tripped": True,
                "kind": kind,
                "ville_alpha": self.alpha,
                "max_log_e": round(float(ep.get("max_log_e", 0.0)), 4),
                "baseline_mean": round(base_mean, 4),
                "recent_mean": round(tail_mean, 4),
                "surge_ratio": round(tail_mean / base_mean, 3),
                "cooldown_sec": self.cooldown_sec,
            }
            self._trip_reasons[model_id] = reason
            return reason
        return {"tripped": False, "max_log_e": round(float(ep.get("max_log_e", 0.0)), 4)}

    def snapshot(self) -> dict[str, Any]:
        now = self._clock()
        with self._lock:
            open_models = {
                mid: {
                    "remaining_sec": round(max(0.0, until - now), 2),
                    "reason": self._trip_reasons.get(mid, {}),
                }
                for mid, until in self._open_until.items()
                if until > now
            }
            return {
                "tracked_models": len(set(self._latencies) | set(self._prices) | set(self._consec_failures)),
                "open_circuits_count": len(open_models),
                "open_circuits": open_models,
            }


def _pareto_min_cost_max_quality(candidates: Sequence[ModelQuote], prompt_ratio: float) -> list[ModelQuote]:
    """Exact O(N log N) 2D Pareto skyline: non-dominated (min blended cost, max quality_score)."""
    ordered = sorted(
        candidates,
        key=lambda m: (m.blended_usd_per_1m(prompt_ratio), -m.quality_score, -m.context_length, m.model_id),
    )
    frontier: list[ModelQuote] = []
    best_quality = -1.0
    for m in ordered:
        if m.quality_score > best_quality + 1e-9:
            frontier.append(m)
            best_quality = m.quality_score
    return frontier


def _locate_atom1_cost_cliff(frontier: Sequence[ModelQuote], prompt_ratio: float) -> dict[str, Any]:
    """Use Atom 1 cliff bisection on piecewise Pareto cost(quality) curve to find the cost-explosion knee."""
    if len(frontier) < 2:
        q0 = frontier[0].quality_score if frontier else 0.0
        c0 = frontier[0].blended_usd_per_1m(prompt_ratio) if frontier else 0.0
        return {
            "cliff_quality": q0,
            "cliff_cost_usd_per_1m": round(c0, 6),
            "cliffs_detected": 0,
            "atom1_evals": 0,
            "frontier_size": len(frontier),
        }

    pts = [(m.quality_score, max(1e-6, m.blended_usd_per_1m(prompt_ratio))) for m in frontier]
    q_lo, q_hi = pts[0][0], pts[-1][0]
    if q_hi <= q_lo + 1e-6:
        return {
            "cliff_quality": q_lo,
            "cliff_cost_usd_per_1m": round(pts[0][1], 6),
            "cliffs_detected": 0,
            "atom1_evals": 0,
            "frontier_size": len(frontier),
        }

    # Piecewise step function: log10 cost required to reach quality >= q, plus efficiency objective q / sqrt(cost)
    def efficiency_curve(q: float) -> float:
        for pq, pc in pts:
            if pq >= q - 1e-9:
                # Penalize steep cost cliffs past $1.00/1M while rewarding quality up to the knee
                return (pq - 45.0) / (1.0 + math.log1p(pc * 4.0))
        pq, pc = pts[-1]
        return (pq - 45.0) / (1.0 + math.log1p(pc * 4.0))

    atom1_res = _atom1.CliffArbitrageAtom().bisect_cliffs(
        efficiency_curve,
        q_lo,
        q_hi,
        tol=1e-3,
        coarse_probes=min(64, max(16, len(pts) * 4)),
        max_cliffs=8,
        optimize=True,
    )
    opt = atom1_res.get("optimum")
    knee_q = float(opt["x"]) if isinstance(opt, Mapping) and opt.get("x") is not None else pts[len(pts) // 2][0]
    knee_cost = pts[-1][1]
    for pq, pc in pts:
        if pq >= knee_q - 1e-6:
            knee_cost = pc
            break

    return {
        "cliff_quality": round(knee_q, 2),
        "cliff_cost_usd_per_1m": round(knee_cost, 6),
        "cliffs_detected": len(atom1_res.get("cliffs") or []),
        "atom1_evals": int(atom1_res.get("evals") or 0),
        "frontier_size": len(frontier),
    }


def classify_chat_request(
    payload: Mapping[str, Any],
    *,
    default_policy: str = "balanced",
    policy_override: str | None = None,
) -> dict[str, Any]:
    """Inspect OpenAI /v1/chat/completions body without persisting prompt text."""
    messages = payload.get("messages")
    total_chars = 0
    needs_vision = False
    code_hits = 0
    reasoning_hits = 0

    if isinstance(messages, list):
        for msg in messages:
            if not isinstance(msg, Mapping):
                continue
            content = msg.get("content")
            if isinstance(content, str):
                total_chars += len(content)
                if _RE_CODE_HINT.search(content):
                    code_hits += 1
                if _RE_REASONING_HINT.search(content):
                    reasoning_hits += 1
            elif isinstance(content, list):
                for part in content:
                    if not isinstance(part, Mapping):
                        continue
                    ptype = str(part.get("type") or "").lower()
                    if ptype in ("image_url", "input_image", "image"):
                        needs_vision = True
                    txt = part.get("text")
                    if isinstance(txt, str):
                        total_chars += len(txt)
                        if _RE_CODE_HINT.search(txt):
                            code_hits += 1
                        if _RE_REASONING_HINT.search(txt):
                            reasoning_hits += 1

    prompt_tokens = max(32, (total_chars // 4) + (len(messages) * 6 if isinstance(messages, list) else 16))
    raw_max_tok = payload.get("max_completion_tokens", payload.get("max_tokens"))
    if isinstance(raw_max_tok, int) and not isinstance(raw_max_tok, bool) and raw_max_tok > 0:
        expected_completion_tokens = min(raw_max_tok, 8192)
    else:
        expected_completion_tokens = min(2048, max(256, prompt_tokens // 2))

    needs_tools = bool(payload.get("tools") or payload.get("functions"))
    resp_fmt = payload.get("response_format")
    needs_json = isinstance(resp_fmt, Mapping) and str(resp_fmt.get("type") or "").lower() in ("json_object", "json_schema")
    min_context = max(8192, int((prompt_tokens + expected_completion_tokens) * 1.5))

    req_model = _sanitize_header_value(payload.get("model") or "iron/auto", max_len=160) or "iron/auto"
    low_model = req_model.lower()

    if policy_override and policy_override.strip().lower() in _POLICY_MIN_QUALITY:
        effective_policy = policy_override.strip().lower()
    elif low_model in _VIRTUAL_POLICIES and _VIRTUAL_POLICIES[low_model] != "auto":
        effective_policy = _VIRTUAL_POLICIES[low_model]
    elif default_policy in _POLICY_MIN_QUALITY and default_policy != "balanced":
        effective_policy = default_policy
    else:
        if reasoning_hits > 0 or any(k in low_model for k in ("o1", "o3", "opus", "r1")):
            effective_policy = "reasoning"
        elif code_hits > 0 or needs_tools or any(k in low_model for k in ("codex", "coder", "sonnet")):
            effective_policy = "coding"
        elif prompt_tokens <= 250 and not needs_vision and not needs_json:
            effective_policy = "economy"
        else:
            effective_policy = "balanced"

    return {
        "requested_model": req_model,
        "effective_policy": effective_policy,
        "prompt_tokens": prompt_tokens,
        "expected_completion_tokens": expected_completion_tokens,
        "min_context": min_context,
        "needs_tools": needs_tools,
        "needs_json": needs_json,
        "needs_vision": needs_vision,
    }


@dataclass(frozen=True)
class RouteDecision:
    requested_model: str
    baseline_model_id: str
    selected_model: str
    fallback_models: tuple[str, ...]
    policy: str
    prompt_tokens: int
    expected_completion_tokens: int
    baseline_usd: float
    routed_usd: float
    saved_usd: float
    saved_pct: float
    circuit_state: str
    skipped_open_circuits: tuple[str, ...]
    cliff_analysis: dict[str, Any]
    catalog_models: int
    catalog_gpus: int

    def response_headers(self) -> dict[str, str]:
        return {
            "X-Iron-Router-Selected-Model": _sanitize_header_value(self.selected_model),
            "X-Iron-Router-Requested-Model": _sanitize_header_value(self.requested_model),
            "X-Iron-Router-Saved-Pct": f"{self.saved_pct:.2f}",
            "X-Iron-Router-Baseline-USD": f"{self.baseline_usd:.6f}",
            "X-Iron-Router-Routed-USD": f"{self.routed_usd:.6f}",
            "X-Iron-Router-Circuit-State": _sanitize_header_value(self.circuit_state),
            "X-Iron-Router-Policy": _sanitize_header_value(self.policy),
            "X-Iron-Router-Catalog-Models": str(self.catalog_models),
            "X-Iron-Router-Catalog-GPUs": str(self.catalog_gpus),
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "requested_model": self.requested_model,
            "baseline_model_id": self.baseline_model_id,
            "selected_model": self.selected_model,
            "fallback_models": list(self.fallback_models),
            "policy": self.policy,
            "prompt_tokens": self.prompt_tokens,
            "expected_completion_tokens": self.expected_completion_tokens,
            "baseline_usd": round(self.baseline_usd, 8),
            "routed_usd": round(self.routed_usd, 8),
            "saved_usd": round(self.saved_usd, 8),
            "saved_pct": round(self.saved_pct, 2),
            "circuit_state": self.circuit_state,
            "skipped_open_circuits": list(self.skipped_open_circuits),
            "cliff_analysis": self.cliff_analysis,
            "catalog_models": self.catalog_models,
            "catalog_gpus": self.catalog_gpus,
        }


class IronRouterEngine:
    """Stateless-per-request Pareto Cost-Cliff + Atom 4 E-Process routing engine."""

    def __init__(
        self,
        *,
        catalog: PricingCatalog | None = None,
        circuit_breaker: EProcessCircuitBreaker | None = None,
        default_policy: str = "balanced",
        dry_run_route: bool = False,
        allow_models: Sequence[str] | None = None,
        block_models: Sequence[str] | None = None,
    ) -> None:
        self.catalog = catalog or PricingCatalog()
        self.circuit_breaker = circuit_breaker or EProcessCircuitBreaker()
        self.default_policy = default_policy if default_policy in _POLICY_MIN_QUALITY else "balanced"
        self.dry_run_route = bool(dry_run_route)
        self.allow_models = frozenset(m.strip() for m in (allow_models or ()) if m.strip())
        self.block_models = frozenset(m.strip() for m in (block_models or ()) if m.strip())
        self._stats_lock = threading.Lock()
        self._requests_routed = 0
        self._total_baseline_usd = 0.0
        self._total_routed_usd = 0.0
        self._total_failovers = 0

    def route(
        self,
        payload: Mapping[str, Any],
        *,
        policy_override: str | None = None,
        dry_run: bool | None = None,
    ) -> RouteDecision:
        info = classify_chat_request(
            payload,
            default_policy=self.default_policy,
            policy_override=policy_override,
        )
        req_model = info["requested_model"]
        policy = info["effective_policy"]
        p_tok = int(info["prompt_tokens"])
        c_tok = int(info["expected_completion_tokens"])
        tot_tok = max(1, p_tok + c_tok)
        prompt_ratio = p_tok / float(tot_tok)

        baseline = self.catalog.resolve_baseline(req_model)
        if baseline is None:
            # Fallback flagship reference if caller supplied an uncataloged alias
            baseline = self.catalog.resolve_baseline("openai/gpt-4o")
        baseline_id = baseline.model_id if baseline is not None else req_model
        baseline_usd = baseline.estimate_usd(p_tok, c_tok) if baseline is not None else 0.0

        min_q = _POLICY_MIN_QUALITY.get(policy, 81.0)
        if baseline is not None:
            # Never demand higher quality floor than baseline itself
            min_q = min(min_q, max(60.0, baseline.quality_score - 2.0))

        all_routable = self.catalog.list_models(routable_only=True)
        permitted = [
            m for m in all_routable
            if (not self.allow_models or m.model_id in self.allow_models)
            and m.model_id not in self.block_models
        ]
        if not permitted:
            # Also check non-routable catalog entries explicitly named in allow_models (never bypass allow/block policy!)
            permitted = [
                m for m in self.catalog.list_models(routable_only=False)
                if (not self.allow_models or m.model_id in self.allow_models)
                and m.model_id not in self.block_models
            ]
        if not permitted:
            raise ValueError("No permitted models available under allow_models/block_models policy")

        eligible: list[ModelQuote] = []
        for m in permitted:
            if m.context_length < info["min_context"]:
                continue
            if info["needs_vision"] and not m.supports_vision:
                continue
            if policy == "coding" and not m.supports_coding:
                continue
            if policy == "reasoning" and not m.supports_reasoning:
                continue
            eligible.append(m)

        if not eligible:
            # Relax soft capability filters while STRICTLY preserving allow_models & block_models
            eligible = [m for m in permitted if m.context_length >= min(8192, info["min_context"])] or list(permitted)

        frontier = _pareto_min_cost_max_quality(eligible, prompt_ratio)
        cliff = _locate_atom1_cost_cliff(frontier, prompt_ratio)
        cliff_q = float(cliff["cliff_quality"])

        # Candidate selection: models on or near Pareto skyline meeting quality floor & <= baseline cost
        target_q = min_q if policy in ("economy", "balanced") else max(min_q, min(cliff_q, min_q + 4.0))
        if baseline is not None:
            target_q = min(target_q, baseline.quality_score)

        # Rank feasible models: prefer Pareto frontier >= min_q sorted by cost ascending, then non-frontier >= min_q
        frontier_ids = {m.model_id for m in frontier}
        qualified = [m for m in eligible if m.quality_score >= min_q]
        if not qualified:
            qualified = list(frontier) or list(eligible)

        if baseline is not None and baseline_usd > 0.0:
            cheaper = [m for m in qualified if m.estimate_usd(p_tok, c_tok) <= baseline_usd + 1e-12]
            if cheaper:
                qualified = cheaper

        # Prioritize models near the Atom 1 cliff quality while aggressively minimizing spend
        def _rank_key(m: ModelQuote) -> tuple[int, int, float, float]:
            cost = m.estimate_usd(p_tok, c_tok)
            meets_target = 0 if m.quality_score >= target_q else 1
            on_frontier = 0 if m.model_id in frontier_ids else 1
            return (meets_target, on_frontier, cost, -m.quality_score)

        ranked = sorted(qualified, key=_rank_key)

        skipped_open: list[str] = []
        healthy_ranked: list[ModelQuote] = []
        for m in ranked:
            if self.circuit_breaker.is_open(m.model_id):
                skipped_open.append(m.model_id)
                continue
            healthy_ranked.append(m)

        if healthy_ranked:
            chosen = healthy_ranked[0]
            fallbacks = tuple(m.model_id for m in healthy_ranked[1:4])
        elif baseline is not None:
            chosen = baseline
            fallbacks = ()
        else:
            chosen = ranked[0]
            fallbacks = tuple(m.model_id for m in ranked[1:4])

        # Never route to a model more expensive than the explicitly requested baseline (unless blocked by policy)
        routed_usd = chosen.estimate_usd(p_tok, c_tok)
        baseline_permitted = (
            baseline is not None
            and (not self.allow_models or baseline.model_id in self.allow_models)
            and baseline.model_id not in self.block_models
        )
        if baseline_permitted and baseline is not None and baseline_usd > 0.0 and routed_usd > baseline_usd and not self.circuit_breaker.is_open(baseline.model_id):
            chosen = baseline
            routed_usd = baseline_usd

        saved_usd = max(0.0, baseline_usd - routed_usd)
        saved_pct = (saved_usd / baseline_usd * 100.0) if baseline_usd > 1e-12 else 0.0

        is_dry = self.dry_run_route if dry_run is None else bool(dry_run)
        if is_dry:
            circuit_state = "DRY_RUN_FAILOVER" if skipped_open else "DRY_RUN"
        elif skipped_open:
            circuit_state = "OPEN_FAILOVER"
        else:
            circuit_state = "CLOSED"

        with self._stats_lock:
            self._requests_routed += 1
            self._total_baseline_usd += baseline_usd
            self._total_routed_usd += routed_usd
            if skipped_open:
                self._total_failovers += 1

        return RouteDecision(
            requested_model=req_model,
            baseline_model_id=baseline_id,
            selected_model=chosen.model_id,
            fallback_models=fallbacks,
            policy=policy,
            prompt_tokens=p_tok,
            expected_completion_tokens=c_tok,
            baseline_usd=baseline_usd,
            routed_usd=routed_usd,
            saved_usd=saved_usd,
            saved_pct=saved_pct,
            circuit_state=circuit_state,
            skipped_open_circuits=tuple(skipped_open[:8]),
            cliff_analysis=cliff,
            catalog_models=self.catalog.model_count,
            catalog_gpus=self.catalog.gpu_offer_count,
        )

    def stats(self) -> dict[str, Any]:
        with self._stats_lock:
            req = self._requests_routed
            base_usd = self._total_baseline_usd
            rout_usd = self._total_routed_usd
            failovers = self._total_failovers
        saved = max(0.0, base_usd - rout_usd)
        avg_pct = (saved / base_usd * 100.0) if base_usd > 1e-12 else 0.0
        return {
            "ok": True,
            "requests_routed": req,
            "total_baseline_usd": round(base_usd, 6),
            "total_routed_usd": round(rout_usd, 6),
            "total_saved_usd": round(saved, 6),
            "avg_saved_pct": round(avg_pct, 2),
            "circuit_failovers": failovers,
            "catalog": self.catalog.metadata,
            "circuit_breaker": self.circuit_breaker.snapshot(),
            "gpu_build_vs_buy_hint": self.catalog.gpu_build_vs_buy_hint(),
        }


class IronRouterHTTPServer(ThreadingHTTPServer):
    """Multi-threaded zero-dependency OpenAI-compatible HTTP proxy server."""

    daemon_threads = True
    allow_reuse_address = True

    def __init__(
        self,
        server_address: tuple[str, int],
        *,
        engine: IronRouterEngine,
        upstream_base_url: str = DEFAULT_UPSTREAM_BASE_URL,
        upstream_api_key_env: str = "",
        timeout_sec: float = DEFAULT_HTTP_TIMEOUT_SEC,
        dry_run_route: bool = False,
    ) -> None:
        self.engine = engine
        self.upstream_base_url = validate_upstream_base_url(upstream_base_url)
        self.upstream_api_key_env = str(upstream_api_key_env or "").strip()
        self.timeout_sec = max(1.0, min(300.0, float(timeout_sec)))
        self.dry_run_route = bool(dry_run_route)
        super().__init__(server_address, _IronRouterRequestHandler)


class _IronRouterRequestHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        # Never log raw headers/keys/prompts to stderr
        return

    def _send_json(
        self,
        status: int,
        obj: Mapping[str, Any],
        *,
        extra_headers: Mapping[str, str] | None = None,
    ) -> None:
        raw = json.dumps(obj, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Connection", "close")
        if extra_headers:
            for k, v in extra_headers.items():
                if not any(ch in k or ch in v for ch in ("\r", "\n", "\x00")):
                    self.send_header(k, v)
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self) -> None:  # noqa: N802
        srv: IronRouterHTTPServer = self.server  # type: ignore[assignment]
        parsed = urllib.parse.urlsplit(self.path)
        path = parsed.path.rstrip("/") or "/"

        if path == "/health":
            self._send_json(200, {
                "ok": True,
                "service": "iron-router",
                "version": "2.0.0",
                "dry_run_route": srv.dry_run_route,
                "upstream_host": urllib.parse.urlsplit(srv.upstream_base_url).hostname,
                "catalog_models": srv.engine.catalog.model_count,
                "catalog_gpus": srv.engine.catalog.gpu_offer_count,
            })
            return

        if path == "/v1/iron/stats":
            self._send_json(200, srv.engine.stats())
            return

        if path == "/v1/models":
            now_ts = int(time.time())
            data: list[dict[str, Any]] = [
                {
                    "id": alias,
                    "object": "model",
                    "created": now_ts,
                    "owned_by": "iron-router",
                    "iron_router_policy": pol,
                }
                for alias, pol in sorted(_VIRTUAL_POLICIES.items())
            ]
            for m in sorted(
                srv.engine.catalog.list_models(routable_only=True),
                key=lambda x: (-x.quality_score, x.blended_usd_per_1m()),
            )[:250]:
                data.append({
                    "id": m.model_id,
                    "object": "model",
                    "created": m.created_ts or now_ts,
                    "owned_by": m.model_id.split("/", 1)[0] if "/" in m.model_id else "openrouter",
                    "context_length": m.context_length,
                    "pricing_usd_per_1m": {
                        "prompt": m.prompt_usd_per_1m,
                        "completion": m.completion_usd_per_1m,
                    },
                })
            self._send_json(200, {"object": "list", "data": data})
            return

        self._send_json(404, {"error": {"message": f"Unknown endpoint: {path}", "type": "invalid_request_error"}})

    def do_POST(self) -> None:  # noqa: N802
        srv: IronRouterHTTPServer = self.server  # type: ignore[assignment]
        parsed = urllib.parse.urlsplit(self.path)
        path = parsed.path.rstrip("/")
        if path != "/v1/chat/completions":
            self._send_json(404, {"error": {"message": f"Unsupported POST path: {path}", "type": "invalid_request_error"}})
            return

        raw_len = self.headers.get("Content-Length")
        try:
            content_len = int(raw_len) if raw_len is not None else 0
        except ValueError:
            self._send_json(400, {"error": {"message": "Invalid Content-Length", "type": "invalid_request_error"}})
            return
        if content_len <= 0 or content_len > MAX_REQUEST_BODY_BYTES:
            self._send_json(413 if content_len > MAX_REQUEST_BODY_BYTES else 400, {
                "error": {"message": f"Request body size {content_len} out of bounds", "type": "invalid_request_error"}
            })
            return

        body_bytes = self.rfile.read(content_len)
        try:
            payload = json.loads(body_bytes.decode("utf-8"))
        except (UnicodeDecodeError, ValueError) as exc:
            self._send_json(400, {"error": {"message": f"Invalid JSON body: {exc}", "type": "invalid_request_error"}})
            return
        if not isinstance(payload, dict):
            self._send_json(400, {"error": {"message": "JSON root must be an object", "type": "invalid_request_error"}})
            return

        policy_hdr = self.headers.get("X-Iron-Router-Policy")
        dry_hdr = str(self.headers.get("X-Iron-Router-Dry-Run") or "").strip().lower() in ("1", "true", "yes")
        is_dry = srv.dry_run_route or dry_hdr

        decision = srv.engine.route(payload, policy_override=policy_hdr, dry_run=is_dry)
        extra_hdrs = decision.response_headers()

        if is_dry:
            mock_resp = {
                "id": f"chatcmpl-iron-{hashlib.sha256(f'{decision.selected_model}:{time.time_ns()}'.encode()).hexdigest()[:16]}",
                "object": "chat.completion",
                "created": int(time.time()),
                "model": decision.selected_model,
                "choices": [{
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": (
                            f"[iron-router dry-run] routed {decision.requested_model} -> {decision.selected_model} "
                            f"(saved {decision.saved_pct:.2f}%: ${decision.baseline_usd:.6f} -> ${decision.routed_usd:.6f})"
                        ),
                    },
                    "finish_reason": "stop",
                }],
                "usage": {
                    "prompt_tokens": decision.prompt_tokens,
                    "completion_tokens": decision.expected_completion_tokens,
                    "total_tokens": decision.prompt_tokens + decision.expected_completion_tokens,
                },
                "iron_router": decision.to_dict(),
            }
            self._send_json(200, mock_resp, extra_headers=extra_hdrs)
            return

        # Live forward to pinned HTTPS upstream (zero secret persistence, strict no-redirect!)
        auth_header = self.headers.get("Authorization") or ""
        x_api_key_header = self.headers.get("X-API-Key") or ""
        if not auth_header and not x_api_key_header and srv.upstream_api_key_env:
            env_val = os.environ.get(srv.upstream_api_key_env, "").strip()
            if env_val:
                auth_header = env_val if env_val.lower().startswith("bearer ") else f"Bearer {env_val}"

        candidates = (decision.selected_model,) + decision.fallback_models[:1]
        is_stream = bool(payload.get("stream", False))
        last_err_status = 502
        last_err_msg = "Upstream request failed"

        for idx, model_choice in enumerate(candidates):
            fwd_payload = dict(payload)
            fwd_payload["model"] = model_choice
            fwd_bytes = json.dumps(fwd_payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
            fwd_headers = {
                "Content-Type": "application/json",
                "Accept": "text/event-stream" if is_stream else "application/json",
                "User-Agent": "iron-atoms-router/2.0.0",
                "Connection": "close",
            }
            if auth_header:
                if any(ch in auth_header for ch in ("\r", "\n", "\x00")):
                    self._send_json(400, {"error": {"message": "Invalid Authorization header", "type": "invalid_request_error"}})
                    return
                fwd_headers["Authorization"] = auth_header
            if x_api_key_header:
                if any(ch in x_api_key_header for ch in ("\r", "\n", "\x00")):
                    self._send_json(400, {"error": {"message": "Invalid X-API-Key header", "type": "invalid_request_error"}})
                    return
                fwd_headers["X-API-Key"] = x_api_key_header

            target_url = f"{srv.upstream_base_url}/chat/completions"
            req = urllib.request.Request(target_url, data=fwd_bytes, headers=fwd_headers, method="POST")
            ctx = ssl.create_default_context() if target_url.startswith("https://") else None
            handlers: list[Any] = [_NoRedirectHandler()]
            if ctx is not None:
                handlers.append(urllib.request.HTTPSHandler(context=ctx))
            opener = urllib.request.build_opener(*handlers)

            t0 = time.monotonic()
            headers_sent = False
            try:
                with opener.open(req, timeout=srv.timeout_sec) as resp:
                    up_status = int(getattr(resp, "status", 200))
                    dt_ms = (time.monotonic() - t0) * 1000.0
                    srv.engine.circuit_breaker.record_observation(model_choice, latency_ms=dt_ms, http_status=up_status)
                    resp_hdrs = dict(extra_hdrs)
                    resp_hdrs["X-Iron-Router-Selected-Model"] = _sanitize_header_value(model_choice)
                    if idx > 0:
                        resp_hdrs["X-Iron-Router-Circuit-State"] = "LIVE_RETRY_FAILOVER"

                    if is_stream:
                        ct = _sanitize_header_value(resp.headers.get("Content-Type", "text/event-stream")) or "text/event-stream"
                        self.send_response(up_status)
                        self.send_header("Content-Type", ct)
                        self.send_header("Cache-Control", "no-cache")
                        self.send_header("Connection", "close")
                        for k, v in resp_hdrs.items():
                            self.send_header(_sanitize_header_value(k), _sanitize_header_value(v))
                        self.end_headers()
                        headers_sent = True
                        read_chunk = getattr(resp, "read1", resp.read)
                        while True:
                            chunk = read_chunk(4096)
                            if not chunk:
                                break
                            self.wfile.write(chunk)
                            self.wfile.flush()
                        return

                    raw_resp = resp.read(MAX_UPSTREAM_RESPONSE_BYTES + 1)
                    if len(raw_resp) > MAX_UPSTREAM_RESPONSE_BYTES:
                        self._send_json(502, {"error": {"message": "Upstream response exceeded safety cap", "type": "upstream_error"}})
                        return
                    ct = _sanitize_header_value(resp.headers.get("Content-Type", "application/json; charset=utf-8")) or "application/json; charset=utf-8"
                    self.send_response(up_status)
                    self.send_header("Content-Type", ct)
                    self.send_header("Content-Length", str(len(raw_resp)))
                    self.send_header("Connection", "close")
                    for k, v in resp_hdrs.items():
                        self.send_header(_sanitize_header_value(k), _sanitize_header_value(v))
                    self.end_headers()
                    headers_sent = True
                    self.wfile.write(raw_resp)
                    return
            except urllib.error.HTTPError as exc:
                dt_ms = (time.monotonic() - t0) * 1000.0
                up_status = int(getattr(exc, "code", 502) or 502)
                err_body = b""
                try:
                    err_body = exc.read(65536)
                except OSError:
                    err_body = b""
                finally:
                    exc.close()
                srv.engine.circuit_breaker.record_observation(model_choice, latency_ms=dt_ms, http_status=up_status)
                if headers_sent:
                    return
                if up_status in (429, 500, 502, 503, 504) and idx + 1 < len(candidates):
                    last_err_status = up_status
                    last_err_msg = redact_secrets(f"HTTP {up_status} from {model_choice}")
                    continue
                safe_err = redact_secrets(err_body.decode("utf-8", errors="replace")[:512])
                self._send_json(
                    up_status,
                    {"error": {"message": safe_err or f"Upstream HTTP {up_status}", "type": "upstream_error"}},
                    extra_headers=extra_hdrs,
                )
                return
            except (urllib.error.URLError, TimeoutError, http.client.HTTPException, OSError) as exc:
                dt_ms = (time.monotonic() - t0) * 1000.0
                srv.engine.circuit_breaker.record_observation(model_choice, latency_ms=dt_ms, http_status=0)
                if headers_sent:
                    return
                last_err_status = 502
                last_err_msg = redact_secrets(f"{type(exc).__name__}: {exc}")
                if idx + 1 < len(candidates):
                    continue
            finally:
                opener.close()

        self._send_json(
            last_err_status,
            {"error": {"message": last_err_msg, "type": "upstream_error"}},
            extra_headers=extra_hdrs,
        )


def start_proxy_server(
    *,
    host: str = "127.0.0.1",
    port: int = 8787,
    upstream_base_url: str = DEFAULT_UPSTREAM_BASE_URL,
    upstream_api_key_env: str = "",
    default_policy: str = "balanced",
    dry_run_route: bool = False,
    refresh_catalog: bool = False,
    timeout_sec: float = DEFAULT_HTTP_TIMEOUT_SEC,
) -> IronRouterHTTPServer:
    """Create and bind a ready-to-serve `IronRouterHTTPServer` (caller invokes `serve_forever()`)."""
    catalog = PricingCatalog()
    if refresh_catalog:
        catalog.refresh_live_openrouter(timeout_sec=min(12.0, timeout_sec))
    engine = IronRouterEngine(
        catalog=catalog,
        default_policy=default_policy,
        dry_run_route=dry_run_route,
    )
    return IronRouterHTTPServer(
        (host, int(port)),
        engine=engine,
        upstream_base_url=upstream_base_url,
        upstream_api_key_env=upstream_api_key_env,
        timeout_sec=timeout_sec,
        dry_run_route=dry_run_route,
    )


__all__ = [
    "DEFAULT_CIRCUIT_COOLDOWN_SEC",
    "DEFAULT_HTTP_TIMEOUT_SEC",
    "DEFAULT_REFRESH_TTL_SEC",
    "DEFAULT_UPSTREAM_BASE_URL",
    "EProcessCircuitBreaker",
    "IronRouterEngine",
    "IronRouterHTTPServer",
    "ModelQuote",
    "OPENROUTER_MODELS_URL",
    "PricingCatalog",
    "RouteDecision",
    "classify_chat_request",
    "start_proxy_server",
    "validate_upstream_base_url",
]
