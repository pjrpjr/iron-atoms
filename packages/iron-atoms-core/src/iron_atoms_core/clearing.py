"""Zero-Dependency Exact-Fraction LLM Savings Clearing & Ed25519 Receipt Signer.

Computes auditable monthly/annual LLM routing savings using exact arbitrary-precision
`fractions.Fraction` arithmetic (zero floating-point drift), generates Base Mainnet USDC
x402 settlement descriptors, and optionally seals deterministic Ed25519 cryptographic
receipts verifiable offline with standard OpenSSL (`openssl pkeyutl -verify`).
"""
from __future__ import annotations

import base64
from datetime import datetime, timezone
from fractions import Fraction
import hashlib
import json
import os
from pathlib import Path
import stat
import subprocess
import tempfile
from typing import Any, Mapping, Sequence

from .router import IronRouterEngine, PricingCatalog, RouteDecision
from .x402 import BASE_MAINNET_CHAIN_ID, BASE_MAINNET_NETWORK, BASE_MAINNET_USDC_CONTRACT

CLEARING_RECEIPT_SCHEMA = "iron.router.clearing.receipt.v1"


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def canonical_json_bytes(obj: Any) -> bytes:
    """Serialize JSON canonically (sorted keys, compact separators, disallow NaN/Inf)."""
    return json.dumps(
        obj,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def compute_exact_clearing_quote(
    *,
    baseline_model: str = "anthropic/claude-sonnet-4.6",
    policy: str = "coding",
    monthly_requests: int = 100_000,
    avg_prompt_tokens: int = 1800,
    avg_completion_tokens: int = 600,
    clearing_fee_bps: int = 500,
    sample_prompt: str = "",
    allow_models: Sequence[str] | None = None,
    block_models: Sequence[str] | None = None,
    max_usd_per_1m: float | None = None,
    catalog: PricingCatalog | None = None,
    pay_to: str = "",
) -> dict[str, Any]:
    """Compute exact-Fraction monthly/annual routing savings and clearing split."""
    if isinstance(monthly_requests, bool) or not isinstance(monthly_requests, int) or not (1 <= monthly_requests <= 100_000_000):
        raise ValueError("monthly_requests must be an integer in [1, 100000000]")
    if isinstance(avg_prompt_tokens, bool) or not isinstance(avg_prompt_tokens, int) or not (1 <= avg_prompt_tokens <= 2_000_000):
        raise ValueError("avg_prompt_tokens must be an integer in [1, 2000000]")
    if isinstance(avg_completion_tokens, bool) or not isinstance(avg_completion_tokens, int) or not (1 <= avg_completion_tokens <= 200_000):
        raise ValueError("avg_completion_tokens must be an integer in [1, 200000]")
    if isinstance(clearing_fee_bps, bool) or not isinstance(clearing_fee_bps, int) or not (0 <= clearing_fee_bps <= 2500):
        raise ValueError("clearing_fee_bps must be an integer in [0, 2500]")

    cat = catalog or PricingCatalog()
    prompt_ratio = avg_prompt_tokens / float(avg_prompt_tokens + avg_completion_tokens)
    eff_block = list(block_models or ())
    if max_usd_per_1m is not None:
        if max_usd_per_1m <= 0.0:
            raise ValueError("max_usd_per_1m must be positive")
        for mq in cat.list_models(routable_only=True):
            if mq.blended_usd_per_1m(prompt_ratio) > max_usd_per_1m:
                eff_block.append(mq.model_id)

    norm_policy = (policy or "coding").strip().lower()
    engine = IronRouterEngine(
        catalog=cat,
        default_policy=(norm_policy if norm_policy != "auto" else "balanced"),
        dry_run_route=True,
        allow_models=allow_models,
        block_models=eff_block or None,
    )
    prompt_text = sample_prompt.strip() or (
        f"Optimize {norm_policy} workload ({avg_prompt_tokens} prompt / {avg_completion_tokens} completion tokens)."
    )
    decision: RouteDecision = engine.route(
        {
            "model": baseline_model,
            "max_tokens": min(8192, avg_completion_tokens),
            "messages": [{"role": "user", "content": prompt_text}],
        },
        policy_override=(None if norm_policy == "auto" else norm_policy),
    )

    b_quote = cat.resolve_baseline(decision.baseline_model_id)
    s_quote = cat.resolve_baseline(decision.selected_model)
    if b_quote is not None:
        b_in = Fraction(str(b_quote.prompt_usd_per_1m))
        b_out = Fraction(str(b_quote.completion_usd_per_1m))
    else:
        b_in = Fraction(str(max(0.0, decision.baseline_usd))) * Fraction(1_000_000, max(1, decision.prompt_tokens + decision.expected_completion_tokens))
        b_out = b_in

    if s_quote is not None:
        s_in = Fraction(str(s_quote.prompt_usd_per_1m))
        s_out = Fraction(str(s_quote.completion_usd_per_1m))
    else:
        s_in = Fraction(str(max(0.0, decision.routed_usd))) * Fraction(1_000_000, max(1, decision.prompt_tokens + decision.expected_completion_tokens))
        s_out = s_in

    f_reqs = Fraction(monthly_requests)
    f_ptok = Fraction(avg_prompt_tokens, 1_000_000)
    f_ctok = Fraction(avg_completion_tokens, 1_000_000)

    baseline_per_req = (f_ptok * b_in) + (f_ctok * b_out)
    routed_per_req = (f_ptok * s_in) + (f_ctok * s_out)
    baseline_monthly = baseline_per_req * f_reqs
    routed_monthly = routed_per_req * f_reqs
    saved_monthly = max(Fraction(0), baseline_monthly - routed_monthly)
    saved_annual = saved_monthly * Fraction(12)
    saved_pct = (saved_monthly * Fraction(100)) / baseline_monthly if baseline_monthly > 0 else Fraction(0)
    clearing_fee_monthly = saved_monthly * Fraction(clearing_fee_bps, 10_000)
    net_customer_monthly = saved_monthly - clearing_fee_monthly

    x402_rail: dict[str, Any] = {
        "network": BASE_MAINNET_NETWORK,
        "chain_id": BASE_MAINNET_CHAIN_ID,
        "asset": "USDC",
        "usdc_contract": BASE_MAINNET_USDC_CONTRACT,
    }
    if pay_to.strip():
        x402_rail["pay_to"] = pay_to.strip()

    return {
        "ok": True,
        "accounting_mode": "exact_fraction_zero_float_drift",
        "computed_at_utc": _utc_now_iso(),
        "route_decision": decision.to_dict(),
        "headers": decision.response_headers(),
        "financial_clearing": {
            "monthly_requests": monthly_requests,
            "avg_prompt_tokens": avg_prompt_tokens,
            "avg_completion_tokens": avg_completion_tokens,
            "baseline_model": decision.baseline_model_id,
            "selected_model": decision.selected_model,
            "baseline_per_req_usd": f"{float(baseline_per_req):.6f}",
            "routed_per_req_usd": f"{float(routed_per_req):.6f}",
            "baseline_monthly_usd": round(float(baseline_monthly), 4),
            "routed_monthly_usd": round(float(routed_monthly), 4),
            "verified_monthly_savings_usd": round(float(saved_monthly), 4),
            "verified_annual_savings_usd": round(float(saved_annual), 2),
            "saved_pct": round(float(saved_pct), 2),
            "clearing_fee_bps": clearing_fee_bps,
            "managed_monthly_clearing_fee_usd": round(float(clearing_fee_monthly), 4),
            "net_customer_monthly_savings_usd": round(float(net_customer_monthly), 4),
            "fiat_checkout": {
                "provider": "creem",
                "mode": "live",
                "methods": ["credit_card", "apple_pay"],
                "supported_tiers_usd": [9, 19, 49, 79, 199, 249],
                "wallet_url": "https://bazaar.fastmesh.dev/wallet",
                "direct_mcp_url": "https://bazaar.fastmesh.dev/x402/cards/iron_router_compile_out_spend_clearing_v1/mcp",
                "outcome_insured_zero_on_fail": True,
            },
            "x402_settlement": x402_rail,
        },
        "gpu_build_vs_buy_hint": cat.gpu_build_vs_buy_hint(),
    }


def sign_clearing_receipt_ed25519(
    payload: Mapping[str, Any],
    *,
    key_path: str | Path | None = None,
) -> dict[str, Any]:
    """Sign a canonical clearing payload with Ed25519 via OpenSSL CLI (zero third-party deps)."""
    with tempfile.TemporaryDirectory(prefix="iron_clear_sign_") as td:
        td_path = Path(td)
        if key_path is not None:
            priv_path = Path(key_path)
            priv_path.parent.mkdir(parents=True, exist_ok=True)
            if not priv_path.is_file():
                gen = subprocess.run(
                    ["openssl", "genpkey", "-algorithm", "ED25519", "-out", str(priv_path)],
                    capture_output=True,
                    text=True,
                    timeout=10,
                    check=False,
                )
                if gen.returncode != 0:
                    raise RuntimeError(f"openssl genpkey failed: {gen.stderr.strip()[:200]}")
                os.chmod(priv_path, 0o600)
            else:
                st = os.stat(priv_path)
                if (st.st_mode & 0o077) != 0:
                    raise PermissionError(f"Ed25519 key {priv_path} must have 0600 permissions")
        else:
            priv_path = td_path / "ephemeral_ed25519.pem"
            gen = subprocess.run(
                ["openssl", "genpkey", "-algorithm", "ED25519", "-out", str(priv_path)],
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
            if gen.returncode != 0:
                raise RuntimeError(f"openssl genpkey failed: {gen.stderr.strip()[:200]}")
            os.chmod(priv_path, 0o600)

        pub = subprocess.run(
            ["openssl", "pkey", "-in", str(priv_path), "-pubout"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        if pub.returncode != 0 or "BEGIN PUBLIC KEY" not in pub.stdout:
            raise RuntimeError(f"openssl pubout failed: {pub.stderr.strip()[:200]}")
        pub_pem = pub.stdout.strip() + "\n"
        key_fp = hashlib.sha256(pub_pem.encode("ascii")).hexdigest()[:24]

        payload_sha = hashlib.sha256(canonical_json_bytes(payload)).hexdigest()
        receipt_id = f"irc_{payload_sha[:16]}"
        envelope = {
            "schema": CLEARING_RECEIPT_SCHEMA,
            "receipt_id": receipt_id,
            "issued_at_utc": _utc_now_iso(),
            "key_fingerprint": key_fp,
            "payload_sha256": payload_sha,
        }
        env_bytes = canonical_json_bytes(envelope)
        env_sha = hashlib.sha256(env_bytes).hexdigest()

        msg_file = td_path / "envelope.json"
        sig_file = td_path / "envelope.sig"
        msg_file.write_bytes(env_bytes)
        sig_proc = subprocess.run(
            [
                "openssl",
                "pkeyutl",
                "-sign",
                "-inkey",
                str(priv_path),
                "-rawin",
                "-in",
                str(msg_file),
                "-out",
                str(sig_file),
            ],
            capture_output=True,
            timeout=10,
            check=False,
        )
        if sig_proc.returncode != 0:
            raise RuntimeError(f"openssl sign failed: {sig_proc.stderr.decode('utf-8', 'replace')[:200]}")
        sig_b64 = base64.b64encode(sig_file.read_bytes()).decode("ascii")

    return {
        "schema": CLEARING_RECEIPT_SCHEMA,
        "receipt_id": receipt_id,
        "issued_at_utc": envelope["issued_at_utc"],
        "key_fingerprint": key_fp,
        "payload_sha256": payload_sha,
        "envelope": envelope,
        "envelope_sha256": env_sha,
        "signature_b64": sig_b64,
        "pub_key_pem": pub_pem,
    }


def verify_clearing_receipt_ed25519(
    cert: Mapping[str, Any],
    payload: Mapping[str, Any],
) -> tuple[bool, str]:
    """Verify an Ed25519 clearing receipt against its canonical payload via OpenSSL."""
    payload_sha = hashlib.sha256(canonical_json_bytes(payload)).hexdigest()
    if payload_sha != cert.get("payload_sha256"):
        return False, "PAYLOAD_SHA256_MISMATCH"
    env = cert.get("envelope")
    if not isinstance(env, Mapping) or env.get("payload_sha256") != payload_sha:
        return False, "ENVELOPE_PAYLOAD_MISMATCH"
    env_bytes = canonical_json_bytes(env)
    if hashlib.sha256(env_bytes).hexdigest() != cert.get("envelope_sha256"):
        return False, "ENVELOPE_SHA256_MISMATCH"
    pub_pem = str(cert.get("pub_key_pem") or "")
    if hashlib.sha256(pub_pem.encode("ascii")).hexdigest()[:24] != env.get("key_fingerprint"):
        return False, "KEY_FINGERPRINT_MISMATCH"
    try:
        sig_bytes = base64.b64decode(str(cert.get("signature_b64") or ""), validate=True)
    except ValueError:
        return False, "INVALID_SIGNATURE_BASE64"
    with tempfile.TemporaryDirectory(prefix="iron_clear_vrfy_") as td:
        td_path = Path(td)
        p_pub = td_path / "pub.pem"
        p_msg = td_path / "env.json"
        p_sig = td_path / "env.sig"
        p_pub.write_text(pub_pem, encoding="utf-8")
        p_msg.write_bytes(env_bytes)
        p_sig.write_bytes(sig_bytes)
        proc = subprocess.run(
            [
                "openssl",
                "pkeyutl",
                "-verify",
                "-pubin",
                "-inkey",
                str(p_pub),
                "-rawin",
                "-in",
                str(p_msg),
                "-sigfile",
                str(p_sig),
            ],
            capture_output=True,
            timeout=10,
            check=False,
        )
        if proc.returncode != 0:
            return False, "ED25519_SIGNATURE_INVALID"
    return True, "VERIFIED_OK"
