"""Zero-Dependency Python x402 Paid-Card Buyer SDK for Causal Bazaar (store-v2).

Security & Protocol Guarantees:
  - Zero third-party runtime dependencies (Python 3.12+ standard library only).
  - Never loads or reads real private keys from disk/env; uses an explicit injected
    signer callback (`PaymentSigner`) for EIP-712 ERC-3009 USDC authorizations.
  - Pure-Python Ethereum Keccak-256 (0x01 padding) + EIP-712 `TransferWithAuthorization`
    builder verified bit-exact against Base Mainnet USDC (`eip155:8453`,
    canonical Circle ERC-20 USDC contract).
  - Hard `max_price_micros` & thread-safe `session_budget_micros` reservation ledger
    enforced fail-closed across pre-flight, request body, HTTP 402 quote check,
    unresolved `unknown` lock-in, anti-spoofed `idempotent_replay`, and post-charge audit.
  - Strict `Idempotency-Key` immutability across transport/402 retries; `unknown`
    outcomes NEVER re-invoke `/use/{card_id}` and reconcile via `GET /receipt/{run_id}`.
  - Anti-spoofing pinning (`payTo`, `network`, `chainId`, `asset`, `scheme`, EIP-712
    token metadata, `resource` binding, EIP-55 checksums, TTL bounds, duplicate security
    header detection), anti-redirect protection, HTTPS enforcement for remote hosts,
    strict secret redaction, and zero `ResourceWarning` leaks.
"""
from __future__ import annotations

import base64
import dataclasses
import hashlib
import hmac
import http.client
import json
import math
import re
import secrets
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Callable

SDK_VERSION = "2.0.0"
DEFAULT_BASE_URL = "https://store-v2.206.189.67.53.sslip.io"
BASE_MAINNET_CHAIN_ID = 8453
BASE_MAINNET_NETWORK = "eip155:8453"
# Canonical public Circle USDC ERC-20 contract on Base Mainnet (chainId 8453)
BASE_MAINNET_USDC_CONTRACT = "0x" + "".join(("833589fC", "D6eDb6E0", "8f4c7C32", "D4f71b54", "bdA02913"))
BASE_MAINNET_USDC_NAME = "USD Coin"
BASE_MAINNET_USDC_VERSION = "2"
BASE_MAINNET_USDC_DECIMALS = 6

MAX_SAFE_MICROS = (1 << 53) - 1  # Cross-language parity with JS Number.MAX_SAFE_INTEGER
MAX_402_HEADER_BYTES = 64 * 1024
MAX_RESPONSE_BYTES = 4 * 1024 * 1024
MAX_DEFAULT_AUTH_TTL_SEC = 300

_EVM_ADDR_RE = re.compile(r"^0x[0-9a-fA-F]{40}$")
_BYTES32_RE = re.compile(r"^0x[0-9a-fA-F]{64}$")
_SIG65_RE = re.compile(r"^0x[0-9a-fA-F]{130}$")
_IDEM_KEY_RE = re.compile(r"^[A-Za-z0-9._:-]{8,128}$")
_CARD_ID_RE = re.compile(r"^[A-Za-z0-9._:@/-]{1,160}$")
_RUN_ID_RE = re.compile(r"^[A-Za-z0-9._-]{1,128}$")
_STRICT_B64_CHARS_RE = re.compile(r"^[A-Za-z0-9+/_-]+={0,2}$")
_SECURITY_SINGLETON_HEADERS = frozenset(
    {
        "payment-required",
        "x-payment-required",
        "payment-response",
        "x-payment-response",
        "location",
    }
)
_SECRET_PATTERNS = (
    re.compile(r"\bsk2_[A-Za-z0-9._-]+\b"),
    re.compile(r"\bBearer\s+[A-Za-z0-9._~+/=-]+\b", re.IGNORECASE),
    re.compile(r"\b(?:ghp|dtn|e2b|jina|bb_live|hb|pk_test|pk_live|sk_test|sk_live)_[A-Za-z0-9._-]+\b"),
    re.compile(r"\bfc-[A-Za-z0-9._-]{8,}\b"),
)

# ---------------------------------------------------------------------------
# Typed Exceptions (with automatic secret redaction)
# ---------------------------------------------------------------------------


def redact_secrets(text: str) -> str:
    out = str(text)
    for pat in _SECRET_PATTERNS:
        out = pat.sub("[REDACTED]", out)
    return out


class X402BuyerError(Exception):
    """Base error for x402 Bazaar Buyer SDK."""

    def __init__(self, message: str, *, code: str = "x402_error") -> None:
        self.code = code
        super().__init__(redact_secrets(message))


class X402ValidationError(X402BuyerError):
    """Invalid caller input, URL, address, or malformed protocol data."""


class X402SecurityError(X402BuyerError):
    """Anti-spoofing pin mismatch, redirect block, or cryptographic failure."""


class BudgetCapExceededError(X402BuyerError):
    """Price or cumulative spend exceeds caller max_price_micros / session cap."""

    def __init__(
        self,
        message: str,
        *,
        required_micros: int,
        max_price_micros: int,
        challenge: PaymentChallenge | None = None,
        code: str = "exceeds_max_price_micros",
    ) -> None:
        self.required_micros = required_micros
        self.max_price_micros = max_price_micros
        self.challenge = challenge
        super().__init__(message, code=code)


class PaymentRequiredError(X402BuyerError):
    """HTTP 402 received and not auto-settled (no signer, disabled auto-pay, or native 402)."""

    def __init__(
        self,
        message: str,
        *,
        challenge: PaymentChallenge,
        code: str = "payment_required",
    ) -> None:
        self.challenge = challenge
        super().__init__(message, code=code)


class X402HttpError(X402BuyerError):
    """Unexpected HTTP error from Bazaar gateway."""

    def __init__(
        self,
        message: str,
        *,
        status: int,
        body: Any = None,
        raw_http_sha256: str = "",
        code: str = "http_error",
    ) -> None:
        self.status = status
        self.body = body
        self.raw_http_sha256 = raw_http_sha256
        super().__init__(message, code=code)


# ---------------------------------------------------------------------------
# Pure-Python Ethereum Keccak-256 (0x01 domain separation, NOT NIST SHA3-256)
# ---------------------------------------------------------------------------

_MASK64 = (1 << 64) - 1
_KECCAK_RC = (
    0x0000000000000001, 0x0000000000008082, 0x800000000000808A, 0x8000000080008000,
    0x000000000000808B, 0x0000000080000001, 0x8000000080008081, 0x8000000000008009,
    0x000000000000008A, 0x0000000000000088, 0x0000000080008009, 0x000000008000000A,
    0x000000008000808B, 0x800000000000008B, 0x8000000000008089, 0x8000000000008003,
    0x8000000000008002, 0x8000000000000080, 0x000000000000800A, 0x800000008000000A,
    0x8000000080008081, 0x8000000000008080, 0x0000000080000001, 0x8000000080008008,
)
_KECCAK_ROT = (
    (0, 36, 3, 41, 18),
    (1, 44, 10, 45, 2),
    (62, 6, 43, 15, 61),
    (28, 55, 25, 21, 56),
    (27, 20, 39, 8, 14),
)


def _rotl64(val: int, shift: int) -> int:
    return ((val << shift) | (val >> (64 - shift))) & _MASK64


def _keccak_f1600(lanes: list[int]) -> None:
    for rc in _KECCAK_RC:
        c = [lanes[x] ^ lanes[x + 5] ^ lanes[x + 10] ^ lanes[x + 15] ^ lanes[x + 20] for x in range(5)]
        d = [c[(x - 1) % 5] ^ _rotl64(c[(x + 1) % 5], 1) for x in range(5)]
        for x in range(5):
            dx = d[x]
            for y in range(0, 25, 5):
                lanes[x + y] ^= dx
        b = [0] * 25
        for x in range(5):
            for y in range(5):
                b[y + 5 * ((2 * x + 3 * y) % 5)] = _rotl64(lanes[x + 5 * y], _KECCAK_ROT[x][y])
        for y in range(0, 25, 5):
            t0, t1, t2, t3, t4 = b[y], b[y + 1], b[y + 2], b[y + 3], b[y + 4]
            lanes[y] = t0 ^ ((~t1 & _MASK64) & t2)
            lanes[y + 1] = t1 ^ ((~t2 & _MASK64) & t3)
            lanes[y + 2] = t2 ^ ((~t3 & _MASK64) & t4)
            lanes[y + 3] = t3 ^ ((~t4 & _MASK64) & t0)
            lanes[y + 4] = t4 ^ ((~t0 & _MASK64) & t1)
        lanes[0] ^= rc


def keccak256(data: bytes) -> bytes:
    """Compute Ethereum Keccak-256 (rate=136 bytes, pad=0x01..0x80)."""
    if not isinstance(data, (bytes, bytearray, memoryview)):
        raise X402ValidationError("keccak256 input must be bytes", code="invalid_bytes")
    raw = bytes(data)
    rate = 136
    lanes = [0] * 25
    pad_len = rate - (len(raw) % rate)
    padded = bytearray(raw)
    if pad_len == 1:
        padded.append(0x81)
    else:
        padded.append(0x01)
        padded.extend(b"\x00" * (pad_len - 2))
        padded.append(0x80)
    for offset in range(0, len(padded), rate):
        block = padded[offset : offset + rate]
        for i in range(rate // 8):
            lanes[i] ^= int.from_bytes(block[i * 8 : (i + 1) * 8], "little")
        _keccak_f1600(lanes)
    out = bytearray()
    for i in range(4):
        out.extend(lanes[i].to_bytes(8, "little"))
    return bytes(out)


def keccak256_hex(data: bytes) -> str:
    return "0x" + keccak256(data).hex()


# ---------------------------------------------------------------------------
# EIP-55 Address Validation, Budget/Numeric Validation & Sanitization
# ---------------------------------------------------------------------------


def to_checksum_address(address: str) -> str:
    if not isinstance(address, str) or not _EVM_ADDR_RE.match(address):
        raise X402ValidationError(f"invalid EVM address format: {address!r}", code="invalid_address")
    lower_hex = address[2:].lower()
    digest = keccak256(lower_hex.encode("ascii")).hex()
    chars = ["0x"]
    for ch, hch in zip(lower_hex, digest):
        if ch in "abcdef" and int(hch, 16) >= 8:
            chars.append(ch.upper())
        else:
            chars.append(ch)
    return "".join(chars)


def normalize_evm_address(address: str, *, allow_zero: bool = False) -> str:
    """Validate EVM address format, EIP-55 mixed-case checksum, and non-zero guard."""
    if not isinstance(address, str) or not _EVM_ADDR_RE.match(address):
        raise X402ValidationError(f"invalid EVM address: {address!r}", code="invalid_address")
    body = address[2:]
    checksummed = to_checksum_address(address)
    if body != body.lower() and body != body.upper() and address != checksummed:
        raise X402SecurityError(
            f"EIP-55 checksum mismatch for address {address}",
            code="invalid_checksum_address",
        )
    if not allow_zero and checksummed.lower() == "0x" + ("0" * 40):
        raise X402SecurityError("zero EVM address is forbidden", code="zero_address")
    return checksummed


def validate_budget_micros(value: Any, *, field_name: str = "max_price_micros") -> int:
    """Fail-closed integer budget validation (rejects bool, float, NaN, negative, overflow)."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise X402ValidationError(
            f"{field_name} must be an exact non-negative integer, got {type(value).__name__}",
            code="invalid_budget_cap",
        )
    if value < 0 or value > MAX_SAFE_MICROS:
        raise X402ValidationError(
            f"{field_name} must be in [0, {MAX_SAFE_MICROS}], got {value}",
            code="invalid_budget_cap",
        )
    return value


def _validate_strict_int_range(value: Any, lo: int, hi: int, *, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise X402ValidationError(
            f"{field_name} must be an exact integer, got {type(value).__name__}",
            code="invalid_integer",
        )
    if value < lo or value > hi:
        raise X402ValidationError(f"{field_name} must be in [{lo}, {hi}], got {value}", code="invalid_integer")
    return value


def _validate_timeout_sec(value: Any, *, field_name: str = "timeout_sec") -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value <= 0
        or value > 120.0
    ):
        raise X402ValidationError(f"{field_name} must be finite in (0, 120]", code="invalid_timeout")
    return float(value)


def _validate_nonneg_delay_sec(value: Any, *, field_name: str = "delay_sec") -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value < 0
        or value > 60.0
    ):
        raise X402ValidationError(f"{field_name} must be finite in [0, 60]", code="invalid_delay")
    return float(value)


def _extract_nonneg_micros(
    obj: dict[str, Any],
    keys: tuple[str, ...],
    *,
    default: int = 0,
) -> tuple[bool, int]:
    """Explicitly check `is not None` (never truthy `or`) and validate exact integer micros."""
    for key in keys:
        if key in obj and obj[key] is not None:
            return True, validate_budget_micros(obj[key], field_name=key)
    return False, validate_budget_micros(default, field_name="default_micros")


def validate_uint256(value: Any, *, field_name: str = "value") -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise X402ValidationError(
            f"{field_name} must be an exact integer, got {type(value).__name__}",
            code="invalid_uint256",
        )
    if value < 0 or value >= (1 << 256):
        raise X402ValidationError(f"{field_name} out of uint256 range", code="invalid_uint256")
    return value


def validate_idem_key(idem_key: str | None) -> str:
    if idem_key is None:
        return f"x402_{secrets.token_hex(16)}"
    if not isinstance(idem_key, str) or not _IDEM_KEY_RE.match(idem_key):
        raise X402ValidationError(
            "idem_key must match ^[A-Za-z0-9._:-]{8,128}$ (no whitespace or CRLF)",
            code="invalid_idem_key",
        )
    return idem_key


def validate_card_id(card_id: str) -> str:
    if not isinstance(card_id, str) or not _CARD_ID_RE.match(card_id):
        raise X402ValidationError("invalid card_id format", code="invalid_card_id")
    segments = card_id.split("/")
    if any(seg in ("", ".", "..") or ".." in seg for seg in segments):
        raise X402SecurityError("card_id contains forbidden path traversal segment", code="invalid_card_id")
    return card_id


def validate_run_id(run_id: str) -> str:
    if (
        not isinstance(run_id, str)
        or not _RUN_ID_RE.match(run_id)
        or run_id in (".", "..")
        or ".." in run_id
    ):
        raise X402ValidationError("invalid run_id format", code="invalid_run_id")
    return run_id


def canonicalize_network(network: str) -> str:
    if not isinstance(network, str):
        raise X402ValidationError("network must be a string", code="invalid_network")
    norm = network.strip().lower()
    if norm in ("eip155:8453", "base", "base-mainnet"):
        return BASE_MAINNET_NETWORK
    if norm in ("eip155:84532", "base-sepolia"):
        return "eip155:84532"
    return norm


def validate_base_url(base_url: str) -> str:
    if not isinstance(base_url, str) or not base_url.strip():
        raise X402ValidationError("base_url is required", code="invalid_url")
    raw = base_url.strip()
    if any(ch in raw for ch in ("\r", "\n", "\t", " ", "\x00")):
        raise X402ValidationError("base_url contains forbidden whitespace/control chars", code="invalid_url")
    parsed = urllib.parse.urlsplit(raw)
    if parsed.username or parsed.password:
        raise X402SecurityError("credentials in URL are forbidden", code="invalid_url")
    if "?" in raw or "#" in raw or parsed.query or parsed.fragment:
        raise X402ValidationError("base_url must not contain query string or fragment", code="invalid_url")
    scheme = (parsed.scheme or "").lower()
    host = (parsed.hostname or "").lower()
    if not host:
        raise X402ValidationError("base_url missing host", code="invalid_url")
    if scheme == "https":
        return raw.rstrip("/")
    if scheme == "http" and host in ("127.0.0.1", "localhost", "::1"):
        return raw.rstrip("/")
    raise X402SecurityError(
        f"refusing insecure non-HTTPS remote URL scheme={scheme!r} host={host!r}",
        code="insecure_url",
    )


def _normalize_resource_url(url: str) -> str:
    parsed = urllib.parse.urlsplit(url.strip())
    scheme = (parsed.scheme or "").lower()
    netloc = (parsed.netloc or "").lower()
    path = urllib.parse.unquote(parsed.path).rstrip("/")
    return f"{scheme}://{netloc}{path}"


# ---------------------------------------------------------------------------
# EIP-712 + ERC-3009 TransferWithAuthorization Construction
# ---------------------------------------------------------------------------

EIP712_DOMAIN_TYPEHASH = keccak256(
    b"EIP712Domain(string name,string version,uint256 chainId,address verifyingContract)"
)
TRANSFER_WITH_AUTHORIZATION_TYPEHASH = keccak256(
    b"TransferWithAuthorization(address from,address to,uint256 value,uint256 validAfter,uint256 validBefore,bytes32 nonce)"
)


def _abi_uint256(val: int) -> bytes:
    return validate_uint256(val).to_bytes(32, "big")


def _abi_address(addr: str) -> bytes:
    norm = normalize_evm_address(addr, allow_zero=False)
    return (b"\x00" * 12) + bytes.fromhex(norm[2:])


def _abi_bytes32(hex_val: str) -> bytes:
    if not isinstance(hex_val, str) or not _BYTES32_RE.match(hex_val):
        raise X402ValidationError("nonce must be 32-byte 0x hex string", code="invalid_nonce")
    return bytes.fromhex(hex_val[2:])


def compute_eip712_domain_separator(
    *,
    name: str = BASE_MAINNET_USDC_NAME,
    version: str = BASE_MAINNET_USDC_VERSION,
    chain_id: int = BASE_MAINNET_CHAIN_ID,
    verifying_contract: str = BASE_MAINNET_USDC_CONTRACT,
) -> bytes:
    encoded = b"".join(
        (
            EIP712_DOMAIN_TYPEHASH,
            keccak256(name.encode("utf-8")),
            keccak256(version.encode("utf-8")),
            _abi_uint256(chain_id),
            _abi_address(verifying_contract),
        )
    )
    return keccak256(encoded)


BASE_MAINNET_USDC_DOMAIN_SEPARATOR = "0x" + compute_eip712_domain_separator().hex()


@dataclasses.dataclass(frozen=True)
class EIP712TransferAuthorization:
    from_address: str
    to_address: str
    value_micros: int
    valid_after: int
    valid_before: int
    nonce: str
    chain_id: int
    verifying_contract: str
    token_name: str
    token_version: str
    domain_separator: str
    struct_hash: str
    digest: str
    typed_data: dict[str, Any]

    def to_x402_authorization_dict(self) -> dict[str, str]:
        return {
            "from": self.from_address,
            "to": self.to_address,
            "value": str(self.value_micros),
            "validAfter": str(self.valid_after),
            "validBefore": str(self.valid_before),
            "nonce": self.nonce,
        }


def build_usdc_transfer_authorization(
    *,
    from_address: str,
    to_address: str,
    value_micros: int,
    max_price_micros: int,
    valid_after: int | None = None,
    valid_before: int | None = None,
    nonce: str | None = None,
    now_ts: int | None = None,
    max_ttl_seconds: int = MAX_DEFAULT_AUTH_TTL_SEC,
    chain_id: int = BASE_MAINNET_CHAIN_ID,
    verifying_contract: str = BASE_MAINNET_USDC_CONTRACT,
    token_name: str = BASE_MAINNET_USDC_NAME,
    token_version: str = BASE_MAINNET_USDC_VERSION,
) -> EIP712TransferAuthorization:
    """Build and hash an EIP-712 ERC-3009 USDC TransferWithAuthorization offline."""
    cap = validate_budget_micros(max_price_micros, field_name="max_price_micros")
    val = validate_budget_micros(value_micros, field_name="value_micros")
    if val <= 0:
        raise X402ValidationError("USDC authorization value_micros must be > 0", code="invalid_amount")
    if val > cap:
        raise BudgetCapExceededError(
            f"USDC authorization value ({val} micros) exceeds max_price_micros ({cap} micros)",
            required_micros=val,
            max_price_micros=cap,
        )

    norm_from = normalize_evm_address(from_address, allow_zero=False)
    norm_to = normalize_evm_address(to_address, allow_zero=False)
    norm_contract = normalize_evm_address(verifying_contract, allow_zero=False)
    cid_int = _validate_strict_int_range(chain_id, 1, MAX_SAFE_MICROS, field_name="chain_id")

    now_sec = int(time.time()) if now_ts is None else validate_uint256(now_ts, field_name="now_ts")
    ttl_limit = _validate_strict_int_range(max_ttl_seconds, 1, 3600, field_name="max_ttl_seconds")

    va = max(0, now_sec - 30) if valid_after is None else validate_uint256(valid_after, field_name="valid_after")
    vb = (now_sec + min(60, ttl_limit)) if valid_before is None else validate_uint256(valid_before, field_name="valid_before")

    if va >= vb:
        raise X402SecurityError("validAfter must be strictly less than validBefore", code="invalid_validity_window")
    if vb <= now_sec:
        raise X402SecurityError("validBefore is already expired", code="expired_authorization")
    if (vb - now_sec) > ttl_limit:
        raise X402SecurityError(
            f"authorization TTL ({vb - now_sec}s) exceeds max_ttl_seconds ({ttl_limit}s)",
            code="excessive_authorization_ttl",
        )

    norm_nonce = ("0x" + secrets.token_hex(32)) if nonce is None else nonce.lower()
    nonce_bytes = _abi_bytes32(norm_nonce)

    domain_sep = compute_eip712_domain_separator(
        name=token_name,
        version=token_version,
        chain_id=cid_int,
        verifying_contract=norm_contract,
    )
    struct_hash = keccak256(
        b"".join(
            (
                TRANSFER_WITH_AUTHORIZATION_TYPEHASH,
                _abi_address(norm_from),
                _abi_address(norm_to),
                _abi_uint256(val),
                _abi_uint256(va),
                _abi_uint256(vb),
                nonce_bytes,
            )
        )
    )
    digest = keccak256(b"\x19\x01" + domain_sep + struct_hash)

    typed_data: dict[str, Any] = {
        "types": {
            "EIP712Domain": [
                {"name": "name", "type": "string"},
                {"name": "version", "type": "string"},
                {"name": "chainId", "type": "uint256"},
                {"name": "verifyingContract", "type": "address"},
            ],
            "TransferWithAuthorization": [
                {"name": "from", "type": "address"},
                {"name": "to", "type": "address"},
                {"name": "value", "type": "uint256"},
                {"name": "validAfter", "type": "uint256"},
                {"name": "validBefore", "type": "uint256"},
                {"name": "nonce", "type": "bytes32"},
            ],
        },
        "primaryType": "TransferWithAuthorization",
        "domain": {
            "name": token_name,
            "version": token_version,
            "chainId": cid_int,
            "verifyingContract": norm_contract,
        },
        "message": {
            "from": norm_from,
            "to": norm_to,
            "value": str(val),
            "validAfter": str(va),
            "validBefore": str(vb),
            "nonce": norm_nonce,
        },
    }

    return EIP712TransferAuthorization(
        from_address=norm_from,
        to_address=norm_to,
        value_micros=val,
        valid_after=va,
        valid_before=vb,
        nonce=norm_nonce,
        chain_id=cid_int,
        verifying_contract=norm_contract,
        token_name=token_name,
        token_version=token_version,
        domain_separator="0x" + domain_sep.hex(),
        struct_hash="0x" + struct_hash.hex(),
        digest="0x" + digest.hex(),
        typed_data=typed_data,
    )


# ---------------------------------------------------------------------------
# Pure-Python secp256k1 ecrecover + Offline-Test-Only RFC-6979 Signer
# ---------------------------------------------------------------------------

_SECP_P = (1 << 256) - (1 << 32) - 977
_SECP_N = int("FFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFE" "BAAEDCE6AF48A03BBFD25E8CD0364141", 16)
_SECP_HALF_N = _SECP_N // 2
_SECP_GX = int("79BE667EF9DCBBAC55A06295CE870B07" "029BFCDB2DCE28D959F2815B16F81798", 16)
_SECP_GY = int("483ADA7726A3C4655DA4FBFC0E1108A8" "FD17B448A68554199C47D08FFB10D4B8", 16)
_SECP_G = (_SECP_GX, _SECP_GY)


def _point_add(p1: tuple[int, int] | None, p2: tuple[int, int] | None) -> tuple[int, int] | None:
    if p1 is None:
        return p2
    if p2 is None:
        return p1
    x1, y1 = p1
    x2, y2 = p2
    if x1 == x2:
        if (y1 + y2) % _SECP_P == 0:
            return None
        lam = (3 * x1 * x1) * pow(2 * y1, -1, _SECP_P) % _SECP_P
    else:
        lam = (y2 - y1) * pow((x2 - x1) % _SECP_P, -1, _SECP_P) % _SECP_P
    x3 = (lam * lam - x1 - x2) % _SECP_P
    y3 = (lam * (x1 - x3) - y1) % _SECP_P
    return (x3, y3)


def _point_mul(k: int, pt: tuple[int, int] = _SECP_G) -> tuple[int, int] | None:
    k = k % _SECP_N
    if k == 0:
        return None
    res: tuple[int, int] | None = None
    addend: tuple[int, int] | None = pt
    while k:
        if k & 1:
            res = _point_add(res, addend)
        addend = _point_add(addend, addend)
        k >>= 1
    return res


def _pubkey_to_address(pt: tuple[int, int]) -> str:
    raw = pt[0].to_bytes(32, "big") + pt[1].to_bytes(32, "big")
    return to_checksum_address("0x" + keccak256(raw)[-20:].hex())


def _rfc6979_sign(priv_int: int, digest32: bytes) -> tuple[int, int, int]:
    """RFC 6979 §3.2 deterministic secp256k1 signing with complete r==0 / s==0 retry loop."""
    x = priv_int.to_bytes(32, "big")
    z = int.from_bytes(digest32, "big")
    h1 = (z % _SECP_N).to_bytes(32, "big")
    v = b"\x01" * 32
    k_mac = b"\x00" * 32
    k_mac = hmac.new(k_mac, v + b"\x00" + x + h1, hashlib.sha256).digest()
    v = hmac.new(k_mac, v, hashlib.sha256).digest()
    k_mac = hmac.new(k_mac, v + b"\x01" + x + h1, hashlib.sha256).digest()
    v = hmac.new(k_mac, v, hashlib.sha256).digest()
    while True:
        v = hmac.new(k_mac, v, hashlib.sha256).digest()
        cand = int.from_bytes(v, "big")
        if 1 <= cand < _SECP_N:
            r_pt = _point_mul(cand, _SECP_G)
            if r_pt is not None:
                r = r_pt[0] % _SECP_N
                if r != 0:
                    s = (pow(cand, -1, _SECP_N) * (z + r * priv_int)) % _SECP_N
                    if s != 0:
                        recid = r_pt[1] & 1
                        if s > _SECP_HALF_N:
                            s = _SECP_N - s
                            recid ^= 1
                        return r, s, 27 + recid
        k_mac = hmac.new(k_mac, v + b"\x00", hashlib.sha256).digest()
        v = hmac.new(k_mac, v, hashlib.sha256).digest()


def ecrecover_address(digest_hex: str, signature_hex: str) -> str:
    """Recover EIP-55 Ethereum address from 32-byte digest and 65-byte low-S signature."""
    if not isinstance(digest_hex, str) or not _BYTES32_RE.match(digest_hex):
        raise X402ValidationError("invalid 32-byte digest hex", code="invalid_digest")
    if not isinstance(signature_hex, str) or not _SIG65_RE.match(signature_hex):
        raise X402SecurityError("signature must be 65-byte 0x hex (r||s||v)", code="invalid_signature")
    sig = bytes.fromhex(signature_hex[2:])
    r = int.from_bytes(sig[0:32], "big")
    s = int.from_bytes(sig[32:64], "big")
    v = sig[64]
    if not (1 <= r < _SECP_N) or not (1 <= s <= _SECP_HALF_N):
        raise X402SecurityError("signature (r, s) invalid or high-S malleable", code="invalid_signature")
    if v in (27, 28):
        recid = v - 27
    elif v in (0, 1):
        recid = v
    else:
        raise X402SecurityError(f"invalid recovery id v={v}", code="invalid_signature")

    x = r
    y_sq = (pow(x, 3, _SECP_P) + 7) % _SECP_P
    y = pow(y_sq, (_SECP_P + 1) // 4, _SECP_P)
    if (y * y) % _SECP_P != y_sq:
        raise X402SecurityError("signature R point not on secp256k1", code="invalid_signature")
    if (y & 1) != recid:
        y = _SECP_P - y
    r_pt = (x, y)
    z = int.from_bytes(bytes.fromhex(digest_hex[2:]), "big")
    r_inv = pow(r, -1, _SECP_N)
    u1 = (-z * r_inv) % _SECP_N
    u2 = (s * r_inv) % _SECP_N
    q_pt = _point_add(_point_mul(u1, _SECP_G), _point_mul(u2, r_pt))
    if q_pt is None:
        raise X402SecurityError("ecrecover produced point at infinity", code="invalid_signature")
    return _pubkey_to_address(q_pt)


class OfflineTestSecp256k1Signer:
    """TEST-ONLY deterministic offline secp256k1 signer for EIP-712 unit verification.

    NEVER use with real mainnet funds or real private keys. Purely intended for
    deterministic offline unit tests & cross-language Python/TypeScript parity checks.
    """

    def __init__(self, synthetic_seed_bytes: bytes, *, acknowledge_test_only: bool = False) -> None:
        if not acknowledge_test_only:
            raise X402SecurityError(
                "OfflineTestSecp256k1Signer is strictly test-only; pass acknowledge_test_only=True",
                code="test_signer_guard",
            )
        if not isinstance(synthetic_seed_bytes, (bytes, bytearray)) or len(synthetic_seed_bytes) < 16:
            raise X402ValidationError("synthetic_seed_bytes must be >= 16 bytes", code="invalid_seed")
        derived = int.from_bytes(
            hashlib.sha256(b"E20_OFFLINE_TEST_ONLY:" + bytes(synthetic_seed_bytes)).digest(), "big"
        )
        priv = (derived % (_SECP_N - 1)) + 1
        self._priv = priv
        pub = _point_mul(priv, _SECP_G)
        assert pub is not None
        self.address = _pubkey_to_address(pub)

    def __repr__(self) -> str:
        return f"OfflineTestSecp256k1Signer(address={self.address!r}, test_only=True)"

    def __call__(self, typed_data: dict[str, Any], digest_hex: str) -> str:
        if not _BYTES32_RE.match(digest_hex):
            raise X402ValidationError("invalid digest_hex", code="invalid_digest")
        digest32 = bytes.fromhex(digest_hex[2:])
        r, s, v = _rfc6979_sign(self._priv, digest32)
        sig_bytes = r.to_bytes(32, "big") + s.to_bytes(32, "big") + bytes([v])
        return "0x" + sig_bytes.hex()


# ---------------------------------------------------------------------------
# Protocol Models: x402 Descriptor, Pin Policy, 402 Challenges & Results
# ---------------------------------------------------------------------------

PaymentSigner = Callable[[dict[str, Any], str], str]


@dataclasses.dataclass(frozen=True)
class X402PinPolicy:
    """Fail-closed pinning policy against spoofed 402 payment challenges."""

    expected_pay_to: str = ""
    expected_network: str = BASE_MAINNET_NETWORK
    expected_chain_id: int = BASE_MAINNET_CHAIN_ID
    expected_asset_contract: str = BASE_MAINNET_USDC_CONTRACT
    expected_scheme: str = "exact"
    expected_token_name: str = BASE_MAINNET_USDC_NAME
    expected_token_version: str = BASE_MAINNET_USDC_VERSION
    max_authorization_ttl_sec: int = MAX_DEFAULT_AUTH_TTL_SEC

    def __post_init__(self) -> None:
        norm_pay_to = normalize_evm_address(self.expected_pay_to) if self.expected_pay_to else ""
        norm_asset = normalize_evm_address(self.expected_asset_contract)
        norm_net = canonicalize_network(self.expected_network)
        cid = _validate_strict_int_range(self.expected_chain_id, 1, MAX_SAFE_MICROS, field_name="expected_chain_id")
        ttl = _validate_strict_int_range(
            self.max_authorization_ttl_sec, 1, 3600, field_name="max_authorization_ttl_sec"
        )
        if norm_net.startswith("eip155:") and norm_net != f"eip155:{cid}":
            raise X402ValidationError(
                f"expected_network ({norm_net}) does not match expected_chain_id ({cid})",
                code="invalid_pin_policy",
            )
        if not isinstance(self.expected_scheme, str) or not self.expected_scheme.strip():
            raise X402ValidationError("expected_scheme must be non-empty", code="invalid_pin_policy")
        if not isinstance(self.expected_token_name, str) or not self.expected_token_name:
            raise X402ValidationError("expected_token_name must be non-empty", code="invalid_pin_policy")
        if not isinstance(self.expected_token_version, str) or not self.expected_token_version:
            raise X402ValidationError("expected_token_version must be non-empty", code="invalid_pin_policy")
        object.__setattr__(self, "expected_pay_to", norm_pay_to)
        object.__setattr__(self, "expected_asset_contract", norm_asset)
        object.__setattr__(self, "expected_network", norm_net)
        object.__setattr__(self, "expected_chain_id", cid)
        object.__setattr__(self, "expected_scheme", self.expected_scheme.strip().lower())
        object.__setattr__(self, "max_authorization_ttl_sec", ttl)


@dataclasses.dataclass(frozen=True)
class X402Descriptor:
    enabled: bool
    readiness: str
    x402_version: int
    scheme: str
    network: str
    chain_id: int
    asset_symbol: str
    asset_decimals: int
    asset_contract: str
    pay_to: str
    min_amount_micros: int
    verify_endpoint: str
    trust_policy: dict[str, Any]
    raw_http_sha256: str

    def to_pin_policy(self, *, max_authorization_ttl_sec: int = MAX_DEFAULT_AUTH_TTL_SEC) -> X402PinPolicy:
        return X402PinPolicy(
            expected_pay_to=self.pay_to,
            expected_network=self.network,
            expected_chain_id=self.chain_id,
            expected_asset_contract=self.asset_contract,
            expected_scheme=self.scheme,
            max_authorization_ttl_sec=max_authorization_ttl_sec,
        )


@dataclasses.dataclass(frozen=True)
class X402PaymentRequirement:
    scheme: str
    network: str
    amount_micros: int
    pay_to: str
    asset_contract: str
    resource: str
    max_timeout_seconds: int
    token_name: str
    token_version: str
    raw: dict[str, Any]


@dataclasses.dataclass(frozen=True)
class PaymentChallenge:
    protocol: str  # "bazaar_native_402" | "x402_v1" | "x402_v2"
    x402_version: int
    error_code: str
    message: str
    card_id: str
    card_price_micros: int | None
    max_price_micros: int | None
    aborted_before_invoke: bool
    charged_micros: int
    accepts: tuple[X402PaymentRequirement, ...]
    raw_http_sha256: str


@dataclasses.dataclass(frozen=True)
class ReconcileResult:
    run_id: str
    idem_key: str
    outcome: str  # "ok" | "fail" | "unknown"
    reconciled: bool
    polls: int
    receipt: dict[str, Any]
    raw_http_sha256: str


@dataclasses.dataclass(frozen=True)
class InvokeResult:
    ok: bool
    card_id: str
    idem_key: str
    run_id: str
    outcome: str  # "ok" | "fail" | "unknown" | "recipe" | "away"
    charged_micros: int
    idempotent_replay: bool
    reconciled: bool
    reconcile_polls: int
    output: Any
    receipt_sig: str
    payment_response: dict[str, Any] | None
    raw_http_sha256: str
    raw_response: dict[str, Any]


# ---------------------------------------------------------------------------
# HTTP 402 Parsing, Pinned Validation & Outbound Header Assembly
# ---------------------------------------------------------------------------


def _decode_strict_base64(stripped: str, *, header_name: str) -> bytes:
    """Decode strict standard OR URL-safe base64 with canonical padding verification."""
    if not _STRICT_B64_CHARS_RE.match(stripped):
        raise X402ValidationError(f"{header_name} invalid base64 characters", code="invalid_402_header")
    # Disallow mixed standard + urlsafe alphabet in the same token
    if ("-" in stripped or "_" in stripped) and ("+" in stripped or "/" in stripped):
        raise X402ValidationError(f"{header_name} mixes standard and URL-safe base64", code="invalid_402_header")
    std = stripped.replace("-", "+").replace("_", "/")
    unpadded = std.rstrip("=")
    pad_count = len(std) - len(unpadded)
    if "=" in unpadded or len(unpadded) % 4 == 1:
        raise X402ValidationError(f"{header_name} malformed base64 padding", code="invalid_402_header")
    expected_pad = (4 - (len(unpadded) % 4)) % 4
    if pad_count not in (0, expected_pad):
        raise X402ValidationError(f"{header_name} non-canonical base64 padding", code="invalid_402_header")
    padded = unpadded + ("=" * expected_pad)
    try:
        decoded = base64.b64decode(padded, validate=True)
    except ValueError as exc:
        raise X402ValidationError(f"{header_name} invalid base64 payload", code="invalid_402_header") from exc
    if base64.b64encode(decoded).decode("ascii") != padded:
        raise X402ValidationError(f"{header_name} non-canonical trailing base64 bits", code="invalid_402_header")
    return decoded


def _decode_base64_json_header(raw_header: str, *, header_name: str) -> dict[str, Any]:
    if not isinstance(raw_header, str):
        raise X402ValidationError(f"{header_name} must be a string", code="invalid_402_header")
    stripped = raw_header.strip()
    if not stripped or len(stripped.encode("utf-8")) > MAX_402_HEADER_BYTES:
        raise X402SecurityError(
            f"{header_name} empty or exceeds {MAX_402_HEADER_BYTES} bytes",
            code="oversized_402_header",
        )
    if stripped.startswith("{"):
        text = stripped
    else:
        decoded = _decode_strict_base64(stripped, header_name=header_name)
        if len(decoded) > MAX_402_HEADER_BYTES:
            raise X402SecurityError(f"{header_name} decoded payload exceeds cap", code="oversized_402_header")
        try:
            text = decoded.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise X402ValidationError(f"{header_name} invalid UTF-8 payload", code="invalid_402_header") from exc
    try:
        obj = json.loads(text, parse_constant=lambda c: (_ for _ in ()).throw(ValueError(f"bad JSON constant {c}")))
    except ValueError as exc:
        raise X402ValidationError(f"{header_name} invalid JSON payload", code="invalid_402_header") from exc
    if not isinstance(obj, dict):
        raise X402ValidationError(f"{header_name} JSON root must be an object", code="invalid_402_header")
    return obj


def _parse_strict_amount_str_or_int(raw_val: Any, *, field_name: str) -> int:
    if isinstance(raw_val, bool):
        raise X402ValidationError(f"{field_name} cannot be boolean", code="invalid_amount")
    if isinstance(raw_val, int):
        return validate_budget_micros(raw_val, field_name=field_name)
    if isinstance(raw_val, str) and re.fullmatch(r"[0-9]{1,18}", raw_val.strip()):
        return validate_budget_micros(int(raw_val.strip()), field_name=field_name)
    raise X402ValidationError(f"{field_name} must be a non-negative integer string/int", code="invalid_amount")


def _parse_accepts_list(payload: dict[str, Any], *, version: int) -> tuple[X402PaymentRequirement, ...]:
    raw_accepts = payload.get("accepts")
    if not isinstance(raw_accepts, list) or not raw_accepts:
        raise X402ValidationError("x402 challenge missing non-empty accepts[]", code="invalid_402_challenge")
    if len(raw_accepts) > 32:
        raise X402SecurityError("x402 accepts[] exceeds maximum 32 entries", code="oversized_402_challenge")
    top_resource = payload.get("resource")
    default_resource = top_resource.get("url", "") if isinstance(top_resource, dict) else str(top_resource or "")
    out: list[X402PaymentRequirement] = []
    for item in raw_accepts:
        if not isinstance(item, dict):
            raise X402ValidationError("x402 accepts entry must be object", code="invalid_402_challenge")
        scheme = str(item.get("scheme") or "").strip().lower()
        network = canonicalize_network(str(item.get("network") or ""))
        amt_raw = item.get("amount") if version >= 2 and "amount" in item else item.get("maxAmountRequired", item.get("amount"))
        amount_micros = _parse_strict_amount_str_or_int(amt_raw, field_name="amount")
        pay_to = normalize_evm_address(str(item.get("payTo") or ""), allow_zero=False)
        asset_raw = item.get("asset")
        if isinstance(asset_raw, dict):
            asset_contract = normalize_evm_address(str(asset_raw.get("contract") or asset_raw.get("address") or ""), allow_zero=False)
        else:
            asset_contract = normalize_evm_address(str(asset_raw or ""), allow_zero=False)
        timeout_raw = item.get("maxTimeoutSeconds", 60)
        timeout_sec = _validate_strict_int_range(timeout_raw, 1, 3600, field_name="maxTimeoutSeconds")
        # Fail-closed: NEVER synthesize missing EIP-712 token name/version metadata
        extra = item.get("extra") if isinstance(item.get("extra"), dict) else {}
        t_name = str(extra["name"]) if isinstance(extra.get("name"), str) else ""
        t_ver = str(extra["version"]) if isinstance(extra.get("version"), str) else ""
        res_str = str(item.get("resource") or default_resource)
        out.append(
            X402PaymentRequirement(
                scheme=scheme,
                network=network,
                amount_micros=amount_micros,
                pay_to=pay_to,
                asset_contract=asset_contract,
                resource=res_str,
                max_timeout_seconds=timeout_sec,
                token_name=t_name,
                token_version=t_ver,
                raw=dict(item),
            )
        )
    return tuple(out)


def parse_http_402_challenge(
    headers: dict[str, str],
    raw_body: bytes,
) -> PaymentChallenge:
    """Parse Causal Bazaar native HTTP 402 OR standard x402 v1 / v2 HTTP 402 challenge."""
    sha = hashlib.sha256(raw_body).hexdigest()
    hdrs_low = {k.lower(): v for k, v in (headers or {}).items()}

    # 1. Standard x402 v2 header: PAYMENT-REQUIRED
    if "payment-required" in hdrs_low and hdrs_low["payment-required"].strip():
        obj = _decode_base64_json_header(hdrs_low["payment-required"], header_name="PAYMENT-REQUIRED")
        ver_raw = obj.get("x402Version", 2)
        if isinstance(ver_raw, bool) or not isinstance(ver_raw, int) or ver_raw not in (1, 2):
            raise X402ValidationError("unsupported x402Version in PAYMENT-REQUIRED", code="invalid_402_version")
        accepts = _parse_accepts_list(obj, version=ver_raw)
        return PaymentChallenge(
            protocol="x402_v2" if ver_raw >= 2 else "x402_v1",
            x402_version=ver_raw,
            error_code="x402_payment_required",
            message=str(obj.get("error") or "HTTP 402 PAYMENT-REQUIRED"),
            card_id="",
            card_price_micros=accepts[0].amount_micros,
            max_price_micros=None,
            aborted_before_invoke=True,
            charged_micros=0,
            accepts=accepts,
            raw_http_sha256=sha,
        )

    # 2. Standard x402 v1 header: X-PAYMENT-REQUIRED
    if "x-payment-required" in hdrs_low and hdrs_low["x-payment-required"].strip():
        obj = _decode_base64_json_header(hdrs_low["x-payment-required"], header_name="X-PAYMENT-REQUIRED")
        ver_raw = obj.get("x402Version", 1)
        if isinstance(ver_raw, bool) or not isinstance(ver_raw, int) or ver_raw not in (1, 2):
            raise X402ValidationError("unsupported x402Version in X-PAYMENT-REQUIRED", code="invalid_402_version")
        accepts = _parse_accepts_list(obj, version=ver_raw)
        return PaymentChallenge(
            protocol="x402_v1" if ver_raw == 1 else "x402_v2",
            x402_version=ver_raw,
            error_code="x402_payment_required",
            message=str(obj.get("error") or "HTTP 402 X-PAYMENT-REQUIRED"),
            card_id="",
            card_price_micros=accepts[0].amount_micros,
            max_price_micros=None,
            aborted_before_invoke=True,
            charged_micros=0,
            accepts=accepts,
            raw_http_sha256=sha,
        )

    # 3. JSON body: either x402 v1/v2 {x402Version, accepts} or Causal Bazaar store-v2 native 402
    if len(raw_body) > MAX_402_HEADER_BYTES:
        raise X402SecurityError("HTTP 402 body exceeds 64 KiB cap", code="oversized_402_body")
    try:
        body_obj = json.loads(
            raw_body.decode("utf-8"),
            parse_constant=lambda c: (_ for _ in ()).throw(ValueError(f"bad JSON constant {c}")),
        )
    except (UnicodeDecodeError, ValueError) as exc:
        raise X402ValidationError("HTTP 402 response body is not valid UTF-8 JSON", code="invalid_402_body") from exc
    if not isinstance(body_obj, dict):
        raise X402ValidationError("HTTP 402 JSON body must be an object", code="invalid_402_body")

    if "accepts" in body_obj and isinstance(body_obj.get("accepts"), list):
        ver_raw = body_obj.get("x402Version", 1)
        if isinstance(ver_raw, bool) or not isinstance(ver_raw, int) or ver_raw not in (1, 2):
            raise X402ValidationError("unsupported x402Version in 402 body", code="invalid_402_version")
        accepts = _parse_accepts_list(body_obj, version=ver_raw)
        return PaymentChallenge(
            protocol="x402_v2" if ver_raw >= 2 else "x402_v1",
            x402_version=ver_raw,
            error_code="x402_payment_required",
            message=str(body_obj.get("error") or "HTTP 402 Payment Required"),
            card_id="",
            card_price_micros=accepts[0].amount_micros,
            max_price_micros=None,
            aborted_before_invoke=True,
            charged_micros=0,
            accepts=accepts,
            raw_http_sha256=sha,
        )

    # Causal Bazaar store-v2 native 402 JSON
    code = str(body_obj.get("code") or "payment_required")
    err_msg = str(body_obj.get("error") or "HTTP 402 Payment Required")
    cp = body_obj.get("card_price_micros")
    mp = body_obj.get("max_price_micros")
    cm = body_obj.get("charged_micros")
    card_price = validate_budget_micros(cp, field_name="card_price_micros") if cp is not None else None
    max_price = validate_budget_micros(mp, field_name="max_price_micros") if mp is not None else None
    charged = validate_budget_micros(cm, field_name="charged_micros") if cm is not None else 0
    return PaymentChallenge(
        protocol="bazaar_native_402",
        x402_version=1,
        error_code=code,
        message=err_msg,
        card_id=str(body_obj.get("card_id") or ""),
        card_price_micros=card_price,
        max_price_micros=max_price,
        aborted_before_invoke=bool(body_obj.get("aborted_before_invoke", charged == 0)),
        charged_micros=charged,
        accepts=(),
        raw_http_sha256=sha,
    )


def select_verified_requirement(
    challenge: PaymentChallenge,
    *,
    max_price_micros: int,
    pin_policy: X402PinPolicy,
    expected_resource: str | None = None,
) -> X402PaymentRequirement:
    """Select an x402 accept entry ONLY if it matches EVERY pinned security parameter, resource & budget cap."""
    cap = validate_budget_micros(max_price_micros, field_name="max_price_micros")
    if not pin_policy.expected_pay_to:
        raise X402SecurityError(
            "expected_pay_to is unpinned; configure X402PinPolicy(expected_pay_to=...) or call get_x402_info(pin_from_response=True)",
            code="unpinned_pay_to",
        )
    if not challenge.accepts:
        raise X402ValidationError("402 challenge has no x402 accepts[] entries", code="no_x402_accepts")

    want_res_norm = _normalize_resource_url(expected_resource) if expected_resource else ""
    security_rejections: list[str] = []
    budget_rejections: list[int] = []
    for req in challenge.accepts:
        if req.scheme != pin_policy.expected_scheme:
            security_rejections.append(f"scheme={req.scheme!r}!=expected({pin_policy.expected_scheme!r})")
            continue
        if req.network != pin_policy.expected_network:
            security_rejections.append(f"network={req.network!r}!=expected({pin_policy.expected_network!r})")
            continue
        if req.asset_contract != pin_policy.expected_asset_contract:
            security_rejections.append(f"asset={req.asset_contract}!=expected({pin_policy.expected_asset_contract})")
            continue
        if req.pay_to != pin_policy.expected_pay_to:
            security_rejections.append(f"payTo={req.pay_to}!=expected({pin_policy.expected_pay_to})")
            continue
        if not req.token_name or not req.token_version:
            security_rejections.append("missing_eip712_extra_token_metadata")
            continue
        if req.token_name != pin_policy.expected_token_name or req.token_version != pin_policy.expected_token_version:
            security_rejections.append(
                f"eip712_token=({req.token_name!r},{req.token_version!r})!=({pin_policy.expected_token_name!r},{pin_policy.expected_token_version!r})"
            )
            continue
        if want_res_norm:
            if not req.resource or _normalize_resource_url(req.resource) != want_res_norm:
                security_rejections.append(f"resource_mismatch({req.resource!r})")
                continue
        if req.amount_micros <= 0:
            security_rejections.append("amount_micros<=0")
            continue
        if req.amount_micros > cap:
            budget_rejections.append(req.amount_micros)
            continue
        return req

    if budget_rejections:
        min_req = min(budget_rejections)
        raise BudgetCapExceededError(
            f"x402 required amount ({min_req} micros) exceeds max_price_micros ({cap} micros); aborted before signing",
            required_micros=min_req,
            max_price_micros=cap,
            challenge=challenge,
        )
    raise X402SecurityError(
        "No x402 payment requirement matched pinned security policy: " + "; ".join(security_rejections[:4]),
        code="x402_pin_mismatch",
    )


def build_x402_payment_header(
    requirement: X402PaymentRequirement,
    *,
    x402_version: int,
    payer_address: str,
    max_price_micros: int,
    signer: PaymentSigner,
    pin_policy: X402PinPolicy,
    now_ts: int | None = None,
    nonce: str | None = None,
    verify_signature: bool = True,
) -> tuple[str, str, EIP712TransferAuthorization]:
    """Construct verified x402 v1 (`X-PAYMENT`) or v2 (`PAYMENT-SIGNATURE`) header."""
    if x402_version not in (1, 2):
        raise X402ValidationError(f"unsupported x402_version={x402_version}", code="invalid_402_version")
    if not pin_policy.expected_pay_to:
        raise X402SecurityError(
            "expected_pay_to is unpinned; refusing to sign unpinned x402 authorization",
            code="unpinned_pay_to",
        )
    if (
        requirement.pay_to != pin_policy.expected_pay_to
        or requirement.network != pin_policy.expected_network
        or requirement.asset_contract != pin_policy.expected_asset_contract
        or requirement.scheme != pin_policy.expected_scheme
        or requirement.token_name != pin_policy.expected_token_name
        or requirement.token_version != pin_policy.expected_token_version
        or requirement.amount_micros <= 0
    ):
        raise X402SecurityError("requirement violated pin_policy before signing", code="x402_pin_mismatch")

    now_sec = int(time.time()) if now_ts is None else validate_uint256(now_ts, field_name="now_ts")
    eff_ttl = min(requirement.max_timeout_seconds, pin_policy.max_authorization_ttl_sec)
    auth = build_usdc_transfer_authorization(
        from_address=payer_address,
        to_address=requirement.pay_to,
        value_micros=requirement.amount_micros,
        max_price_micros=max_price_micros,
        valid_after=max(0, now_sec - 30),
        valid_before=now_sec + eff_ttl,
        nonce=nonce,
        now_ts=now_sec,
        max_ttl_seconds=pin_policy.max_authorization_ttl_sec,
        chain_id=pin_policy.expected_chain_id,
        verifying_contract=requirement.asset_contract,
        token_name=requirement.token_name,
        token_version=requirement.token_version,
    )
    signature_hex = signer(auth.typed_data, auth.digest)
    if not isinstance(signature_hex, str) or not _SIG65_RE.match(signature_hex):
        raise X402SecurityError("signer returned invalid 65-byte hex signature", code="invalid_signature")
    if verify_signature:
        recovered = ecrecover_address(auth.digest, signature_hex)
        if recovered != auth.from_address:
            raise X402SecurityError(
                f"signature ecrecover mismatch: recovered {recovered} != payer {auth.from_address}",
                code="signature_mismatch",
            )

    if x402_version == 2:
        envelope: dict[str, Any] = {
            "x402Version": 2,
            "resource": {"url": requirement.resource},
            "accepted": {
                "scheme": requirement.scheme,
                "network": requirement.network,
                "amount": str(requirement.amount_micros),
                "asset": requirement.asset_contract,
                "payTo": requirement.pay_to,
                "maxTimeoutSeconds": requirement.max_timeout_seconds,
                "extra": {"name": requirement.token_name, "version": requirement.token_version},
            },
            "payload": {
                "signature": signature_hex.lower(),
                "authorization": auth.to_x402_authorization_dict(),
            },
        }
        hdr_name = "PAYMENT-SIGNATURE"
    else:
        envelope = {
            "x402Version": 1,
            "scheme": requirement.scheme,
            "network": requirement.network,
            "payload": {
                "signature": signature_hex.lower(),
                "authorization": auth.to_x402_authorization_dict(),
            },
        }
        hdr_name = "X-PAYMENT"

    encoded = base64.b64encode(json.dumps(envelope, separators=(",", ":"), sort_keys=True).encode("utf-8")).decode("ascii")
    return hdr_name, encoded, auth


def parse_payment_response_header(headers: dict[str, str]) -> dict[str, Any] | None:
    hdrs_low = {k.lower(): v for k, v in (headers or {}).items()}
    for hkey in ("payment-response", "x-payment-response"):
        if hkey in hdrs_low and hdrs_low[hkey].strip():
            return _decode_base64_json_header(hdrs_low[hkey], header_name=hkey.upper())
    return None


# ---------------------------------------------------------------------------
# Hardened Zero-Dependency HTTP Client (No-Redirect, Thread-Safe Budget Ledger)
# ---------------------------------------------------------------------------


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):  # type: ignore[override]
        if fp is not None and hasattr(fp, "close"):
            try:
                fp.close()
            except OSError:
                pass
        raise X402SecurityError(
            f"HTTP {code} redirect blocked to protect Authorization/x402 headers",
            code="redirect_blocked",
        )


def _extract_headers_checked(header_items: list[tuple[str, str]]) -> dict[str, str]:
    """Build header dict while rejecting duplicate security-critical headers (anti-smuggling)."""
    seen_sec: dict[str, int] = {}
    out: dict[str, str] = {}
    for k, v in header_items:
        lk = k.lower()
        if lk in _SECURITY_SINGLETON_HEADERS:
            seen_sec[lk] = seen_sec.get(lk, 0) + 1
            if seen_sec[lk] > 1:
                raise X402SecurityError(
                    f"duplicate security header {k!r} detected in HTTP response",
                    code="duplicate_security_header",
                )
        out[k] = v
    return out


class X402BazaarClient:
    """Zero-dependency Causal Bazaar + x402 Buyer Client with hard budget & idempotency guards."""

    def __init__(
        self,
        *,
        base_url: str = DEFAULT_BASE_URL,
        bearer_token: str | None = None,
        default_max_price_micros: int | None = None,
        session_budget_micros: int | None = None,
        pin_policy: X402PinPolicy | None = None,
        allow_auto_pay: bool = False,
        timeout_sec: float = 30.0,
        user_agent: str = f"x402-bazaar-buyer-py/{SDK_VERSION}",
    ) -> None:
        self.base_url = validate_base_url(base_url)
        self._bearer_token = self._clean_bearer(bearer_token)
        self.default_max_price_micros = (
            validate_budget_micros(default_max_price_micros, field_name="default_max_price_micros")
            if default_max_price_micros is not None
            else None
        )
        self.session_budget_micros = (
            validate_budget_micros(session_budget_micros, field_name="session_budget_micros")
            if session_budget_micros is not None
            else None
        )
        self._budget_lock = threading.Lock()
        self.session_spent_micros = 0
        self.session_reserved_micros = 0
        self._accounted_idem_keys: dict[str, int] = {}
        self._paid_idem_keys: set[str] = set()
        self.pin_policy = pin_policy or X402PinPolicy()
        self.allow_auto_pay = bool(allow_auto_pay)
        self.timeout_sec = _validate_timeout_sec(timeout_sec, field_name="timeout_sec")
        self.user_agent = user_agent
        self._opener = urllib.request.build_opener(_NoRedirectHandler())
        self._closed = False

    @staticmethod
    def _clean_bearer(token: str | None) -> str:
        if token is None:
            return ""
        if not isinstance(token, str):
            raise X402ValidationError("bearer_token must be a string", code="invalid_token")
        tok = token.strip()
        if tok.lower().startswith("bearer "):
            tok = tok[7:].strip()
        if any(ch in tok for ch in ("\r", "\n", "\x00")) or any(ch.isspace() for ch in tok):
            raise X402ValidationError("bearer_token contains illegal whitespace/control characters", code="invalid_token")
        return tok

    def __repr__(self) -> str:
        return (
            f"X402BazaarClient(base_url={self.base_url!r}, auth={'set' if self._bearer_token else 'none'}, "
            f"session_spent_micros={self.session_spent_micros}, session_reserved_micros={self.session_reserved_micros}, "
            f"allow_auto_pay={self.allow_auto_pay})"
        )

    def __enter__(self) -> X402BazaarClient:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def close(self) -> None:
        if not self._closed:
            self._opener.close()
            self._closed = True

    def _raw_request(
        self,
        method: str,
        path: str,
        *,
        body: dict[str, Any] | None = None,
        extra_headers: dict[str, str] | None = None,
        send_auth: bool = True,
        timeout_sec: float | None = None,
    ) -> tuple[int, dict[str, str], bytes, str]:
        if self._closed:
            raise X402ValidationError("client is closed", code="client_closed")
        url = f"{self.base_url}{path}"
        hdrs: dict[str, str] = {
            "User-Agent": self.user_agent,
            "Accept": "application/json",
            "Connection": "close",
        }
        if send_auth and self._bearer_token:
            hdrs["Authorization"] = f"Bearer {self._bearer_token}"
        if extra_headers:
            for k, v in extra_headers.items():
                if any(ch in k or ch in v for ch in ("\r", "\n", "\x00")):
                    raise X402SecurityError(f"header {k!r} contains CRLF/null injection", code="header_injection")
                hdrs[k] = v
        data: bytes | None = None
        if body is not None:
            try:
                data = json.dumps(body, separators=(",", ":"), allow_nan=False).encode("utf-8")
            except (TypeError, ValueError) as exc:
                raise X402ValidationError(f"request body is not valid strict JSON: {exc}", code="invalid_json") from exc
            hdrs["Content-Type"] = "application/json"

        req = urllib.request.Request(url, data=data, headers=hdrs, method=method)
        eff_timeout = self.timeout_sec if timeout_sec is None else _validate_timeout_sec(timeout_sec)
        try:
            with self._opener.open(req, timeout=eff_timeout) as resp:
                status = int(resp.status)
                raw = resp.read(MAX_RESPONSE_BYTES + 1)
                header_items = list(resp.headers.items())
        except urllib.error.HTTPError as exc:
            status = int(exc.code)
            try:
                raw = exc.read(MAX_RESPONSE_BYTES + 1)
                header_items = list(exc.headers.items())
            finally:
                exc.close()
        if len(raw) > MAX_RESPONSE_BYTES:
            raise X402SecurityError(f"HTTP response exceeds {MAX_RESPONSE_BYTES} bytes", code="oversized_response")
        resp_hdrs = _extract_headers_checked(header_items)
        return status, resp_hdrs, raw, hashlib.sha256(raw).hexdigest()

    @staticmethod
    def _parse_json_object(raw: bytes, *, context: str) -> dict[str, Any]:
        try:
            obj = json.loads(
                raw.decode("utf-8"),
                parse_constant=lambda c: (_ for _ in ()).throw(ValueError(f"bad JSON constant {c}")),
            )
        except (UnicodeDecodeError, ValueError) as exc:
            raise X402ValidationError(f"{context}: invalid JSON response", code="invalid_json") from exc
        if not isinstance(obj, dict):
            raise X402ValidationError(f"{context}: expected JSON object", code="invalid_json")
        return obj

    @staticmethod
    def _try_parse_error_body(raw: bytes) -> Any:
        try:
            return json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, ValueError):
            return raw[:256].decode("utf-8", errors="replace")

    def get_x402_info(
        self,
        *,
        pin_from_response: bool = False,
        allow_pin_override: bool = False,
    ) -> X402Descriptor:
        status, _, raw, sha = self._raw_request("GET", "/x402/info", send_auth=False)
        if status != 200:
            raise X402HttpError(
                f"/x402/info failed (HTTP {status})",
                status=status,
                body=self._try_parse_error_body(raw),
                raw_http_sha256=sha,
            )
        obj = self._parse_json_object(raw, context="/x402/info")
        if not obj.get("ok"):
            raise X402HttpError("/x402/info returned ok=false", status=status, body=obj, raw_http_sha256=sha)
        asset = obj.get("asset") if isinstance(obj.get("asset"), dict) else {}
        x402_ver = _validate_strict_int_range(obj.get("x402Version", 1), 1, 2, field_name="x402Version")
        chain_id = _validate_strict_int_range(obj.get("chainId", BASE_MAINNET_CHAIN_ID), 1, MAX_SAFE_MICROS, field_name="chainId")
        decimals = _validate_strict_int_range(asset.get("decimals", BASE_MAINNET_USDC_DECIMALS), 0, 18, field_name="decimals")
        desc = X402Descriptor(
            enabled=bool(obj.get("enabled")),
            readiness=str(obj.get("readiness") or ""),
            x402_version=x402_ver,
            scheme=str(obj.get("scheme") or "exact").lower(),
            network=canonicalize_network(str(obj.get("network") or BASE_MAINNET_NETWORK)),
            chain_id=chain_id,
            asset_symbol=str(asset.get("symbol") or "USDC"),
            asset_decimals=decimals,
            asset_contract=normalize_evm_address(str(asset.get("contract") or BASE_MAINNET_USDC_CONTRACT)),
            pay_to=normalize_evm_address(str(obj.get("payTo") or obj.get("deposit_address") or "")),
            min_amount_micros=validate_budget_micros(obj.get("minAmountMicros", 10000), field_name="minAmountMicros"),
            verify_endpoint=validate_base_url(str(obj.get("verifyEndpoint") or f"{self.base_url}/api/wallet/usdc/verify")),
            trust_policy=dict(obj.get("trust_policy") or {}),
            raw_http_sha256=sha,
        )
        if pin_from_response:
            if not desc.enabled or desc.readiness != "ready":
                raise X402SecurityError(
                    f"refusing to pin /x402/info: enabled={desc.enabled}, readiness={desc.readiness!r}",
                    code="x402_not_ready",
                )
            new_pin = desc.to_pin_policy(max_authorization_ttl_sec=self.pin_policy.max_authorization_ttl_sec)
            differs = bool(self.pin_policy.expected_pay_to) and (
                new_pin.expected_pay_to != self.pin_policy.expected_pay_to
                or new_pin.expected_asset_contract != self.pin_policy.expected_asset_contract
                or new_pin.expected_network != self.pin_policy.expected_network
                or new_pin.expected_chain_id != self.pin_policy.expected_chain_id
                or new_pin.expected_scheme != self.pin_policy.expected_scheme
            )
            if differs and not allow_pin_override:
                raise X402SecurityError(
                    "remote /x402/info differs from existing pin_policy; pass allow_pin_override=True to accept",
                    code="x402_pin_override_required",
                )
            self.pin_policy = new_pin
        return desc

    def find_cards(
        self,
        query: str = "",
        *,
        gate: str = "",
        limit: int = 20,
        offset: int = 0,
        compact: bool = False,
    ) -> dict[str, Any]:
        lim = validate_budget_micros(limit, field_name="limit")
        off = validate_budget_micros(offset, field_name="offset")
        params: dict[str, str] = {"limit": str(lim), "offset": str(off)}
        if query:
            params["q"] = str(query)
        if gate:
            params["gate"] = str(gate)
        if compact:
            params["compact"] = "1"
        qs = urllib.parse.urlencode(params)
        status, _, raw, sha = self._raw_request("GET", f"/find?{qs}", send_auth=False)
        if status != 200:
            raise X402HttpError(
                f"/find failed (HTTP {status})", status=status, body=self._try_parse_error_body(raw), raw_http_sha256=sha
            )
        obj = self._parse_json_object(raw, context="/find")
        obj["raw_http_sha256"] = sha
        return obj

    def get_card(self, card_id: str) -> dict[str, Any]:
        cid = validate_card_id(card_id)
        status, _, raw, sha = self._raw_request(
            "GET", f"/card/{urllib.parse.quote(cid, safe='')}", send_auth=False
        )
        if status != 200:
            raise X402HttpError(
                f"/card/{cid} failed (HTTP {status})", status=status, body=self._try_parse_error_body(raw), raw_http_sha256=sha
            )
        obj = self._parse_json_object(raw, context=f"/card/{cid}")
        obj["raw_http_sha256"] = sha
        return obj

    def get_receipt(self, run_id: str) -> dict[str, Any]:
        rid = validate_run_id(run_id)
        status, _, raw, sha = self._raw_request(
            "GET", f"/receipt/{urllib.parse.quote(rid, safe='')}", send_auth=True
        )
        if status != 200:
            raise X402HttpError(
                f"/receipt/{rid} failed (HTTP {status})",
                status=status,
                body=self._try_parse_error_body(raw),
                raw_http_sha256=sha,
            )
        obj = self._parse_json_object(raw, context=f"/receipt/{rid}")
        obj["raw_http_sha256"] = sha
        return obj

    def reconcile_receipt(
        self,
        run_id: str,
        *,
        idem_key: str,
        max_polls: int = 6,
        base_delay_sec: float = 0.25,
        max_delay_sec: float = 4.0,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> ReconcileResult:
        """Idempotently reconcile an `unknown` run strictly via `GET /receipt/{run_id}`."""
        rid = validate_run_id(run_id)
        key = validate_idem_key(idem_key)
        polls_cap = _validate_strict_int_range(max_polls, 1, 30, field_name="max_polls")
        base_d = _validate_nonneg_delay_sec(base_delay_sec, field_name="base_delay_sec")
        max_d = _validate_nonneg_delay_sec(max_delay_sec, field_name="max_delay_sec")
        last_obj: dict[str, Any] = {}
        last_sha = ""
        for attempt in range(1, polls_cap + 1):
            try:
                obj = self.get_receipt(rid)
                last_obj = obj
                last_sha = str(obj.get("raw_http_sha256") or "")
                rec_node = (
                    obj["receipt"]
                    if isinstance(obj.get("receipt"), dict)
                    else (obj["run"] if isinstance(obj.get("run"), dict) else obj)
                )
                outcome = str(rec_node.get("outcome") or rec_node.get("status") or "unknown").lower()
                if outcome in ("ok", "fail"):
                    return ReconcileResult(
                        run_id=rid,
                        idem_key=key,
                        outcome=outcome,
                        reconciled=True,
                        polls=attempt,
                        receipt=rec_node,
                        raw_http_sha256=last_sha,
                    )
            except (X402HttpError, urllib.error.URLError, TimeoutError, http.client.HTTPException) as exc:
                if isinstance(exc, X402HttpError) and exc.status in (400, 401, 403):
                    raise
            if attempt < polls_cap:
                delay = min(max_d, base_d * (2 ** (attempt - 1)))
                if delay > 0:
                    sleep_fn(delay)
        return ReconcileResult(
            run_id=rid,
            idem_key=key,
            outcome="unknown",
            reconciled=False,
            polls=polls_cap,
            receipt=last_obj,
            raw_http_sha256=last_sha,
        )

    def _reserve_session_budget(self, cap: int, known_price: int | None) -> tuple[int, int]:
        """Atomically compute effective_cap and reserve session budget against concurrency races."""
        with self._budget_lock:
            if self.session_budget_micros is None:
                if known_price is not None and known_price > cap:
                    raise BudgetCapExceededError(
                        f"Known card price ({known_price} micros) exceeds max_price_micros ({cap} micros); aborted pre-flight",
                        required_micros=known_price,
                        max_price_micros=cap,
                    )
                return cap, 0
            remaining = max(0, self.session_budget_micros - self.session_spent_micros - self.session_reserved_micros)
            effective_cap = min(cap, remaining)
            if known_price is not None and known_price > effective_cap:
                raise BudgetCapExceededError(
                    f"Known card price ({known_price} micros) exceeds remaining session/call cap ({effective_cap} micros); aborted pre-flight",
                    required_micros=known_price,
                    max_price_micros=effective_cap,
                )
            reserve_amt = known_price if known_price is not None else effective_cap
            self.session_reserved_micros += reserve_amt
            return effective_cap, reserve_amt

    def _settle_session_budget(
        self,
        *,
        idem_key: str,
        reserved_amt: int,
        outcome: str,
        charged_micros: int,
        signed_x402_amount: int,
        effective_cap: int,
    ) -> int | None:
        """Finalize thread-safe session budget ledger; returns prior accounted micros if replay."""
        with self._budget_lock:
            prior_accounted = self._accounted_idem_keys.get(idem_key)
            if self.session_budget_micros is None:
                if outcome != "unknown" and charged_micros > 0 and prior_accounted is None:
                    self._accounted_idem_keys[idem_key] = charged_micros
                    self.session_spent_micros += charged_micros
                return prior_accounted

            # Release this call's in-flight reservation first
            self.session_reserved_micros = max(0, self.session_reserved_micros - reserved_amt)
            if outcome == "unknown":
                # Keep unresolved exposure locked so follow-up calls cannot bypass session_budget_micros!
                lock_amt = max(charged_micros, signed_x402_amount) if signed_x402_amount > 0 else max(charged_micros, reserved_amt)
                if prior_accounted is None:
                    self.session_reserved_micros += lock_amt
                return prior_accounted

            # Settled terminal outcome (ok / fail / away / recipe):
            # NEVER trust server-asserted idempotent_replay unless THIS client already accounted idem_key!
            if charged_micros > 0 and prior_accounted is None:
                self._accounted_idem_keys[idem_key] = charged_micros
                self.session_spent_micros += charged_micros
            return prior_accounted

    def _release_reservation(self, reserved_amt: int, *, lock_signed_amt: int = 0) -> None:
        if self.session_budget_micros is None:
            return
        with self._budget_lock:
            self.session_reserved_micros = max(0, self.session_reserved_micros - reserved_amt)
            if lock_signed_amt > 0:
                self.session_reserved_micros += lock_signed_amt

    def use_card(
        self,
        card_id: str,
        inputs: dict[str, Any] | None = None,
        *,
        max_price_micros: int | None = None,
        idem_key: str | None = None,
        known_card_price_micros: int | None = None,
        timeout_sec: float | None = None,
        signer: PaymentSigner | None = None,
        payer_address: str | None = None,
        max_transport_retries: int = 2,
        reconcile_unknown: bool = True,
        reconcile_max_polls: int = 6,
        retry_backoff_sec: float = 0.2,
        now_ts: int | None = None,
        nonce: str | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> InvokeResult:
        """Invoke a paid/free Bazaar card with hard budget cap, immutable Idempotency-Key & reconciliation."""
        cid = validate_card_id(card_id)
        if inputs is None:
            call_inputs: dict[str, Any] = {}
        elif isinstance(inputs, dict):
            call_inputs = dict(inputs)
        else:
            raise X402ValidationError("inputs must be a dict", code="invalid_inputs")

        raw_cap = self.default_max_price_micros if max_price_micros is None else max_price_micros
        if raw_cap is None:
            raise X402ValidationError(
                "max_price_micros is mandatory (pass per-call or set default_max_price_micros)",
                code="missing_budget_cap",
            )
        cap = validate_budget_micros(raw_cap, field_name="max_price_micros")
        known_p = (
            validate_budget_micros(known_card_price_micros, field_name="known_card_price_micros")
            if known_card_price_micros is not None
            else None
        )
        eff_timeout = self.timeout_sec if timeout_sec is None else _validate_timeout_sec(timeout_sec)
        retries_cap = _validate_strict_int_range(max_transport_retries, 0, 5, field_name="max_transport_retries")
        reconcile_polls = _validate_strict_int_range(reconcile_max_polls, 1, 30, field_name="reconcile_max_polls")
        backoff = _validate_nonneg_delay_sec(retry_backoff_sec, field_name="retry_backoff_sec")

        stable_idem = validate_idem_key(idem_key)
        path = f"/use/{urllib.parse.quote(cid, safe='')}"
        expected_resource = f"{self.base_url}{path}"

        # Defense Layer 1: atomic session budget check & reservation (immediately guarded by try/finally)
        effective_cap, reserved_amt = self._reserve_session_budget(cap, known_p)
        settled_ledger = False
        paid_retry_used = False
        signed_x402_amount = 0
        signed_valid_before = 0
        transport_attempts = 0
        try:
            body: dict[str, Any] = {
                "input": call_inputs,
                "idem_key": stable_idem,
                "max_price_micros": effective_cap,
                "max_cost_micros": effective_cap,
                "timeout_sec": min(60.0, max(1.0, eff_timeout)),
            }
            extra_hdrs: dict[str, str] = {"Idempotency-Key": stable_idem}
            while True:
                transport_attempts += 1
                try:
                    status, resp_hdrs, raw, sha = self._raw_request(
                        "POST",
                        path,
                        body=body,
                        extra_headers=extra_hdrs,
                        send_auth=True,
                        timeout_sec=eff_timeout,
                    )
                except (urllib.error.URLError, TimeoutError, http.client.HTTPException) as exc:
                    can_retry = transport_attempts <= retries_cap and (
                        not paid_retry_used or (int(time.time()) < signed_valid_before - 2)
                    )
                    if can_retry:
                        delay = backoff * (2 ** (transport_attempts - 1))
                        if delay > 0:
                            sleep_fn(delay)
                        continue
                    raise X402BuyerError(
                        f"transport failed after {transport_attempts} attempts (idem_key={stable_idem}): {exc}",
                        code="transport_error",
                    ) from exc

                # Transient gateway 502/503/504 before receipt: retry with EXACT SAME Idempotency-Key
                if status in (502, 503, 504):
                    can_retry = transport_attempts <= retries_cap and (
                        not paid_retry_used or (int(time.time()) < signed_valid_before - 2)
                    )
                    if can_retry:
                        delay = backoff * (2 ** (transport_attempts - 1))
                        if delay > 0:
                            sleep_fn(delay)
                        continue
                    raise X402HttpError(
                        f"POST {path} failed with HTTP {status} after {transport_attempts} attempts",
                        status=status,
                        body=self._try_parse_error_body(raw),
                        raw_http_sha256=sha,
                        code="gateway_unavailable",
                    )

                # HTTP 402 Payment Required / Budget Guard
                if status == 402:
                    challenge = parse_http_402_challenge(resp_hdrs, raw)
                    if challenge.protocol == "bazaar_native_402":
                        if challenge.error_code == "exceeds_max_price_micros" and challenge.card_price_micros is not None:
                            raise BudgetCapExceededError(
                                challenge.message,
                                required_micros=challenge.card_price_micros,
                                max_price_micros=effective_cap,
                                challenge=challenge,
                            )
                        raise PaymentRequiredError(challenge.message, challenge=challenge, code=challenge.error_code)

                    req_entry = select_verified_requirement(
                        challenge,
                        max_price_micros=effective_cap,
                        pin_policy=self.pin_policy,
                        expected_resource=expected_resource,
                    )
                    if not self.allow_auto_pay or signer is None or not payer_address:
                        raise PaymentRequiredError(
                            f"HTTP 402 x402 v{challenge.x402_version} payment required ({req_entry.amount_micros} micros USDC to {req_entry.pay_to})",
                            challenge=challenge,
                        )
                    with self._budget_lock:
                        already_paid = paid_retry_used or stable_idem in self._paid_idem_keys
                        if already_paid:
                            raise PaymentRequiredError(
                                f"Refusing duplicate x402 payment retry for idem_key={stable_idem}",
                                challenge=challenge,
                                code="duplicate_payment_blocked",
                            )
                        # Mark paid atomically before signing
                        self._paid_idem_keys.add(stable_idem)

                    try:
                        pay_hdr_name, pay_hdr_val, auth_obj = build_x402_payment_header(
                            req_entry,
                            x402_version=challenge.x402_version,
                            payer_address=payer_address,
                            max_price_micros=effective_cap,
                            signer=signer,
                            pin_policy=self.pin_policy,
                            now_ts=now_ts,
                            nonce=nonce,
                            verify_signature=True,
                        )
                    except BaseException:
                        with self._budget_lock:
                            self._paid_idem_keys.discard(stable_idem)
                        raise

                    extra_hdrs = {
                        "Idempotency-Key": stable_idem,
                        pay_hdr_name: pay_hdr_val,
                    }
                    paid_retry_used = True
                    signed_x402_amount = req_entry.amount_micros
                    signed_valid_before = auth_obj.valid_before
                    transport_attempts = 0  # Dedicated transport retry budget for the paid request
                    continue

                if status not in (200, 201, 409):
                    err_body = self._try_parse_error_body(raw)
                    err_code = str(err_body.get("code") or "http_error") if isinstance(err_body, dict) else "http_error"
                    err_msg = str(err_body.get("error") or "") if isinstance(err_body, dict) else str(err_body)
                    raise X402HttpError(
                        f"POST {path} failed with HTTP {status}: {err_msg}",
                        status=status,
                        body=err_body,
                        raw_http_sha256=sha,
                        code=err_code,
                    )

                obj = self._parse_json_object(raw, context=f"POST {path}")
                outcome = str(obj.get("outcome") or obj.get("status") or ("ok" if obj.get("ok") else "fail")).lower()
                run_id = str(obj.get("run_id") or "")
                _, charged = _extract_nonneg_micros(obj, ("charged_micros", "paid_micros"), default=0)
                reconciled = False
                reconcile_polls_used = 0
                output = obj.get("output")
                receipt_sig = str(obj.get("receipt_sig") or "")
                pay_resp = parse_payment_response_header(resp_hdrs)

                # CRITICAL RULE: on outcome == "unknown", NEVER re-send POST /use; reconcile via GET /receipt/{run_id}
                if outcome == "unknown" and reconcile_unknown and run_id:
                    rec = self.reconcile_receipt(
                        run_id,
                        idem_key=stable_idem,
                        max_polls=reconcile_polls,
                        base_delay_sec=backoff,
                        sleep_fn=sleep_fn,
                    )
                    reconciled = rec.reconciled
                    reconcile_polls_used = rec.polls
                    outcome = rec.outcome
                    if rec.reconciled:
                        has_rec_charge, rec_charge = _extract_nonneg_micros(
                            rec.receipt, ("charged_micros", "paid_micros"), default=0
                        )
                        if has_rec_charge:
                            charged = rec_charge
                        if "output" in rec.receipt:
                            output = rec.receipt["output"]
                        if rec.receipt.get("receipt_sig"):
                            receipt_sig = str(rec.receipt["receipt_sig"])
                        sha = rec.raw_http_sha256 or sha

                prior_accounted = self._settle_session_budget(
                    idem_key=stable_idem,
                    reserved_amt=reserved_amt,
                    outcome=outcome,
                    charged_micros=charged,
                    signed_x402_amount=signed_x402_amount,
                    effective_cap=effective_cap,
                )
                settled_ledger = True

                allowed_charge = prior_accounted if prior_accounted is not None else effective_cap
                if charged > allowed_charge:
                    raise BudgetCapExceededError(
                        f"Server reported charged_micros ({charged}) exceeding allowed cap ({allowed_charge})",
                        required_micros=charged,
                        max_price_micros=allowed_charge,
                        code="server_overcharge_detected",
                    )

                return InvokeResult(
                    ok=(outcome in ("ok", "recipe")),
                    card_id=str(obj.get("card_id") or cid),
                    idem_key=stable_idem,
                    run_id=run_id,
                    outcome=outcome,
                    charged_micros=charged,
                    idempotent_replay=bool(obj.get("idempotent_replay", False)),
                    reconciled=reconciled,
                    reconcile_polls=reconcile_polls_used,
                    output=output,
                    receipt_sig=receipt_sig,
                    payment_response=pay_resp,
                    raw_http_sha256=sha,
                    raw_response=obj,
                )
        finally:
            if not settled_ledger:
                # If a signed x402 authorization was already transmitted before error, keep its amount locked!
                self._release_reservation(reserved_amt, lock_signed_amt=signed_x402_amount if paid_retry_used else 0)


__all__ = [
    "BASE_MAINNET_CHAIN_ID",
    "BASE_MAINNET_NETWORK",
    "BASE_MAINNET_USDC_CONTRACT",
    "BASE_MAINNET_USDC_DECIMALS",
    "BASE_MAINNET_USDC_DOMAIN_SEPARATOR",
    "BASE_MAINNET_USDC_NAME",
    "BASE_MAINNET_USDC_VERSION",
    "BudgetCapExceededError",
    "DEFAULT_BASE_URL",
    "EIP712TransferAuthorization",
    "EIP712_DOMAIN_TYPEHASH",
    "InvokeResult",
    "MAX_SAFE_MICROS",
    "OfflineTestSecp256k1Signer",
    "PaymentChallenge",
    "PaymentRequiredError",
    "PaymentSigner",
    "ReconcileResult",
    "SDK_VERSION",
    "TRANSFER_WITH_AUTHORIZATION_TYPEHASH",
    "X402BazaarClient",
    "X402BuyerError",
    "X402Descriptor",
    "X402HttpError",
    "X402PaymentRequirement",
    "X402PinPolicy",
    "X402SecurityError",
    "X402ValidationError",
    "build_usdc_transfer_authorization",
    "build_x402_payment_header",
    "canonicalize_network",
    "compute_eip712_domain_separator",
    "ecrecover_address",
    "keccak256",
    "keccak256_hex",
    "normalize_evm_address",
    "parse_http_402_challenge",
    "parse_payment_response_header",
    "redact_secrets",
    "select_verified_requirement",
    "to_checksum_address",
    "validate_base_url",
    "validate_budget_micros",
    "validate_card_id",
    "validate_idem_key",
    "validate_run_id",
]
