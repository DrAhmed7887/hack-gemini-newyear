"""Cryptographic HMAC-SHA256 speaker-confirmation token minting and verification.

Architectural invariant: `/api/voice-confirmed` MUST fail closed (HTTP 403) unless a valid,
unexpired token matching `(session_nonce, confirmed_text)` is presented.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import time
from typing import Any

DEFAULT_CONFIRMATION_TTL_SECONDS = 300
MAX_CLOCK_SKEW_SECONDS = 5


def _b64url_encode(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def _b64url_decode(encoded: str) -> bytes:
    padding = "=" * ((4 - len(encoded) % 4) % 4)
    return base64.urlsafe_b64decode((encoded + padding).encode("ascii"))


def _compute_signature(secret: str, payload_b64url: str) -> str:
    return hmac.new(
        secret.encode("utf-8"),
        payload_b64url.encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()


def mint_confirmation_token(
    *,
    secret: str,
    session_nonce: str,
    candidate_id: str,
    confirmed_text: str,
    confirmation_method: str,
    ttl_seconds: int = DEFAULT_CONFIRMATION_TTL_SECONDS,
    now_ts: int | None = None,
) -> tuple[str, int]:
    """Mint `<payload_b64url>.<hmac_sha256_hex>` bound to the exact confirmed phrase."""
    if not secret:
        raise ValueError("HMAC secret must not be empty.")
    issued_at = int(time.time()) if now_ts is None else int(now_ts)
    payload: dict[str, Any] = {
        "session_nonce": session_nonce,
        "candidate_id": candidate_id,
        "confirmed_text": confirmed_text,
        "confirmation_method": confirmation_method,
        "issued_at": issued_at,
        "expires_at": issued_at + int(ttl_seconds),
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    payload_b64url = _b64url_encode(canonical)
    sig_hex = _compute_signature(secret, payload_b64url)
    return f"{payload_b64url}.{sig_hex}", issued_at


def verify_confirmation_token(
    *,
    secret: str,
    token: str | None,
    expected_session_nonce: str,
    expected_confirmed_text: str,
    now_ts: int | None = None,
) -> tuple[bool, str]:
    """Verify HMAC-SHA256 signature, TTL expiry, and exact session/phrase binding."""
    if not token or not isinstance(token, str):
        return False, "Missing confirmation_token: explicit speaker confirmation is required."

    parts = token.strip().split(".")
    if len(parts) != 2 or not parts[0] or not parts[1]:
        return False, "Malformed confirmation_token format."

    payload_b64url, provided_sig = parts
    expected_sig = _compute_signature(secret, payload_b64url)
    if not hmac.compare_digest(provided_sig, expected_sig):
        return False, "Invalid confirmation_token signature."

    try:
        payload = json.loads(_b64url_decode(payload_b64url).decode("utf-8"))
    except Exception:
        return False, "Corrupted confirmation_token payload."

    if not isinstance(payload, dict):
        return False, "Invalid confirmation_token payload structure."

    required_keys = {
        "session_nonce",
        "candidate_id",
        "confirmed_text",
        "confirmation_method",
        "issued_at",
        "expires_at",
    }
    if not required_keys.issubset(payload.keys()):
        return False, "Incomplete confirmation_token payload."

    try:
        issued_at = int(payload["issued_at"])
        expires_at = int(payload["expires_at"])
    except (TypeError, ValueError):
        return False, "Invalid confirmation_token timestamps."

    current = int(time.time()) if now_ts is None else int(now_ts)
    if current > expires_at:
        return False, "Expired confirmation_token: speaker must confirm again."
    if issued_at > current + MAX_CLOCK_SKEW_SECONDS:
        return False, "Invalid future-dated confirmation_token."

    if payload["session_nonce"] != expected_session_nonce:
        return False, "confirmation_token session_nonce mismatch."
    if payload["confirmed_text"] != expected_confirmed_text:
        return False, "confirmation_token confirmed_text mismatch."

    return True, "ok"
