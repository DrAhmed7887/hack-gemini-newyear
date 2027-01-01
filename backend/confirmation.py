"""Cryptographic HMAC-SHA256 candidate-set binding and single-use speaker-confirmation tokens.

Architectural invariants:
1. `/api/confirm` MUST fail closed (HTTP 403) unless `(candidate_id, confirmed_text)` matches
   a valid, unexpired server-signed `candidate_set_token` for `session_nonce`.
2. `/api/voice-confirmed` MUST fail closed (HTTP 403) unless a valid, unexpired, unused (`jti`)
   `confirmation_token` matching `(session_nonce, confirmed_text)` is presented.
3. `/api/live-session` MUST fail closed (HTTP 403) unless a valid `candidate_set_token` is
   presented, building `gemini-live-1` instructions strictly from the signed server payload.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import secrets
import threading
import time
from typing import Any, Sequence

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


def _sign_payload(secret: str, payload: dict[str, Any]) -> str:
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    payload_b64url = _b64url_encode(canonical)
    sig_hex = _compute_signature(secret, payload_b64url)
    return f"{payload_b64url}.{sig_hex}"


def _verify_signed_payload(
    *,
    secret: str,
    token: str | None,
    token_label: str,
    now_ts: int | None = None,
) -> tuple[bool, str, dict[str, Any] | None]:
    if not token or not isinstance(token, str):
        return False, f"Missing {token_label}.", None

    parts = token.strip().split(".")
    if len(parts) != 2 or not parts[0] or not parts[1]:
        return False, f"Malformed {token_label} format.", None

    payload_b64url, provided_sig = parts
    expected_sig = _compute_signature(secret, payload_b64url)
    if not hmac.compare_digest(provided_sig, expected_sig):
        return False, f"Invalid {token_label} signature.", None

    try:
        payload = json.loads(_b64url_decode(payload_b64url).decode("utf-8"))
    except Exception:
        return False, f"Corrupted {token_label} payload.", None

    if not isinstance(payload, dict):
        return False, f"Invalid {token_label} payload structure.", None

    try:
        issued_at = int(payload["issued_at"])
        expires_at = int(payload["expires_at"])
    except (KeyError, TypeError, ValueError):
        return False, f"Invalid {token_label} timestamps.", None

    current = int(time.time()) if now_ts is None else int(now_ts)
    if current > expires_at:
        return False, f"Expired {token_label}: speaker must confirm again.", None
    if issued_at > current + MAX_CLOCK_SKEW_SECONDS:
        return False, f"Invalid future-dated {token_label}.", None

    return True, "ok", payload


class UsedTokenStore:
    """Thread-safe in-memory JTI store enforcing single-use confirmation tokens with TTL pruning."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._used: dict[str, int] = {}

    def consume(self, jti: str, expires_at: int, now_ts: int | None = None) -> bool:
        """Atomically record `jti`; returns False if already consumed (replay)."""
        current = int(time.time()) if now_ts is None else int(now_ts)
        with self._lock:
            expired_keys = [k for k, exp in self._used.items() if exp < current]
            for key in expired_keys:
                del self._used[key]
            if jti in self._used:
                return False
            self._used[jti] = int(expires_at)
            return True

    def size(self) -> int:
        with self._lock:
            return len(self._used)


def mint_candidate_set_token(
    *,
    secret: str,
    session_nonce: str,
    candidates: Sequence[Any],
    binary_repair_question: str,
    ttl_seconds: int = DEFAULT_CONFIRMATION_TTL_SECONDS,
    now_ts: int | None = None,
) -> tuple[str, int]:
    """Mint an HMAC-SHA256 token binding server-issued candidates and repair question to a session."""
    if not secret:
        raise ValueError("HMAC secret must not be empty.")
    issued_at = int(time.time()) if now_ts is None else int(now_ts)
    normalized_candidates: list[dict[str, str]] = []
    for item in candidates:
        if isinstance(item, dict):
            cid = str(item.get("id", "")).strip()
            text = str(item.get("text", "")).strip()
        else:
            cid = str(getattr(item, "id", "")).strip()
            text = str(getattr(item, "text", "")).strip()
        if cid and text:
            normalized_candidates.append({"id": cid, "text": text})

    payload: dict[str, Any] = {
        "kind": "candidate_set",
        "session_nonce": session_nonce,
        "candidates": normalized_candidates,
        "binary_repair_question": str(binary_repair_question).strip(),
        "issued_at": issued_at,
        "expires_at": issued_at + int(ttl_seconds),
    }
    return _sign_payload(secret, payload), issued_at


def verify_candidate_set_token(
    *,
    secret: str,
    token: str | None,
    expected_session_nonce: str,
    now_ts: int | None = None,
) -> tuple[bool, str, dict[str, Any] | None]:
    """Verify a server-signed candidate-set token and return its trusted payload."""
    ok, reason, payload = _verify_signed_payload(
        secret=secret,
        token=token,
        token_label="candidate_set_token",
        now_ts=now_ts,
    )
    if not ok or payload is None:
        return False, reason, None

    if payload.get("kind") != "candidate_set":
        return False, "Invalid candidate_set_token kind.", None
    if payload.get("session_nonce") != expected_session_nonce:
        return False, "candidate_set_token session_nonce mismatch.", None

    candidates = payload.get("candidates")
    question = payload.get("binary_repair_question")
    if not isinstance(candidates, list) or not candidates or not isinstance(question, str):
        return False, "Incomplete candidate_set_token payload.", None

    for cand in candidates:
        if not isinstance(cand, dict) or not cand.get("id") or not cand.get("text"):
            return False, "Malformed candidate entry in candidate_set_token.", None

    return True, "ok", payload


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
    """Mint single-use `<payload_b64url>.<hmac_sha256_hex>` with JTI bound to the confirmed phrase."""
    if not secret:
        raise ValueError("HMAC secret must not be empty.")
    issued_at = int(time.time()) if now_ts is None else int(now_ts)
    payload: dict[str, Any] = {
        "kind": "confirmation",
        "jti": secrets.token_hex(16),
        "session_nonce": session_nonce,
        "candidate_id": candidate_id,
        "confirmed_text": confirmed_text,
        "confirmation_method": confirmation_method,
        "issued_at": issued_at,
        "expires_at": issued_at + int(ttl_seconds),
    }
    return _sign_payload(secret, payload), issued_at


def verify_confirmation_token(
    *,
    secret: str,
    token: str | None,
    expected_session_nonce: str,
    expected_confirmed_text: str,
    now_ts: int | None = None,
    used_token_store: UsedTokenStore | None = None,
) -> tuple[bool, str]:
    """Verify HMAC-SHA256 signature, TTL expiry, exact session/phrase binding, and single-use JTI."""
    ok, reason, payload = _verify_signed_payload(
        secret=secret,
        token=token,
        token_label="confirmation_token",
        now_ts=now_ts,
    )
    if not ok or payload is None:
        return False, reason

    required_keys = {
        "kind",
        "jti",
        "session_nonce",
        "candidate_id",
        "confirmed_text",
        "confirmation_method",
        "issued_at",
        "expires_at",
    }
    if not required_keys.issubset(payload.keys()):
        return False, "Incomplete confirmation_token payload."
    if payload.get("kind") != "confirmation":
        return False, "Invalid confirmation_token kind."
    if not isinstance(payload.get("jti"), str) or not payload["jti"]:
        return False, "Invalid confirmation_token jti."

    if payload["session_nonce"] != expected_session_nonce:
        return False, "confirmation_token session_nonce mismatch."
    if payload["confirmed_text"] != expected_confirmed_text:
        return False, "confirmation_token confirmed_text mismatch."

    if used_token_store is not None:
        consumed = used_token_store.consume(
            payload["jti"],
            int(payload["expires_at"]),
            now_ts=now_ts,
        )
        if not consumed:
            return False, "confirmation_token has already been used (replay rejected)."

    return True, "ok"
