"""Unit tests for cryptographic confirmation token gating and lip-audio conflict logic."""

from __future__ import annotations

import time

from backend.gemini_service import sign_confirmation_token, verify_confirmation_token


def test_confirmation_token_valid_and_tamper_proof() -> None:
    secret = "test-secret-key"
    exp = int(time.time()) + 300
    tok = sign_confirmation_token(secret, "sess-1", "cand-1", "Water, not coffee", exp)

    assert verify_confirmation_token(secret, "sess-1", "cand-1", "Water, not coffee", tok)
    # Tampered text must fail
    assert not verify_confirmation_token(secret, "sess-1", "cand-1", "Coffee, please", tok)
    # Tampered session must fail
    assert not verify_confirmation_token(secret, "sess-2", "cand-1", "Water, not coffee", tok)
    # Tampered candidate id must fail
    assert not verify_confirmation_token(secret, "sess-1", "cand-2", "Water, not coffee", tok)
    # Malformed token must fail
    assert not verify_confirmation_token(secret, "sess-1", "cand-1", "Water, not coffee", "bad-token")


def test_confirmation_token_expiration() -> None:
    secret = "test-secret-key"
    past = int(time.time()) - 10
    tok = sign_confirmation_token(secret, "sess-1", "cand-1", "More pillows", past)
    assert not verify_confirmation_token(secret, "sess-1", "cand-1", "More pillows", tok)
