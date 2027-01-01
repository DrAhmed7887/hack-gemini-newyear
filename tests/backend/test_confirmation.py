"""Tests for backend/confirmation.py (candidate-set tokens, single-use JTI, HMAC invariants)."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import pytest

from backend.confirmation import (
    UsedTokenStore,
    mint_candidate_set_token,
    mint_confirmation_token,
    verify_candidate_set_token,
    verify_confirmation_token,
)


SECRET = "unit-test-confirmation-hmac-secret"


def test_mint_and_verify_happy_path_and_single_use_replay() -> None:
    store = UsedTokenStore()
    token, issued_at = mint_confirmation_token(
        secret=SECRET,
        session_nonce="sess_abc",
        candidate_id="cand_1",
        confirmed_text="Don't move my chair, my heel hurts.",
        confirmation_method="tap",
        ttl_seconds=300,
        now_ts=1_798_765_000,
    )
    assert "." in token
    assert issued_at == 1_798_765_000

    # First consumption succeeds
    ok, reason = verify_confirmation_token(
        secret=SECRET,
        token=token,
        expected_session_nonce="sess_abc",
        expected_confirmed_text="Don't move my chair, my heel hurts.",
        now_ts=1_798_765_120,
        used_token_store=store,
    )
    assert ok is True
    assert reason == "ok"
    assert store.size() == 1

    # Immediate replay is rejected
    ok2, reason2 = verify_confirmation_token(
        secret=SECRET,
        token=token,
        expected_session_nonce="sess_abc",
        expected_confirmed_text="Don't move my chair, my heel hurts.",
        now_ts=1_798_765_125,
        used_token_store=store,
    )
    assert ok2 is False
    assert "replay" in reason2.lower()

    # Expired JTIs are pruned when another token is consumed later
    assert store.consume("fresh-jti", 1_798_766_000, now_ts=1_798_765_500) is True
    assert store.size() == 1


def test_candidate_set_token_mint_verify_and_rejection() -> None:
    token, _ = mint_candidate_set_token(
        secret=SECRET,
        session_nonce="sess_cand_1",
        candidates=[
            {"id": "cand_1", "text": "Water, not coffee."},
            {"id": "cand_2", "text": "Warm water, please."},
        ],
        binary_repair_question="Do you want water instead of coffee?",
        ttl_seconds=300,
        now_ts=1_798_765_000,
    )
    ok, reason, payload = verify_candidate_set_token(
        secret=SECRET,
        token=token,
        expected_session_nonce="sess_cand_1",
        now_ts=1_798_765_010,
    )
    assert ok is True
    assert reason == "ok"
    assert payload is not None
    assert payload["binary_repair_question"] == "Do you want water instead of coffee?"
    assert len(payload["candidates"]) == 2

    # Wrong session fails
    ok_s, _, _ = verify_candidate_set_token(
        secret=SECRET,
        token=token,
        expected_session_nonce="sess_other",
        now_ts=1_798_765_010,
    )
    assert ok_s is False

    # Confirmation token cannot be passed as candidate_set_token (kind mismatch)
    conf_tok, _ = mint_confirmation_token(
        secret=SECRET,
        session_nonce="sess_cand_1",
        candidate_id="cand_1",
        confirmed_text="Water, not coffee.",
        confirmation_method="tap",
        now_ts=1_798_765_000,
    )
    ok_k, reason_k, _ = verify_candidate_set_token(
        secret=SECRET,
        token=conf_tok,
        expected_session_nonce="sess_cand_1",
        now_ts=1_798_765_010,
    )
    assert ok_k is False
    assert "kind" in reason_k.lower()

    with pytest.raises(ValueError):
        mint_candidate_set_token(
            secret="",
            session_nonce="s",
            candidates=[{"id": "c1", "text": "hi"}],
            binary_repair_question="hi?",
        )


def test_rejects_missing_malformed_and_tampered_tokens() -> None:
    token, _ = mint_confirmation_token(
        secret=SECRET,
        session_nonce="sess_abc",
        candidate_id="cand_1",
        confirmed_text="Water, not coffee.",
        confirmation_method="keyboard",
        now_ts=1_798_765_000,
    )
    payload_b64, sig_hex = token.split(".", 1)

    for bad in (
        None,
        "",
        "no-dot-token",
        ".missing-payload",
        f"{payload_b64}.",
        f"{payload_b64}.{'0' * 64}",
        f"{payload_b64[:-2]}AA.{sig_hex}",
    ):
        ok, _ = verify_confirmation_token(
            secret=SECRET,
            token=bad,
            expected_session_nonce="sess_abc",
            expected_confirmed_text="Water, not coffee.",
            now_ts=1_798_765_010,
        )
        assert ok is False

    # Wrong HMAC secret fails
    ok, _ = verify_confirmation_token(
        secret="different-secret",
        token=token,
        expected_session_nonce="sess_abc",
        expected_confirmed_text="Water, not coffee.",
        now_ts=1_798_765_010,
    )
    assert ok is False


def test_rejects_expired_future_and_mismatched_phrase_or_session() -> None:
    token, _ = mint_confirmation_token(
        secret=SECRET,
        session_nonce="sess_1",
        candidate_id="cand_2",
        confirmed_text="No, leave the light off.",
        confirmation_method="head_nod",
        ttl_seconds=300,
        now_ts=1_798_765_000,
    )

    # Expired (> 300s)
    ok, reason = verify_confirmation_token(
        secret=SECRET,
        token=token,
        expected_session_nonce="sess_1",
        expected_confirmed_text="No, leave the light off.",
        now_ts=1_798_765_301,
    )
    assert ok is False
    assert "Expired" in reason

    # Future-dated (> 5s skew)
    ok, reason = verify_confirmation_token(
        secret=SECRET,
        token=token,
        expected_session_nonce="sess_1",
        expected_confirmed_text="No, leave the light off.",
        now_ts=1_798_764_900,
    )
    assert ok is False
    assert "future" in reason.lower()

    # Phrase mismatch (even subtle polarity flip)
    ok, reason = verify_confirmation_token(
        secret=SECRET,
        token=token,
        expected_session_nonce="sess_1",
        expected_confirmed_text="Leave the light on.",
        now_ts=1_798_765_050,
    )
    assert ok is False
    assert "confirmed_text" in reason

    # Session nonce mismatch
    ok, reason = verify_confirmation_token(
        secret=SECRET,
        token=token,
        expected_session_nonce="sess_other",
        expected_confirmed_text="No, leave the light off.",
        now_ts=1_798_765_050,
    )
    assert ok is False
    assert "session_nonce" in reason


def test_mint_rejects_empty_secret_and_verify_handles_bad_payload_shapes() -> None:
    with pytest.raises(ValueError):
        mint_confirmation_token(
            secret="",
            session_nonce="s",
            candidate_id="c",
            confirmed_text="hi",
            confirmation_method="tap",
        )

    incomplete_b64 = (
        base64.urlsafe_b64encode(
            json.dumps({"session_nonce": "s", "issued_at": 1_798_765_000, "expires_at": 1_798_765_300}).encode()
        )
        .rstrip(b"=")
        .decode()
    )
    sig = hmac.new(SECRET.encode(), incomplete_b64.encode(), hashlib.sha256).hexdigest()
    ok, reason = verify_confirmation_token(
        secret=SECRET,
        token=f"{incomplete_b64}.{sig}",
        expected_session_nonce="s",
        expected_confirmed_text="hi",
        now_ts=1_798_765_010,
    )
    assert ok is False
    assert "Incomplete" in reason
