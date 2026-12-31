"""Unit tests for backend/gemini_service.py (429/503 backoff, quota guard, extraction helpers)."""

from __future__ import annotations

import base64
from types import SimpleNamespace

import pytest

from backend.gemini_service import (
    LiveSessionQuotaGuard,
    _extract_interaction_audio,
    _extract_interaction_text,
    _normalize_three_candidates,
    _parse_json_payload,
    call_with_backoff,
)


class FakeTransientAPIError(Exception):
    def __init__(self, code: int, message: str = "rate limited") -> None:
        super().__init__(message)
        self.code = code


def test_call_with_backoff_retries_429_and_503_with_exponential_delays() -> None:
    attempts = 0
    sleeps: list[float] = []

    def flaky() -> str:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise FakeTransientAPIError(429, "RESOURCE_EXHAUSTED")
        if attempts == 2:
            raise FakeTransientAPIError(503, "UNAVAILABLE")
        return "recovered"

    result = call_with_backoff(
        flaky,
        max_retries=3,
        base_delay_s=0.1,
        max_jitter_s=0.02,
        sleep_fn=sleeps.append,
    )
    assert result == "recovered"
    assert attempts == 3
    assert len(sleeps) == 2
    assert 0.1 <= sleeps[0] <= 0.12
    assert 0.2 <= sleeps[1] <= 0.22


def test_call_with_backoff_does_not_retry_non_transient_errors() -> None:
    sleeps: list[float] = []

    def bad_request() -> str:
        raise FakeTransientAPIError(400, "INVALID_ARGUMENT")

    with pytest.raises(FakeTransientAPIError):
        call_with_backoff(bad_request, max_retries=3, sleep_fn=sleeps.append)
    assert sleeps == []


def test_call_with_backoff_raises_after_max_retries() -> None:
    sleeps: list[float] = []

    def always_429() -> str:
        raise FakeTransientAPIError(429, "Too many requests")

    with pytest.raises(FakeTransientAPIError):
        call_with_backoff(always_429, max_retries=2, base_delay_s=0.01, max_jitter_s=0.0, sleep_fn=sleeps.append)
    assert len(sleeps) == 2


def test_live_session_quota_guard_enforces_rpm_and_rpd_sliding_windows() -> None:
    now = [10_000.0]
    guard = LiveSessionQuotaGuard(max_rpd=6, max_rpm=5, clock=lambda: now[0])
    assert guard.remaining_today() == 6

    # 5 calls succeed within 1 minute
    for expected_rem in (5, 4, 3, 2, 1):
        ok, reason, rem = guard.try_acquire()
        assert ok is True
        assert reason is None
        assert rem == expected_rem

    # 6th call within same minute is blocked by 5 RPM guard
    ok, reason, rem = guard.try_acquire()
    assert ok is False
    assert reason and "5 RPM" in reason
    assert rem == 1

    # Advance 61 seconds -> minute window clears, 6th RPD call succeeds
    now[0] += 61.0
    ok, reason, rem = guard.try_acquire()
    assert ok is True
    assert rem == 0

    # 7th call within 24 hours blocked by RPD cap
    now[0] += 61.0
    ok, reason, rem = guard.try_acquire()
    assert ok is False
    assert reason and "budget conserved" in reason
    assert rem == 0

    # Advance 24 hours -> daily window clears
    now[0] += 86401.0
    assert guard.remaining_today() == 6


def test_extraction_and_normalization_helpers() -> None:
    # Fenced JSON extraction
    parsed = _parse_json_payload('```json\n{"a": 1}\n```')
    assert parsed == {"a": 1}

    # Steps fallback for interaction text
    step_obj = SimpleNamespace(output_text=None, steps=[SimpleNamespace(content=[{"text": '{"ok": true}'}])])
    assert _extract_interaction_text(step_obj) == '{"ok": true}'

    # Audio bytes conversion preserving exact bytes
    raw_bytes = b"RIFF1234WAVE"
    ix_bytes = SimpleNamespace(output_audio=SimpleNamespace(data=raw_bytes, mime_type="audio/wav"))
    b64_out, mime = _extract_interaction_audio(ix_bytes)
    assert base64.b64decode(b64_out) == raw_bytes
    assert mime == "audio/wav"

    # Steps fallback for audio
    ix_step_audio = SimpleNamespace(
        output_audio=None,
        steps=[SimpleNamespace(content=[{"type": "audio", "data": b64_out, "mime_type": "audio/wav"}])],
    )
    b64_step, mime_step = _extract_interaction_audio(ix_step_audio)
    assert b64_step == b64_out
    assert mime_step == "audio/wav"

    # Empty audio raises
    with pytest.raises(RuntimeError):
        _extract_interaction_audio(SimpleNamespace(output_audio=None, steps=[]))

    # Candidate normalization pads to exactly 3 ranked items
    normalized = _normalize_three_candidates(
        [{"id": "c1", "rank": 1, "text": "Only one", "viseme_match_note": "Note"}],
        prefix="cand",
        fallback_texts=["Second option", "Third option"],
    )
    assert len(normalized) == 3
    assert [c.rank for c in normalized] == [1, 2, 3]
    assert normalized[0].text == "Only one"
