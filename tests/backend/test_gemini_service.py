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


def test_webrtc_session_quota_guard_enforces_rpm_and_rpd_sliding_windows() -> None:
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


def test_free_tier_fallback_cascades_on_429_quota_exhaustion() -> None:
    from backend.config import Settings
    from backend.gemini_service import GeminiService
    from backend.schemas import AnalyzeRequest, KinematicsPayload

    called_models: list[str] = []

    class FakeInteractions:
        def create(self, *, model: str, **kwargs: object) -> object:
            called_models.append(model)
            if model == "gemini-helium":
                raise FakeTransientAPIError(429, "RESOURCE_EXHAUSTED: 20 RPD quota reached")
            return SimpleNamespace(
                output_text=(
                    '{"candidates": ['
                    '{"id": "cand_1", "rank": 1, "text": "Water, not coffee.", "viseme_match_note": "Rounded /w/."},'
                    '{"id": "cand_2", "rank": 2, "text": "Water please.", "viseme_match_note": "Rounded /w/."},'
                    '{"id": "cand_3", "rank": 3, "text": "Hot coffee.", "viseme_match_note": "Acoustic baseline."}'
                    '], "viseme_rationale": "Fallback succeeded.", "binary_repair_question": "Did you ask for water?"}'
                )
            )

    class FakeDecisions:
        def create(self, **kwargs: object) -> object:
            return SimpleNamespace(
                answers={
                    "lip_audio_conflict": SimpleNamespace(noul=0.84, confidence=0.84),
                    "negation_flip_risk": SimpleNamespace(noul=0.79, confidence=0.79),
                    "routing_action": SimpleNamespace(
                        choice="highlight_negation_guard",
                        confidence=0.82,
                        probabilities={
                            "confirm_3_cards": 0.14,
                            "highlight_negation_guard": 0.82,
                            "binary_yes_no_first": 0.04,
                        },
                    ),
                }
            )

    fake_client = SimpleNamespace(interactions=FakeInteractions(), decisions=FakeDecisions())
    settings = Settings(gemini_api_key="test-key", gemini_model="gemini-helium")
    svc = GeminiService(
        settings,
        client=fake_client,
        retry_base_delay_s=0.0,
        retry_max_jitter_s=0.0,
        sleep_fn=lambda _: None,
    )
    res = svc.analyze(
        AnalyzeRequest(
            kinematics=KinematicsPayload(
                fps=30,
                frame_count=60,
                bilabial_closure_count=2,
                longest_bilabial_seal_ms=130,
                mouth_close_peak=0.75,
                mouth_pucker_peak=0.45,
                jaw_open_peak=0.40,
                head_shake_detected=True,
                head_nod_detected=False,
            )
        )
    )
    assert res.model_used == "gemini-3.5-flash-lite"
    assert res.decision_gate.auto_voice_allowed is False
    # Daily RPD quota exhaustion fast-fails in 1 call and skips helium on the next call via circuit breaker
    assert called_models == ["gemini-helium", "gemini-3.5-flash-lite"]

    res2 = svc.analyze(
        AnalyzeRequest(
            kinematics=KinematicsPayload(
                fps=30,
                frame_count=60,
                bilabial_closure_count=1,
                longest_bilabial_seal_ms=110,
                mouth_close_peak=0.70,
                mouth_pucker_peak=0.30,
                jaw_open_peak=0.35,
                head_shake_detected=False,
                head_nod_detected=False,
            )
        )
    )
    assert res2.model_used == "gemini-3.5-flash-lite"
    assert called_models == ["gemini-helium", "gemini-3.5-flash-lite", "gemini-3.5-flash-lite"]


def test_free_tier_fallback_cascades_immediately_on_timeout_with_cooldown() -> None:
    from backend.config import Settings
    from backend.gemini_service import GeminiService
    from backend.schemas import AnalyzeRequest, KinematicsPayload

    called_models: list[str] = []

    class FakeAPITimeoutError(Exception):
        pass

    class FakeInteractions:
        def create(self, *, model: str, **kwargs: object) -> object:
            called_models.append(model)
            if model == "gemini-helium":
                raise FakeAPITimeoutError("Request timed out.")
            return SimpleNamespace(
                output_text=(
                    '{"candidates": ['
                    '{"id": "cand_1", "rank": 1, "text": "Don\'t forget a jacket.", "viseme_match_note": "Labiodental /f/."},'
                    '{"id": "cand_2", "rank": 2, "text": "Don\'t forget a packet.", "viseme_match_note": "Bilabial /p/."},'
                    '{"id": "cand_3", "rank": 3, "text": "Please forget a jacket.", "viseme_match_note": "Affirmative contrast."}'
                    '], "viseme_rationale": "Fast timeout fallback.", "binary_repair_question": "Did you say don\'t?"}'
                )
            )

    class FakeDecisions:
        def create(self, **kwargs: object) -> object:
            return SimpleNamespace(
                answers={
                    "lip_audio_conflict": SimpleNamespace(noul=0.42, confidence=0.58),
                    "negation_flip_risk": SimpleNamespace(noul=0.89, confidence=0.89),
                    "routing_action": SimpleNamespace(
                        choice="confirm_3_cards",
                        confidence=0.77,
                        probabilities={
                            "confirm_3_cards": 0.77,
                            "highlight_negation_guard": 0.12,
                            "binary_yes_no_first": 0.11,
                        },
                    ),
                }
            )

    fake_client = SimpleNamespace(interactions=FakeInteractions(), decisions=FakeDecisions())
    settings = Settings(gemini_api_key="test-key", gemini_model="gemini-helium")
    svc = GeminiService(
        settings,
        client=fake_client,
        retry_base_delay_s=0.0,
        retry_max_jitter_s=0.0,
        sleep_fn=lambda _: None,
    )
    res1 = svc.analyze(AnalyzeRequest(kinematics=KinematicsPayload(fps=30, frame_count=30)))
    assert res1.model_used == "gemini-3.5-flash-lite"
    assert called_models == ["gemini-helium", "gemini-3.5-flash-lite"]

    res2 = svc.analyze(AnalyzeRequest(kinematics=KinematicsPayload(fps=30, frame_count=30)))
    assert res2.model_used == "gemini-3.5-flash-lite"
    assert called_models == ["gemini-helium", "gemini-3.5-flash-lite", "gemini-3.5-flash-lite"]



