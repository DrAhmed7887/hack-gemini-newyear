"""Tests for backend/demo_scenarios.py (5 deterministic Click-1 scenarios + honest provenance)."""

from __future__ import annotations

import base64
import io
import wave

from backend.demo_scenarios import SAMPLE_RATE_HZ, get_starter_scenarios


def test_five_starter_scenarios_present_with_one_honesty_limit_case() -> None:
    scenarios = get_starter_scenarios()
    assert len(scenarios) == 5

    ids = [s.id for s in scenarios]
    assert ids == [
        "chair_heel_negation",
        "water_not_coffee",
        "light_off_headshake",
        "too_loud_door",
        "bilabial_pill_bill_limit",
    ]

    honesty_cases = [s for s in scenarios if s.is_honesty_limit_case]
    assert len(honesty_cases) == 1
    assert honesty_cases[0].id == "bilabial_pill_bill_limit"
    assert "/p, b, m/" in honesty_cases[0].precomputed_analysis.viseme_rationale
    assert "pat vs bat vs mat" in honesty_cases[0].precomputed_analysis.viseme_rationale

    # Verify Scenario 1 phonetics accuracy: shared /m/ seals + head-shake + nasal negation
    s1_rationale = scenarios[0].precomputed_analysis.viseme_rationale.lower()
    assert "share" in s1_rationale
    assert "head-shake" in s1_rationale
    assert "headyaw" in s1_rationale
    assert "nasal negation" in s1_rationale


def test_all_five_scenarios_have_valid_16khz_mono_pcm_wav_headers() -> None:
    scenarios = get_starter_scenarios()
    for sc in scenarios:
        raw = base64.b64decode(sc.sample_audio_wav_b64)
        assert raw[:4] == b"RIFF", f"{sc.id} missing RIFF header"
        assert raw[8:12] == b"WAVE", f"{sc.id} missing WAVE header"
        with wave.open(io.BytesIO(raw), "rb") as wf:
            assert wf.getnchannels() == 1
            assert wf.getsampwidth() == 2
            assert wf.getframerate() == SAMPLE_RATE_HZ
            expected_frames = int(SAMPLE_RATE_HZ * (sc.duration_ms / 1000.0))
            assert wf.getnframes() == expected_frames


def test_all_scenarios_enforce_honest_fixture_provenance_no_em_dash_and_auto_voice_false() -> None:
    for sc in get_starter_scenarios():
        analysis = sc.precomputed_analysis
        assert analysis.source == "scripted_illustrative_trace"
        assert analysis.model_used == "scripted-fixture"
        assert analysis.decision_model_used == "scripted-fixture"
        assert analysis.decision_gate.auto_voice_allowed is False
        assert [c.rank for c in analysis.candidates] == [1, 2, 3]
        assert 0.0 <= analysis.decision_gate.lip_audio_conflict.noul <= 1.0
        assert 0.0 <= analysis.decision_gate.negation_flip_risk.noul <= 1.0
        assert len(sc.kinematics.frames) == sc.kinematics.frame_count
        assert sc.kinematics.frame_count >= 50

        # Non-clinical framing and zero em-dash check across all UI text fields
        joined = " ".join(
            [
                sc.title,
                sc.context_note,
                sc.intended_meaning,
                sc.audio_only_baseline.transcript,
                sc.audio_only_baseline.failure_mode,
                analysis.viseme_rationale,
                analysis.binary_repair_question,
                *(c.text for c in analysis.candidates),
                *(c.viseme_match_note for c in analysis.candidates),
            ]
        )
        assert "\u2014" not in joined, f"Em-dash found in scenario {sc.id}"
        for banned in ("diagnose", "prescription", "medication dosage", "clinical diagnosis"):
            assert banned not in joined.lower()
