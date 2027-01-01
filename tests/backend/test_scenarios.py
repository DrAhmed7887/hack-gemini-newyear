"""Tests for backend/demo_scenarios.py (5 real recorded CREMA-D + GRID Click-1 scenarios)."""

from __future__ import annotations

import base64
import io
import wave

import numpy as np

from backend.demo_scenarios import SAMPLE_RATE_HZ, get_starter_scenarios


def test_five_real_starter_scenarios_present_with_one_honesty_limit_case() -> None:
    scenarios = get_starter_scenarios()
    assert len(scenarios) == 5

    ids = [s.id for s in scenarios]
    assert ids == [
        "dont_forget_jacket_negation",
        "we_ll_stop_couple_minutes",
        "grid_bin_vs_set_rescue",
        "grid_labiodental_f_rescue",
        "grid_bilabial_pbm_limit",
    ]

    honesty_cases = [s for s in scenarios if s.is_honesty_limit_case]
    assert len(honesty_cases) == 1
    assert honesty_cases[0].id == "grid_bilabial_pbm_limit"
    assert honesty_cases[0].precomputed_analysis.candidates[0].text != honesty_cases[0].intended_meaning
    assert any(
        c.text == honesty_cases[0].intended_meaning
        for c in honesty_cases[0].precomputed_analysis.candidates
    )


def test_all_five_scenarios_have_real_16khz_wav_and_valid_mouth_strip_jpeg() -> None:
    scenarios = get_starter_scenarios()
    for sc in scenarios:
        raw_wav = base64.b64decode(sc.sample_audio_wav_b64)
        assert raw_wav[:4] == b"RIFF", f"{sc.id} missing RIFF header"
        assert raw_wav[8:12] == b"WAVE", f"{sc.id} missing WAVE header"
        with wave.open(io.BytesIO(raw_wav), "rb") as wf:
            assert wf.getnchannels() == 1
            assert wf.getsampwidth() == 2
            assert wf.getframerate() == SAMPLE_RATE_HZ
            assert wf.getnframes() >= SAMPLE_RATE_HZ  # >= 1.0s real recording
            pcm = np.frombuffer(wf.readframes(wf.getnframes()), dtype="<i2").astype(np.float64) / 32768.0
            assert float(np.std(pcm)) > 0.01, f"{sc.id} WAV lacks real speech energy"

        assert sc.mouth_strip_jpeg_b64, f"{sc.id} missing mouth_strip_jpeg_b64"
        raw_jpg = base64.b64decode(sc.mouth_strip_jpeg_b64)
        assert raw_jpg[:3] == b"\xff\xd8\xff", f"{sc.id} missing JPEG SOI header"
        assert len(raw_jpg) > 8_000, f"{sc.id} mouth-ROI JPEG unexpectedly tiny"
        assert any(lic in sc.media_attribution for lic in ("ODbL v1.0", "CC BY 4.0"))


def test_all_scenarios_enforce_recorded_provenance_no_em_dash_and_auto_voice_false() -> None:
    for sc in get_starter_scenarios():
        analysis = sc.precomputed_analysis
        assert analysis.source == "recorded_real_capture"
        assert analysis.model_used in {"gemini-helium", "gemini-3.5-flash-lite", "gemini-4-hydrogen"}
        assert analysis.decision_model_used == "gemini-decision-2"
        assert analysis.decision_gate.auto_voice_allowed is False
        assert analysis.decision_gate.routing_action.probabilities == {}
        assert analysis.viseme_rationale.startswith("[Editorial note]")
        assert 0.0 <= analysis.decision_gate.lip_audio_conflict.noul <= 1.0
        assert 0.0 <= analysis.decision_gate.negation_flip_risk.noul <= 1.0
        assert len(sc.kinematics.frames) == sc.kinematics.frame_count
        assert sc.kinematics.frame_count >= 50

        joined = " ".join(
            [
                sc.title,
                sc.context_note,
                sc.media_attribution,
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
