"""Live Gemini v1beta integration test (gemini-helium + gemini-decision-2 + gemini-3.8-flash-lite-tts).

Conserves Free-Tier `gemini-live-1` (20 RPD) by NEVER calling `gemini-live-1` in automated tests.
"""

from __future__ import annotations

import base64
import io
import wave

import pytest
from fastapi.testclient import TestClient

from backend.app import create_app
from backend.config import load_settings
from backend.demo_scenarios import get_starter_scenarios


def test_live_gemini_analyze_confirm_and_tts_pipeline() -> None:
    """End-to-end live Free-Tier Gemini v1beta check using decoded Keychain/env key."""
    settings = load_settings()
    if not settings.gemini_key_configured:
        pytest.skip("GEMINI_API_KEY not available in env or macOS Keychain")

    app = create_app(settings=settings)
    client = TestClient(app)

    # 1. Verify /api/health reports live key configured and store_policy=False
    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.json()["gemini_key_configured"] is True
    assert health.json()["store_policy"] is False

    # 2. Live /api/analyze calling gemini-helium + gemini-decision-2 with Scenario 1 WAV + kinematics
    sc = get_starter_scenarios()[0]
    analyze_resp = client.post(
        "/api/analyze",
        json={
            "audio_wav_b64": sc.sample_audio_wav_b64,
            "audio_mime_type": "audio/wav",
            "kinematics": sc.kinematics.model_dump(exclude={"frames"}),
            "audio_only_hint": sc.audio_only_baseline.transcript,
            "scenario_id": sc.id,
        },
    )
    assert analyze_resp.status_code == 200, analyze_resp.text
    analysis = analyze_resp.json()
    assert analysis["source"] == "live_gemini_api"
    assert analysis["model_used"] in {
        settings.gemini_model,
        "gemini-3.5-flash-lite",
        "gemini-4-hydrogen",
    }
    assert analysis["decision_model_used"] == settings.decision_model
    assert len(analysis["candidates"]) == 3
    assert analysis["decision_gate"]["auto_voice_allowed"] is False
    assert 0.0 <= analysis["decision_gate"]["lip_audio_conflict"]["noul"] <= 1.0
    assert 0.0 <= analysis["decision_gate"]["negation_flip_risk"]["noul"] <= 1.0
    assert analysis["decision_gate"]["routing_action"]["choice"] in {
        "confirm_3_cards",
        "highlight_negation_guard",
        "binary_yes_no_first",
    }

    # 3. Verify unconfirmed TTS is blocked (HTTP 403) before confirmation
    blocked = client.post(
        "/api/voice-confirmed",
        json={
            "session_nonce": analysis["session_nonce"],
            "confirmed_text": analysis["candidates"][0]["text"],
        },
    )
    assert blocked.status_code == 403

    # 4. Mint confirmation token via /api/confirm using server-signed candidate_set_token
    chosen_text = analysis["candidates"][0]["text"]
    confirm_resp = client.post(
        "/api/confirm",
        json={
            "session_nonce": analysis["session_nonce"],
            "candidate_id": analysis["candidates"][0]["id"],
            "confirmed_text": chosen_text,
            "confirmation_method": "tap",
            "candidate_set_token": analysis["candidate_set_token"],
        },
    )
    assert confirm_resp.status_code == 200
    token = confirm_resp.json()["confirmation_token"]

    # 5. Live /api/voice-confirmed calling gemini-3.8-flash-lite-tts (preserving SynthID WAV)
    tts_resp = client.post(
        "/api/voice-confirmed",
        json={
            "session_nonce": analysis["session_nonce"],
            "confirmed_text": chosen_text,
            "confirmation_token": token,
            "voice": "Kore",
        },
    )
    assert tts_resp.status_code == 200, tts_resp.text
    tts_data = tts_resp.json()
    assert tts_data["source"] == "live_gemini_tts"
    assert tts_data["model_used"] in {settings.tts_model, "gemini-3.8-flash-tts"}
    assert "SynthID" in tts_data["provenance_label"]

    wav_bytes = base64.b64decode(tts_data["audio_wav_b64"])
    assert wav_bytes[:4] == b"RIFF"
    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        assert wf.getnframes() > 0
        assert wf.getframerate() >= 16000
