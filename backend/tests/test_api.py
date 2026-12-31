"""FastAPI endpoint tests for Say It My Way (mock mode + confirmation invariants)."""

from __future__ import annotations

import os
from fastapi.testclient import TestClient

os.environ["SAYITMYWAY_MOCK"] = "1"
os.environ["DISABLE_KEYCHAIN_GEMINI"] = "1"

from backend.main import app, get_cached_settings

get_cached_settings.cache_clear()
client = TestClient(app)


def test_health_endpoint() -> None:
    resp = client.get("/api/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert data["api_version"] == "v1beta"
    assert data["models"]["fusion"] == "models/gemini-helium"
    assert data["models"]["decision"] == "models/gemini-decision-2"
    assert data["models"]["live"] == "models/gemini-live-1"
    assert data["models"]["tts"] == "models/gemini-3.8-flash-lite-tts"


def test_demos_and_confirmed_voice_flow() -> None:
    demos_resp = client.get("/api/demos")
    assert demos_resp.status_code == 200
    demos = demos_resp.json()["demos"]
    assert len(demos) == 3

    first = demos[0]
    cand = first["candidates"][0]

    # Forged token must be rejected with 403
    bad_resp = client.post(
        "/api/voice-confirmed",
        json={
            "session_id": first["session_id"],
            "candidate_id": cand["id"],
            "text": cand["text"],
            "confirmation_token": "0000.forgedsignature0000",
        },
    )
    assert bad_resp.status_code == 403

    # Valid server-signed token succeeds and returns WAV + SynthID label
    ok_resp = client.post(
        "/api/voice-confirmed",
        json={
            "session_id": first["session_id"],
            "candidate_id": cand["id"],
            "text": cand["text"],
            "confirmation_token": cand["confirmation_token"],
        },
    )
    assert ok_resp.status_code == 200
    voice_data = ok_resp.json()
    assert voice_data["confirmed_text"] == cand["text"]
    assert voice_data["mime_type"] == "audio/wav"
    assert voice_data["synthid_preserved"] is True
    assert "AI-voiced via Gemini" in voice_data["ai_voiced_label"]
    assert len(voice_data["audio_b64"]) > 100


def test_analyze_and_live_session() -> None:
    resp = client.post(
        "/api/analyze",
        json={
            "session_id": "test-sess-42",
            "rough_transcript": "Move me",
            "context_hint": "home chair",
            "lip_summary": {
                "fps": 30.0,
                "bilabial_seal_events": 2,
                "bilabial_seal_duration_ms": 140,
                "lip_rounding_peak": 0.4,
                "head_shake_detected": True,
                "head_nod_detected": False,
                "frames": [],
            },
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["decision_gates"]["overwrite_blocked"] is True
    assert len(data["candidates"]) == 3
    assert "Don't move my chair" in data["candidates"][0]["text"]

    live_resp = client.post(
        "/api/live-session",
        json={
            "session_id": "test-sess-42",
            "yes_no_question": data["yes_no_question"],
            "candidates": [c["text"] for c in data["candidates"]],
        },
    )
    assert live_resp.status_code == 200
    live_data = live_resp.json()
    assert live_data["model"] == "models/gemini-live-1"
    assert live_data["auth_token"]
