"""End-to-end FastAPI endpoint tests covering contracts/api_contract.md and 403 gate invariants."""

from __future__ import annotations

import base64
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from fastapi.testclient import TestClient

from backend.app import create_app
from backend.config import Settings
from backend.confirmation import mint_confirmation_token
from backend.demo_scenarios import get_starter_scenarios, synthesize_speech_like_wav_b64
from backend.gemini_service import GeminiService, LiveSessionQuotaGuard


class FakeGeminiClient:
    """Mock google-genai v1beta client recording all requests without network calls."""

    def __init__(self, *, fail_live_429: bool = False) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.fail_live_429 = fail_live_429
        self.interactions = _FakeInteractions(self)
        self.decisions = _FakeDecisions(self)


class _FakeAuthTokens:
    def __init__(self, parent: FakeGeminiClient) -> None:
        self._parent = parent

    def create(self, interaction_id: str, **kwargs: Any) -> Any:
        self._parent.calls.append(("auth_tokens.create", {"interaction_id": interaction_id, **kwargs}))
        return SimpleNamespace(auth_token=f"auth_tokens/ephemeral_{interaction_id}")


class _FakeInteractions:
    def __init__(self, parent: FakeGeminiClient) -> None:
        self._parent = parent
        self.auth_tokens = _FakeAuthTokens(parent)

    def create(self, **kwargs: Any) -> Any:
        self._parent.calls.append(("interactions.create", kwargs))
        model = kwargs.get("model", "")
        if "live" in model:
            if self._parent.fail_live_429:
                err = RuntimeError("429 RESOURCE_EXHAUSTED")
                err.code = 429  # type: ignore[attr-defined]
                raise err
            return SimpleNamespace(id="interactions/live_mock_001")

        if "tts" in model:
            wav_b64 = synthesize_speech_like_wav_b64(
                seed_key="mock_tts",
                duration_ms=400,
                f0_hz=150.0,
                formants_hz=(500.0, 1500.0, 2500.0),
                bilabial_windows_ms=[],
                noise_level=0.002,
            )
            return SimpleNamespace(
                output_audio=SimpleNamespace(data=wav_b64, mime_type="audio/wav"),
            )

        # Repair turn vs analyze based on schema keys
        schema = (kwargs.get("response_format") or {}).get("schema") or {}
        if "followup_yes_no_question" in (schema.get("properties") or {}):
            payload = {
                "candidates": [
                    {
                        "id": "rep_1",
                        "rank": 1,
                        "text": "Don't move my chair, my heel hurts.",
                        "viseme_match_note": "Confirmed refusal to move chair.",
                    },
                    {
                        "id": "rep_2",
                        "rank": 2,
                        "text": "Don't move my chair right now.",
                        "viseme_match_note": "Direct chair refusal.",
                    },
                    {
                        "id": "rep_3",
                        "rank": 3,
                        "text": "Please stop touching my chair.",
                        "viseme_match_note": "Urgent stop request.",
                    },
                ],
                "followup_yes_no_question": "Does your heel hurt right now?",
            }
            return SimpleNamespace(output_text=json.dumps(payload))

        payload = {
            "candidates": [
                {
                    "id": "cand_1",
                    "rank": 1,
                    "text": "Don't move my chair, my heel hurts.",
                    "viseme_match_note": "Head-shake negation + 140 ms bilabial seal.",
                },
                {
                    "id": "cand_2",
                    "rank": 2,
                    "text": "Don't move me yet, wait a minute.",
                    "viseme_match_note": "Refusal preserved.",
                },
                {
                    "id": "cand_3",
                    "rank": 3,
                    "text": "Move my chair closer, please.",
                    "viseme_match_note": "Acoustic literal match without negation.",
                },
            ],
            "viseme_rationale": "140 ms bilabial seal and head-shake contradict 'Move my chair'.",
            "binary_repair_question": "Are you asking us NOT to move your chair right now?",
        }
        return SimpleNamespace(output_text=json.dumps(payload))


class _FakeDecisions:
    def __init__(self, parent: FakeGeminiClient) -> None:
        self._parent = parent

    def create(self, **kwargs: Any) -> Any:
        self._parent.calls.append(("decisions.create", kwargs))
        return SimpleNamespace(
            answers={
                "lip_audio_conflict": SimpleNamespace(noul=0.93, confidence=0.93),
                "negation_flip_risk": SimpleNamespace(noul=0.96, confidence=0.96),
                "routing_action": SimpleNamespace(
                    choice="highlight_negation_guard",
                    confidence=0.90,
                    probabilities={
                        "confirm_3_cards": 0.07,
                        "highlight_negation_guard": 0.90,
                        "binary_yes_no_first": 0.03,
                    },
                ),
            }
        )


def _build_test_client(
    *,
    fake_gemini: FakeGeminiClient | None = None,
    api_key: str = "test-key",
    live_max_rpd: int = 18,
    static_dist_dir: Path | None = None,
) -> tuple[TestClient, Settings, FakeGeminiClient | None]:
    settings = Settings(
        gemini_api_key=api_key,
        confirmation_hmac_secret="test-hmac-secret-1234567890",
        confirmation_ttl_seconds=300,
        live_max_rpd=live_max_rpd,
        live_max_rpm=5,
    )
    service = GeminiService(
        settings,
        client=fake_gemini,
        quota_guard=LiveSessionQuotaGuard(max_rpd=live_max_rpd, max_rpm=5),
        retry_base_delay_s=0.0,
        retry_max_jitter_s=0.0,
        sleep_fn=lambda _: None,
    )
    app = create_app(settings=settings, service=service, static_dist_dir=static_dist_dir)
    return TestClient(app), settings, fake_gemini


def test_health_endpoint_contract() -> None:
    fake = FakeGeminiClient()
    client, _, _ = _build_test_client(fake_gemini=fake, live_max_rpd=18)
    resp = client.get("/api/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data == {
        "status": "ok",
        "api_version": "v1beta",
        "gemini_key_configured": True,
        "models": {
            "multimodal_candidates": "gemini-helium",
            "decision_gate": "gemini-decision-2",
            "live_repair": "gemini-live-1",
            "confirmed_tts": "gemini-3.8-flash-lite-tts",
        },
        "store_policy": False,
        "live_quota_remaining_today": 18,
    }


def test_scenarios_endpoint_returns_five_scenarios() -> None:
    fake = FakeGeminiClient()
    client, _, _ = _build_test_client(fake_gemini=fake)
    resp = client.get("/api/scenarios")
    assert resp.status_code == 200
    body = resp.json()
    assert len(body["scenarios"]) == 5
    assert body["scenarios"][0]["id"] == "chair_heel_negation"
    assert body["scenarios"][4]["is_honesty_limit_case"] is True


def test_analyze_endpoint_live_mocked_gemini_calls_helium_and_decision2() -> None:
    fake = FakeGeminiClient()
    client, _, _ = _build_test_client(fake_gemini=fake)
    sc = get_starter_scenarios()[0]

    resp = client.post(
        "/api/analyze",
        json={
            "audio_wav_b64": sc.sample_audio_wav_b64,
            "audio_mime_type": "audio/wav",
            "mouth_strip_jpeg_b64": base64.b64encode(b"\xff\xd8\xff\xd9").decode("ascii"),
            "kinematics": sc.kinematics.model_dump(exclude={"frames"}),
            "audio_only_hint": "Move my chair.",
            "scenario_id": sc.id,
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["source"] == "live_gemini_api"
    assert data["model_used"] == "gemini-helium"
    assert data["decision_model_used"] == "gemini-decision-2"
    assert len(data["candidates"]) == 3
    assert data["decision_gate"]["auto_voice_allowed"] is False
    assert data["decision_gate"]["lip_audio_conflict"]["noul"] == 0.93
    assert data["decision_gate"]["negation_flip_risk"]["noul"] == 0.96
    assert data["decision_gate"]["routing_action"]["choice"] == "highlight_negation_guard"
    assert isinstance(data["latency_ms"], int)

    # Verify store=False and exact 3 decision questions
    ix_call = [c for name, c in fake.calls if name == "interactions.create"][0]
    assert ix_call["store"] is False
    assert any(p.get("type") == "image" for p in ix_call["input"])
    dec_call = [c for name, c in fake.calls if name == "decisions.create"][0]
    assert set(dec_call["questions"].keys()) == {
        "lip_audio_conflict",
        "negation_flip_risk",
        "routing_action",
    }


def test_analyze_endpoint_deterministic_fallback_when_no_key() -> None:
    client, _, _ = _build_test_client(fake_gemini=None, api_key="")
    resp = client.post(
        "/api/analyze",
        json={
            "audio_wav_b64": None,
            "audio_mime_type": "audio/wav",
            "kinematics": {
                "fps": 30,
                "frame_count": 60,
                "bilabial_closure_count": 2,
                "longest_bilabial_seal_ms": 130,
                "mouth_close_peak": 0.78,
                "mouth_pucker_peak": 0.22,
                "jaw_open_peak": 0.44,
                "head_shake_detected": True,
                "head_nod_detected": False,
            },
            "audio_only_hint": "Move my chair.",
            "scenario_id": None,
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["source"] == "deterministic_fallback"
    assert data["decision_gate"]["auto_voice_allowed"] is False
    assert data["decision_gate"]["routing_action"]["choice"] == "highlight_negation_guard"


def test_confirm_and_voice_confirmed_cryptographic_403_invariants() -> None:
    fake = FakeGeminiClient()
    client, settings, _ = _build_test_client(fake_gemini=fake)

    # 1. Missing token -> 403
    r_missing = client.post(
        "/api/voice-confirmed",
        json={
            "session_nonce": "sess_gate_1",
            "confirmed_text": "Don't move my chair, my heel hurts.",
        },
    )
    assert r_missing.status_code == 403

    # 2. Empty token -> 403
    r_empty = client.post(
        "/api/voice-confirmed",
        json={
            "session_nonce": "sess_gate_1",
            "confirmed_text": "Don't move my chair, my heel hurts.",
            "confirmation_token": "",
        },
    )
    assert r_empty.status_code == 403

    # 3. Mint real token via /api/confirm
    for method in ("tap", "keyboard", "head_nod", "binary_repair_confirm"):
        r_conf = client.post(
            "/api/confirm",
            json={
                "session_nonce": "sess_gate_1",
                "candidate_id": "cand_1",
                "confirmed_text": "Don't move my chair, my heel hurts.",
                "confirmation_method": method,
            },
        )
        assert r_conf.status_code == 200
        token = r_conf.json()["confirmation_token"]
        assert r_conf.json()["expires_in_seconds"] == 300

    # 4. Tampered token -> 403
    r_tampered = client.post(
        "/api/voice-confirmed",
        json={
            "session_nonce": "sess_gate_1",
            "confirmed_text": "Don't move my chair, my heel hurts.",
            "confirmation_token": token[:-4] + "dead",
        },
    )
    assert r_tampered.status_code == 403

    # 5. Text-mismatched token -> 403
    r_wrong_text = client.post(
        "/api/voice-confirmed",
        json={
            "session_nonce": "sess_gate_1",
            "confirmed_text": "Move my chair.",
            "confirmation_token": token,
        },
    )
    assert r_wrong_text.status_code == 403

    # 6. Session-mismatched token -> 403
    r_wrong_sess = client.post(
        "/api/voice-confirmed",
        json={
            "session_nonce": "sess_other",
            "confirmed_text": "Don't move my chair, my heel hurts.",
            "confirmation_token": token,
        },
    )
    assert r_wrong_sess.status_code == 403

    # 7. Expired token -> 403
    expired_tok, _ = mint_confirmation_token(
        secret=settings.confirmation_hmac_secret,
        session_nonce="sess_gate_1",
        candidate_id="cand_1",
        confirmed_text="Don't move my chair, my heel hurts.",
        confirmation_method="tap",
        ttl_seconds=300,
        now_ts=1_000_000,
    )
    r_expired = client.post(
        "/api/voice-confirmed",
        json={
            "session_nonce": "sess_gate_1",
            "confirmed_text": "Don't move my chair, my heel hurts.",
            "confirmation_token": expired_tok,
        },
    )
    assert r_expired.status_code == 403

    # Verify ZERO TTS calls were ever attempted during any 403 rejection!
    assert fake.calls == []

    # 8. Valid token -> 200 OK with unmodified WAV + SynthID label
    r_ok = client.post(
        "/api/voice-confirmed",
        json={
            "session_nonce": "sess_gate_1",
            "confirmed_text": "Don't move my chair, my heel hurts.",
            "confirmation_token": token,
            "voice": "Kore",
        },
    )
    assert r_ok.status_code == 200
    body = r_ok.json()
    assert body["mime_type"] == "audio/wav"
    assert body["model_used"] == "gemini-3.8-flash-lite-tts"
    assert "SynthID" in body["provenance_label"]
    assert body["confirmed_text"] == "Don't move my chair, my heel hurts."
    wav_raw = base64.b64decode(body["audio_wav_b64"])
    assert wav_raw[:4] == b"RIFF"

    tts_call = fake.calls[0][1]
    assert tts_call["store"] is False
    assert tts_call["generation_config"]["speech_config"] == [{"voice": "Kore"}]


def test_live_session_success_quota_exhaustion_and_429_fallback() -> None:
    fake = FakeGeminiClient()
    client, _, _ = _build_test_client(fake_gemini=fake, live_max_rpd=1)

    req_body = {
        "session_nonce": "sess_live_1",
        "binary_repair_question": "Are you asking us NOT to move your chair right now?",
        "prior_candidates": ["Don't move my chair, my heel hurts.", "Move my chair."],
    }

    # First call succeeds and uses the 1 remaining RPD slot
    r1 = client.post("/api/live-session", json=req_body)
    assert r1.status_code == 200
    d1 = r1.json()
    assert d1["live_available"] is True
    assert d1["model_used"] == "gemini-live-1"
    assert d1["api_version"] == "v1beta"
    assert d1["auth_token"].startswith("auth_tokens/")
    assert d1["live_quota_remaining_today"] == 0
    assert d1["fallback_endpoint"] == "/api/repair-turn"

    # Verify exact gemini-live-1 call parameters
    live_ix = [c for name, c in fake.calls if name == "interactions.create"][0]
    assert live_ix["store"] is False
    assert live_ix["api_version"] == "v1beta"
    assert live_ix["generation_config"]["thinking_level"] == "minimal"
    assert live_ix["generation_config"]["speech_config"] == [{"voice": "Fola", "language": "en-US"}]

    # Second call hits daily cap -> graceful 200 OK fallback (never 500)
    r2 = client.post("/api/live-session", json=req_body)
    assert r2.status_code == 200
    d2 = r2.json()
    assert d2["live_available"] is False
    assert d2["live_quota_remaining_today"] == 0
    assert d2["fallback_endpoint"] == "/api/repair-turn"
    assert "budget conserved" in d2["reason"]

    # Upstream 429 -> graceful 200 OK fallback
    fake_429 = FakeGeminiClient(fail_live_429=True)
    client_429, _, _ = _build_test_client(fake_gemini=fake_429, live_max_rpd=5)
    r3 = client_429.post("/api/live-session", json=req_body)
    assert r3.status_code == 200
    assert r3.json()["live_available"] is False
    assert r3.json()["fallback_endpoint"] == "/api/repair-turn"


def test_repair_turn_live_mocked_and_offline_fallback() -> None:
    fake = FakeGeminiClient()
    client, _, _ = _build_test_client(fake_gemini=fake)

    resp = client.post(
        "/api/repair-turn",
        json={
            "session_nonce": "sess_rep_1",
            "binary_repair_question": "Are you asking us NOT to move your chair right now?",
            "yes_no_answer": "yes",
            "prior_candidates": [
                "Don't move my chair, my heel hurts.",
                "Don't move me yet, wait a minute.",
                "Move my chair closer, please.",
            ],
            "extra_hint": None,
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["session_nonce"] == "sess_rep_1"
    assert data["model_used"] == "gemini-helium"
    assert len(data["candidates"]) == 3
    assert [c["rank"] for c in data["candidates"]] == [1, 2, 3]
    assert data["followup_yes_no_question"]

    # Offline fallback for "no" answer
    offline_client, _, _ = _build_test_client(fake_gemini=None, api_key="")
    r_no = offline_client.post(
        "/api/repair-turn",
        json={
            "session_nonce": "sess_rep_2",
            "binary_repair_question": "Do you want coffee?",
            "yes_no_answer": "no",
            "prior_candidates": ["Coffee, please.", "Water, not coffee.", "Tea, please."],
        },
    )
    assert r_no.status_code == 200
    assert len(r_no.json()["candidates"]) == 3


def test_static_spa_serving_and_api_404_isolation(tmp_path: Path) -> None:
    dist = tmp_path / "dist"
    assets = dist / "assets"
    assets.mkdir(parents=True)
    (dist / "index.html").write_text("<html><body>Say It My Way SPA</body></html>", encoding="utf-8")
    (assets / "app.js").write_text("console.log('ok');", encoding="utf-8")

    client, _, _ = _build_test_client(fake_gemini=None, api_key="", static_dist_dir=dist)

    r_root = client.get("/")
    assert r_root.status_code == 200
    assert "Say It My Way SPA" in r_root.text

    r_asset = client.get("/assets/app.js")
    assert r_asset.status_code == 200
    assert "console.log" in r_asset.text

    r_spa = client.get("/sandbox/chair")
    assert r_spa.status_code == 200
    assert "Say It My Way SPA" in r_spa.text

    r_api_404 = client.get("/api/does-not-exist")
    assert r_api_404.status_code == 404


def test_offline_voice_confirmed_and_main_reexport() -> None:
    import backend.main as main_mod
    from backend.app import app as primary_app

    assert main_mod.app is primary_app

    # Offline client (no API key) still enforces HMAC 403 and synthesizes deterministic WAV when confirmed
    client, _, _ = _build_test_client(fake_gemini=None, api_key="")
    conf = client.post(
        "/api/confirm",
        json={
            "session_nonce": "sess_off_1",
            "candidate_id": "cand_1",
            "confirmed_text": "Water, not coffee.",
            "confirmation_method": "tap",
        },
    ).json()
    tts = client.post(
        "/api/voice-confirmed",
        json={
            "session_nonce": "sess_off_1",
            "confirmed_text": "Water, not coffee.",
            "confirmation_token": conf["confirmation_token"],
        },
    )
    assert tts.status_code == 200
    assert base64.b64decode(tts.json()["audio_wav_b64"])[:4] == b"RIFF"

    # Live session without API key gracefully falls back
    live = client.post(
        "/api/live-session",
        json={
            "session_nonce": "sess_off_1",
            "binary_repair_question": "Water instead of coffee?",
            "prior_candidates": ["Water, not coffee."],
        },
    )
    assert live.status_code == 200
    assert live.json()["live_available"] is False
    assert live.json()["fallback_endpoint"] == "/api/repair-turn"

