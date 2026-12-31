"""FastAPI entrypoint for Say It My Way."""

from __future__ import annotations

import base64
from functools import lru_cache
from typing import Any

from fastapi import Depends, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from backend.config import Settings, get_settings
from backend.gemini_service import SayItMyWayService, sign_confirmation_token
from backend.schemas import (
    AnalyzeRequest,
    AnalyzeResponse,
    LipSummary,
    LiveSessionRequest,
    LiveSessionResponse,
    VoiceConfirmedRequest,
    VoiceConfirmedResponse,
)

app = FastAPI(
    title="Say It My Way API",
    version="0.1.0",
    description=(
        "Adult (18+) everyday speech-clarity and speaker-controlled communication repair API. "
        "Zero clinical, diagnostic, or medical-advice claims."
    ),
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@lru_cache(maxsize=1)
def get_cached_settings() -> Settings:
    return get_settings()


def get_service(settings: Settings = Depends(get_cached_settings)) -> SayItMyWayService:
    return SayItMyWayService(settings)


@app.get("/api/health")
def health(settings: Settings = Depends(get_cached_settings)) -> dict[str, Any]:
    return {
        "status": "ok",
        "mode": "mock" if settings.use_mock else "live",
        "models": {
            "fusion": settings.fusion_model,
            "decision": settings.decision_model,
            "live": settings.live_model,
            "tts": settings.tts_model,
        },
        "api_version": settings.api_version,
    }


@app.get("/api/demos")
def get_starter_demos(settings: Settings = Depends(get_cached_settings)) -> dict[str, Any]:
    """Return Click-1 starter traces with valid server-signed confirmation tokens."""
    import time

    exp = int(time.time()) + settings.token_ttl_seconds
    secret = settings.token_secret

    def make_cand(session_id: str, cid: str, text: str, conf: float, note: str) -> dict[str, Any]:
        return {
            "id": cid,
            "text": text,
            "confidence": conf,
            "viseme_match_note": note,
            "confirmation_token": sign_confirmation_token(secret, session_id, cid, text, exp),
        }

    demos = [
        {
            "id": "demo-chair-heel",
            "session_id": "click1-chair-heel",
            "title": "Chair / Heel Negation Flip",
            "setting": "Home helper · Quiet speech + background TV",
            "audio_only_guess": "Move me",
            "decision_gates": {
                "lip_audio_conflict": 0.96,
                "negation_flip_risk": 0.92,
                "overwrite_blocked": True,
                "gate_model": settings.decision_model,
            },
            "bilabial_highlight_ms": 140,
            "viseme_event": "0.14s bilabial seal (/m/) + head-shake negation",
            "candidates": [
                make_cand(
                    "click1-chair-heel",
                    "cand-1",
                    "Don't move my chair — my heel hurts",
                    0.94,
                    "0.14s bilabial /m/ seal + head-shake negation caught",
                ),
                make_cand(
                    "click1-chair-heel",
                    "cand-2",
                    "Move me — I'm hot",
                    0.41,
                    "Bilabial /m/ onset without negation cue",
                ),
                make_cand(
                    "click1-chair-heel",
                    "cand-3",
                    "Leave my chair alone",
                    0.29,
                    "Negation-preserving fallback",
                ),
            ],
            "yes_no_question": "Did you say NOT to move your chair?",
        },
        {
            "id": "demo-water-coffee",
            "session_id": "click1-water-coffee",
            "title": "Water, Not Coffee",
            "setting": "Kitchen table · Weak airflow",
            "audio_only_guess": "Coffee",
            "decision_gates": {
                "lip_audio_conflict": 0.93,
                "negation_flip_risk": 0.89,
                "overwrite_blocked": True,
                "gate_model": settings.decision_model,
            },
            "bilabial_highlight_ms": 110,
            "viseme_event": "Lip rounding (/w/) + head-shake on 'coffee'",
            "candidates": [
                make_cand(
                    "click1-water-coffee",
                    "cand-1",
                    "Water, not coffee",
                    0.92,
                    "Lip rounding /w/ + head-shake negation",
                ),
                make_cand(
                    "click1-water-coffee",
                    "cand-2",
                    "Water, please",
                    0.64,
                    "Initial rounded /w/ onset",
                ),
                make_cand(
                    "click1-water-coffee",
                    "cand-3",
                    "Coffee, please",
                    0.22,
                    "Audio-only guess; conflicts with lip rounding",
                ),
            ],
            "yes_no_question": "Did you mean water instead of coffee?",
        },
        {
            "id": "demo-more-pillows",
            "session_id": "click1-more-pillows",
            "title": "More Pillows vs. No",
            "setting": "Evening rest · Quiet speech",
            "audio_only_guess": "No",
            "decision_gates": {
                "lip_audio_conflict": 0.88,
                "negation_flip_risk": 0.54,
                "overwrite_blocked": True,
                "gate_model": settings.decision_model,
            },
            "bilabial_highlight_ms": 135,
            "viseme_event": "Dual bilabial closure (/m/ + /p/)",
            "candidates": [
                make_cand(
                    "click1-more-pillows",
                    "cand-1",
                    "More pillows",
                    0.89,
                    "Dual bilabial closure /m/ + /p/ matches 'More pillows'",
                ),
                make_cand(
                    "click1-more-pillows",
                    "cand-2",
                    "Move pillow",
                    0.51,
                    "Bilabial /m, p/ sequence",
                ),
                make_cand(
                    "click1-more-pillows",
                    "cand-3",
                    "No, I'm fine",
                    0.26,
                    "Audio-only fallback",
                ),
            ],
            "yes_no_question": "Do you want more pillows?",
        },
    ]
    return {"mode": "mock" if settings.use_mock else "live", "demos": demos}


@app.post("/api/analyze", response_model=AnalyzeResponse)
def analyze(
    req: AnalyzeRequest,
    service: SayItMyWayService = Depends(get_service),
) -> AnalyzeResponse:
    return service.analyze_utterance(req)


@app.post("/api/analyze-upload", response_model=AnalyzeResponse)
async def analyze_upload(
    session_id: str = Form(...),
    rough_transcript: str = Form(""),
    context_hint: str = Form(""),
    lip_summary_json: str = Form("{}"),
    audio_file: UploadFile | None = File(None),
    service: SayItMyWayService = Depends(get_service),
) -> AnalyzeResponse:
    audio_b64: str | None = None
    mime_type = "audio/wav"
    if audio_file is not None:
        raw = await audio_file.read()
        if raw:
            audio_b64 = base64.b64encode(raw).decode("ascii")
            mime_type = audio_file.content_type or "audio/wav"

    lip_summary = LipSummary.model_validate_json(lip_summary_json)
    req = AnalyzeRequest(
        session_id=session_id,
        audio_b64=audio_b64,
        audio_mime_type=mime_type,
        rough_transcript=rough_transcript,
        context_hint=context_hint,
        lip_summary=lip_summary,
    )
    return service.analyze_utterance(req)


@app.post("/api/live-session", response_model=LiveSessionResponse)
def live_session(
    req: LiveSessionRequest,
    service: SayItMyWayService = Depends(get_service),
) -> LiveSessionResponse:
    return service.create_live_repair_session(req)


@app.post("/api/voice-confirmed", response_model=VoiceConfirmedResponse)
def voice_confirmed(
    req: VoiceConfirmedRequest,
    service: SayItMyWayService = Depends(get_service),
) -> VoiceConfirmedResponse:
    try:
        return service.synthesize_confirmed_voice(req)
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
