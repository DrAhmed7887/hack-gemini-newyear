"""Pydantic schemas for Say It My Way API."""

from __future__ import annotations

from typing import Literal
from pydantic import BaseModel, Field


class LipFrameCue(BaseModel):
    """Single 30-FPS lip-kinematic sample from MediaPipe FaceLandmarker."""

    t_ms: int = Field(..., ge=0, description="Timestamp in milliseconds from utterance start")
    mouth_close: float = Field(..., ge=0.0, le=1.0)
    mouth_pucker: float = Field(..., ge=0.0, le=1.0)
    jaw_open: float = Field(..., ge=0.0, le=1.0)
    head_yaw: float = Field(0.0, ge=-1.0, le=1.0)
    head_pitch: float = Field(0.0, ge=-1.0, le=1.0)


class LipSummary(BaseModel):
    """Aggregated 30-FPS lip telemetry and viseme events."""

    fps: float = Field(30.0, ge=1.0, le=120.0)
    bilabial_seal_events: int = Field(0, ge=0, description="Count of /p, b, m/ closure events")
    bilabial_seal_duration_ms: int = Field(0, ge=0)
    lip_rounding_peak: float = Field(0.0, ge=0.0, le=1.0)
    head_shake_detected: bool = False
    head_nod_detected: bool = False
    frames: list[LipFrameCue] = Field(default_factory=list)


class AnalyzeRequest(BaseModel):
    """Input payload for /api/analyze (JSON mode or alongside audio)."""

    session_id: str = Field(..., min_length=1, max_length=128)
    audio_b64: str | None = Field(None, description="Base64-encoded WAV/WebM audio (2-4s)")
    audio_mime_type: str = Field("audio/wav")
    rough_transcript: str = Field("", description="Optional noisy audio-only baseline transcript")
    context_hint: str = Field("", description="Optional everyday setting hint (e.g., kitchen, desk)")
    lip_summary: LipSummary = Field(default_factory=LipSummary)


class CandidateOption(BaseModel):
    """A single speaker-confirmable candidate interpretation."""

    id: str
    text: str
    confidence: float = Field(..., ge=0.0, le=1.0)
    viseme_match_note: str
    confirmation_token: str


class DecisionGates(BaseModel):
    """Calibrated ambiguity and conflict gates from gemini-decision-2."""

    lip_audio_conflict: float = Field(..., ge=0.0, le=1.0)
    negation_flip_risk: float = Field(..., ge=0.0, le=1.0)
    overwrite_blocked: bool
    gate_model: str


class AnalyzeResponse(BaseModel):
    """Response from /api/analyze with 3 ranked candidates + 1 binary yes/no repair question."""

    session_id: str
    mode: Literal["live", "mock"]
    fusion_model: str
    audio_only_guess: str
    decision_gates: DecisionGates
    candidates: list[CandidateOption] = Field(..., min_length=1, max_length=3)
    yes_no_question: str
    latency_ms: int


class LiveSessionRequest(BaseModel):
    """Request to mint an ephemeral auth_token for Click-2 1-turn yes/no repair."""

    session_id: str = Field(..., min_length=1, max_length=128)
    yes_no_question: str = Field(..., min_length=1, max_length=300)
    candidates: list[str] = Field(default_factory=list, max_length=5)


class LiveSessionResponse(BaseModel):
    """Ephemeral WebRTC interaction credentials for gemini-live-1."""

    mode: Literal["live", "mock"]
    model: str
    interaction_id: str
    auth_token: str
    yes_no_question: str
    note: str


class VoiceConfirmedRequest(BaseModel):
    """Request to voice ONLY a speaker-confirmed phrase."""

    session_id: str = Field(..., min_length=1, max_length=128)
    candidate_id: str = Field(..., min_length=1, max_length=64)
    text: str = Field(..., min_length=1, max_length=300)
    confirmation_token: str = Field(..., min_length=16)


class VoiceConfirmedResponse(BaseModel):
    """Confirmed TTS audio response with SynthID & Gemini disclosure."""

    mode: Literal["live", "mock"]
    tts_model: str
    confirmed_text: str
    audio_b64: str
    mime_type: str
    ai_voiced_label: str = "AI-voiced via Gemini"
    synthid_preserved: bool = True
