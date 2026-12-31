"""Pydantic v2 API schemas matching contracts/api_contract.md."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


ConfirmationMethod = Literal["tap", "keyboard", "head_nod", "binary_repair_confirm"]
RoutingChoice = Literal[
    "confirm_3_cards",
    "highlight_negation_guard",
    "binary_yes_no_first",
]
AnalysisSource = Literal["cached_verified_trace", "live_gemini_api", "deterministic_fallback"]


class HealthModels(BaseModel):
    multimodal_candidates: str
    decision_gate: str
    live_repair: str
    confirmed_tts: str


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"
    api_version: Literal["v1beta"] = "v1beta"
    gemini_key_configured: bool
    models: HealthModels
    store_policy: Literal[False] = False
    live_quota_remaining_today: int = Field(..., ge=0)


class KinematicFrame(BaseModel):
    t_ms: int = Field(..., ge=0)
    mouth_close: float = Field(..., ge=0.0, le=1.0)
    mouth_pucker: float = Field(..., ge=0.0, le=1.0)
    jaw_open: float = Field(..., ge=0.0, le=1.0)
    lip_aperture: float = Field(..., ge=0.0, le=1.0)
    lip_spread: float = Field(..., ge=0.0, le=1.0)
    head_yaw_deg: float = Field(0.0, ge=-90.0, le=90.0)
    head_pitch_deg: float = Field(0.0, ge=-90.0, le=90.0)


class KinematicsPayload(BaseModel):
    fps: float = Field(30.0, ge=1.0, le=120.0)
    frame_count: int = Field(0, ge=0)
    bilabial_closure_count: int = Field(0, ge=0)
    longest_bilabial_seal_ms: int = Field(0, ge=0)
    mouth_close_peak: float = Field(0.0, ge=0.0, le=1.0)
    mouth_pucker_peak: float = Field(0.0, ge=0.0, le=1.0)
    jaw_open_peak: float = Field(0.0, ge=0.0, le=1.0)
    head_shake_detected: bool = False
    head_nod_detected: bool = False
    frames: list[KinematicFrame] = Field(default_factory=list)


class CandidateItem(BaseModel):
    id: str = Field(..., min_length=1, max_length=64)
    rank: int = Field(..., ge=1, le=3)
    text: str = Field(..., min_length=1, max_length=300)
    viseme_match_note: str = Field(..., min_length=1, max_length=400)


class NoulGateScore(BaseModel):
    """Calibrated gemini-decision-2 noul score spanning [0.0, 1.0]."""

    noul: float = Field(..., ge=0.0, le=1.0)
    confidence: float = Field(..., ge=0.0, le=1.0)


class RoutingActionScore(BaseModel):
    choice: RoutingChoice
    confidence: float = Field(..., ge=0.0, le=1.0)
    probabilities: dict[str, float]


class DecisionGateResult(BaseModel):
    lip_audio_conflict: NoulGateScore
    negation_flip_risk: NoulGateScore
    routing_action: RoutingActionScore
    auto_voice_allowed: Literal[False] = False


class AnalysisResult(BaseModel):
    session_nonce: str = Field(..., min_length=1, max_length=128)
    source: AnalysisSource
    model_used: str
    decision_model_used: str
    candidates: list[CandidateItem] = Field(..., min_length=3, max_length=3)
    viseme_rationale: str
    binary_repair_question: str
    decision_gate: DecisionGateResult
    latency_ms: int | None = Field(default=None, ge=0)


class AudioOnlyBaseline(BaseModel):
    transcript: str
    failure_mode: str


class ScenarioItem(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    id: str
    title: str
    is_honesty_limit_case: bool
    context_note: str
    intended_meaning: str
    audio_only_baseline: AudioOnlyBaseline
    duration_ms: int = Field(..., gt=0)
    bilabial_window_ms: tuple[int, int]
    kinematics: KinematicsPayload
    sample_audio_wav_b64: str
    precomputed_analysis: AnalysisResult


class ScenariosResponse(BaseModel):
    scenarios: list[ScenarioItem] = Field(..., min_length=5, max_length=5)


class AnalyzeRequest(BaseModel):
    audio_wav_b64: str | None = Field(
        default=None,
        description="Base64 audio/wav or audio/webm clip.",
    )
    audio_mime_type: str = Field(default="audio/wav", min_length=3, max_length=64)
    mouth_strip_jpeg_b64: str | None = Field(
        default=None,
        description="Optional base64 image/jpeg 3-keyframe mouth ROI strip.",
    )
    kinematics: KinematicsPayload = Field(default_factory=KinematicsPayload)
    audio_only_hint: str | None = Field(default=None, max_length=300)
    scenario_id: str | None = Field(default=None, max_length=128)


class ConfirmRequest(BaseModel):
    session_nonce: str = Field(..., min_length=1, max_length=128)
    candidate_id: str = Field(..., min_length=1, max_length=64)
    confirmed_text: str = Field(..., min_length=1, max_length=300)
    confirmation_method: ConfirmationMethod


class ConfirmResponse(BaseModel):
    confirmation_token: str
    confirmed_text: str
    issued_at: int
    expires_in_seconds: int = Field(..., gt=0)


class VoiceConfirmedRequest(BaseModel):
    session_nonce: str = Field(..., min_length=1, max_length=128)
    confirmed_text: str = Field(..., min_length=1, max_length=300)
    confirmation_token: str | None = Field(
        default=None,
        description="HMAC-SHA256 token minted by /api/confirm; missing/invalid yields HTTP 403.",
    )
    voice: str = Field(default="Kore", min_length=1, max_length=64)


class VoiceConfirmedResponse(BaseModel):
    audio_wav_b64: str
    mime_type: str = "audio/wav"
    model_used: str
    provenance_label: str = (
        "AI-voiced via Gemini (SynthID watermark preserved) · Speaker-confirmed"
    )
    confirmed_text: str
    latency_ms: int = Field(..., ge=0)


class LiveSessionRequest(BaseModel):
    session_nonce: str = Field(..., min_length=1, max_length=128)
    binary_repair_question: str = Field(..., min_length=1, max_length=300)
    prior_candidates: list[str] = Field(default_factory=list, max_length=5)


class LiveSessionResponse(BaseModel):
    live_available: bool
    interaction_id: str | None = None
    auth_token: str | None = None
    model_used: str | None = None
    api_version: Literal["v1beta"] = "v1beta"
    reason: str | None = None
    live_quota_remaining_today: int = Field(..., ge=0)
    fallback_endpoint: str = "/api/repair-turn"


class RepairTurnRequest(BaseModel):
    session_nonce: str = Field(..., min_length=1, max_length=128)
    binary_repair_question: str = Field(..., min_length=1, max_length=300)
    yes_no_answer: Literal["yes", "no"]
    prior_candidates: list[str] = Field(default_factory=list, max_length=5)
    extra_hint: str | None = Field(default=None, max_length=300)


class RepairTurnResponse(BaseModel):
    session_nonce: str
    candidates: list[CandidateItem] = Field(..., min_length=3, max_length=3)
    followup_yes_no_question: str
    model_used: str
