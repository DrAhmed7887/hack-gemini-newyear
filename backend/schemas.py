"""Pydantic v2 API schemas matching contracts/api_contract.md and Round-2 security caps."""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field


ConfirmationMethod = Literal["tap", "keyboard", "head_nod", "binary_repair_confirm"]
RoutingChoice = Literal[
    "confirm_3_cards",
    "highlight_negation_guard",
    "binary_yes_no_first",
]
AnalysisSource = Literal[
    "recorded_real_capture",
    "scripted_illustrative_trace",
    "live_gemini_api",
    "deterministic_fallback",
]
VoiceSource = Literal["live_gemini_tts", "deterministic_fallback"]
AudioMimeType = Literal[
    "audio/wav",
    "audio/x-wav",
    "audio/wave",
    "audio/webm",
    "audio/ogg",
    "audio/mp4",
]
PriorCandidateText = Annotated[str, Field(max_length=300)]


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
    frames: list[KinematicFrame] = Field(default_factory=list, max_length=600)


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
    candidate_set_token: str = ""
    latency_ms: int | None = Field(default=None, ge=0)
    live_audio_baseline_transcript: str | None = None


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
    mouth_strip_jpeg_b64: str | None = None
    media_attribution: str = ""
    precomputed_analysis: AnalysisResult


class ScenariosResponse(BaseModel):
    scenarios: list[ScenarioItem] = Field(..., min_length=5, max_length=5)


class AnalyzeRequest(BaseModel):
    audio_wav_b64: str | None = Field(
        default=None,
        max_length=1_500_000,
        description="Base64 audio clip (<= 1.5M base64 chars).",
    )
    audio_mime_type: AudioMimeType = Field(default="audio/wav")
    mouth_strip_jpeg_b64: str | None = Field(
        default=None,
        max_length=400_000,
        description="Optional base64 image/jpeg 6-keyframe mouth ROI strip (<= 400k chars).",
    )
    kinematics: KinematicsPayload = Field(default_factory=KinematicsPayload)
    audio_only_hint: str | None = Field(default=None, max_length=300)
    scenario_id: str | None = Field(default=None, max_length=128)
    include_audio_baseline: bool = Field(
        default=False,
        description="When true, also run live gemini-transcribe-1 on audio_wav_b64 alone for side-by-side comparison.",
    )


class ConfirmRequest(BaseModel):
    session_nonce: str = Field(..., min_length=1, max_length=128)
    candidate_id: str = Field(..., min_length=1, max_length=64)
    confirmed_text: str = Field(..., min_length=1, max_length=300)
    confirmation_method: ConfirmationMethod
    candidate_set_token: str | None = Field(
        default=None,
        max_length=16_384,
        description="Server-signed candidate-set token from /api/scenarios, /api/analyze, or /api/repair-turn.",
    )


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
        max_length=16_384,
        description="Single-use HMAC-SHA256 token minted by /api/confirm; missing/invalid yields HTTP 403.",
    )
    voice: str = Field(default="Kore", min_length=1, max_length=64)


class VoiceConfirmedResponse(BaseModel):
    audio_wav_b64: str
    mime_type: str = "audio/wav"
    model_used: str
    source: VoiceSource = "live_gemini_tts"
    provenance_label: str = (
        "AI-voiced via Gemini (SynthID watermark preserved) · Speaker-confirmed"
    )
    confirmed_text: str
    latency_ms: int = Field(..., ge=0)


class LiveSessionRequest(BaseModel):
    session_nonce: str = Field(..., min_length=1, max_length=128)
    binary_repair_question: str = Field(default="", max_length=300)
    prior_candidates: list[PriorCandidateText] = Field(default_factory=list, max_length=5)
    candidate_set_token: str | None = Field(
        default=None,
        max_length=16_384,
        description="Server-signed candidate-set token; Live system_instruction is built strictly from this verified token.",
    )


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
    binary_repair_question: str = Field(default="", max_length=300)
    yes_no_answer: Literal["yes", "no"]
    prior_candidates: list[PriorCandidateText] = Field(default_factory=list, max_length=5)
    extra_hint: str | None = Field(default=None, max_length=300)
    candidate_set_token: str | None = Field(
        default=None,
        max_length=16_384,
        description="Server-signed candidate-set token; repair context is reconstructed strictly from this verified token.",
    )


class RepairTurnResponse(BaseModel):
    session_nonce: str
    candidates: list[CandidateItem] = Field(..., min_length=3, max_length=3)
    followup_yes_no_question: str
    model_used: str
    candidate_set_token: str = ""
