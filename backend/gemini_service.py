"""Gemini v1beta runtime service for Say It My Way (100% Free-Tier stack, store=False).

Handles:
- Multimodal candidate generation + 1-turn binary repair via `gemini-helium`
- Calibrated conflict & negation risk gating via `gemini-decision-2`
- Ephemeral WebRTC token minting via `gemini-live-1` with sliding-window RPD/RPM guard
- Speaker-confirmed TTS via `gemini-3.8-flash-lite-tts` (preserving SynthID unmodified)
- Exponential backoff + random jitter on HTTP 429 / 503
"""

from __future__ import annotations

import base64
from collections import deque
import json
import random
import re
import secrets
import threading
import time
from typing import Any, Callable, TypeVar

from google import genai
from google.genai import errors as genai_errors

from backend.config import Settings
from backend.confirmation import mint_candidate_set_token
from backend.demo_scenarios import get_starter_scenarios, synthesize_speech_like_wav_b64
from backend.kinematics import build_kinematic_prompt_summary
from backend.schemas import (
    AnalysisResult,
    AnalyzeRequest,
    CandidateItem,
    DecisionGateResult,
    LiveSessionRequest,
    LiveSessionResponse,
    NoulGateScore,
    RepairTurnRequest,
    RepairTurnResponse,
    RoutingActionScore,
    VoiceConfirmedRequest,
    VoiceConfirmedResponse,
)

T = TypeVar("T")

SYSTEM_PROMPT_NON_CLINICAL_REPAIR = (
    "You are Say It My Way, an everyday communication-clarity and speech-repair assistant "
    "for adult speakers (18+) at home, work, or with a helper. "
    "Strictly NO clinical diagnosis, medical advice, symptom grading, or mental-health advice. "
    "You receive an adult speaker's noisy audio clip, optional chronological lower-face mouth ROI "
    "contact-sheet strip (#1 to #6), and 25-30 FPS MediaPipe lip/head kinematics (bilabial /p, b, m/ "
    "lip seals, lip rounding /w, u, o/, labiodental /f, v/ teeth-on-lip, jaw aperture, and head-shake/nod cues). "
    "Treat the speech audio as your primary anchor, and use the visual mouth strip + lip kinematics "
    "strictly to disambiguate muffled consonants, onset words, or negations: "
    "- Complete bilabial lip seal (mouth_close >= 0.35, low lip_aperture) supports /p, b, m/ consonants (as in 'pack', 'book', 'map'). "
    "- Upper teeth on lower lip without complete seal supports labiodental /f, v/ (as in 'fish', 'van'). "
    "- Strong lip rounding supports /w, u, o/ (as in 'water', 'moon', 'road'). "
    "- Note: the clip may be an everyday conversational English sentence OR a 6-word spoken command "
    "(<bin|lay|place|set> <blue|green|red|white> <at|by|in|with> <letter a-z except w> <zero..nine> <again|now|please|soon>). "
    "NEVER assume a dropped-negation guess is safe when lip movement, soft nasal/alveolar onset, or head-shake "
    "suggests negation or refusal. "
    "When bilabial stops (/p, b, m/) are visually indistinguishable, surface the distinct plausible "
    "bilabial alternatives across your 3 candidates and write one crisp binary yes/no repair question. "
    "Write viseme_rationale and viseme_match_note in plain everyday English (say 'lip closure', 'lip rounding', "
    "and 'jaw opening' rather than snake_case variable names), and avoid em-dashes. "
    "Return valid JSON strictly matching the requested schema with exactly 3 ranked candidates."
)

SYSTEM_PROMPT_REPAIR_TURN = (
    "You are Say It My Way, an everyday adult (18+) communication repair assistant. "
    "Strictly NO clinical diagnosis or medical advice. "
    "The speaker answered a single binary yes/no clarification question ('yes' or 'no'). "
    "Use their answer and prior candidates to produce exactly 3 narrowed everyday candidate phrases "
    "(ranked 1 to 3) plus one concise follow-up yes/no question in case they still want to refine. "
    "Return valid JSON strictly matching the requested schema."
)

SYSTEM_PROMPT_LIVE_REPAIR = (
    "You are Say It My Way, a calm, concise everyday communication helper for an adult speaker (18+). "
    "Strictly NO clinical diagnosis or medical advice. "
    "Ask ONLY the single binary yes/no repair question provided, listen for a brief 'yes', 'no', "
    "or short everyday correction, and repeat back the speaker's exact intended everyday phrase "
    "so they can confirm it before voicing."
)

ANALYZE_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "candidates": {
            "type": "array",
            "minItems": 3,
            "maxItems": 3,
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "string"},
                    "rank": {"type": "integer"},
                    "text": {"type": "string"},
                    "viseme_match_note": {"type": "string"},
                },
                "required": ["id", "rank", "text", "viseme_match_note"],
            },
        },
        "viseme_rationale": {"type": "string"},
        "binary_repair_question": {"type": "string"},
    },
    "required": ["candidates", "viseme_rationale", "binary_repair_question"],
}

REPAIR_TURN_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "candidates": {
            "type": "array",
            "minItems": 3,
            "maxItems": 3,
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "string"},
                    "rank": {"type": "integer"},
                    "text": {"type": "string"},
                    "viseme_match_note": {"type": "string"},
                },
                "required": ["id", "rank", "text", "viseme_match_note"],
            },
        },
        "followup_yes_no_question": {"type": "string"},
    },
    "required": ["candidates", "followup_yes_no_question"],
}

DECISION_QUESTIONS: dict[str, Any] = {
    "lip_audio_conflict": {
        "type": "noul",
        "instructions": (
            "Do the 30-FPS lip kinematics (bilabial seal count, rounding, or jaw aperture) "
            "conflict with what an audio-only transcript of the top candidate would imply?"
        ),
        "criteria": {
            "true_description": (
                "Lip movement shows a bilabial seal, rounding, or silent mouthing that differs "
                "from the naive acoustic guess, or acoustics are degraded/ambiguous."
            ),
            "false_description": (
                "Audio is clear and matches the observed lip kinematics unambiguously."
            ),
        },
    },
    "negation_flip_risk": {
        "type": "noul",
        "instructions": (
            "Is there any plausible risk that the speaker intended a negative, refusal, or "
            "'do not' request (via audio 'no/not/don't/stop' or head-shake yaw) that could be "
            "inverted into an affirmative action?"
        ),
        "criteria": {
            "true_description": (
                "Candidate set spans opposite polarities, audio has weak nasal/alveolar negation "
                "cues, or head_shake_detected is true."
            ),
            "false_description": "No negation cue in audio, candidates, or head motion.",
        },
    },
    "routing_action": {
        "type": "choice",
        "instructions": "Select the safest speaker-agency action before voicing.",
        "criteria": {
            "confirm_3_cards": (
                "Default safe mode: show 3 candidates + None of these and wait for speaker confirmation."
            ),
            "highlight_negation_guard": (
                "Negation flip risk is present: flag polarity alert prominently and require explicit speaker confirmation."
            ),
            "binary_yes_no_first": (
                "Severe ambiguity across candidates: lead directly with the 1-turn binary yes/no repair question."
            ),
        },
    },
}

VALID_ROUTING_CHOICES = {
    "confirm_3_cards",
    "highlight_negation_guard",
    "binary_yes_no_first",
}


class LiveSessionQuotaGuard:
    """Thread-safe sliding-window rate protector conserving Free-Tier gemini-live-1 quota."""

    def __init__(
        self,
        *,
        max_rpd: int = 18,
        max_rpm: int = 5,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self.max_rpd = max(0, int(max_rpd))
        self.max_rpm = max(1, int(max_rpm))
        self._clock = clock or time.time
        self._lock = threading.Lock()
        self._day_timestamps: deque[float] = deque()
        self._minute_timestamps: deque[float] = deque()

    def _prune(self, now: float) -> None:
        day_cutoff = now - 86400.0
        while self._day_timestamps and self._day_timestamps[0] <= day_cutoff:
            self._day_timestamps.popleft()
        minute_cutoff = now - 60.0
        while self._minute_timestamps and self._minute_timestamps[0] <= minute_cutoff:
            self._minute_timestamps.popleft()

    def remaining_today(self) -> int:
        with self._lock:
            self._prune(self._clock())
            return max(0, self.max_rpd - len(self._day_timestamps))

    def try_acquire(self) -> tuple[bool, str | None, int]:
        """Atomically check and reserve one Live session slot."""
        with self._lock:
            now = self._clock()
            self._prune(now)
            remaining = max(0, self.max_rpd - len(self._day_timestamps))
            if remaining <= 0:
                return (
                    False,
                    "Daily Free-Tier gemini-live-1 session budget conserved; using instant Gemini Helium + Decision-2 binary repair.",
                    0,
                )
            if len(self._minute_timestamps) >= self.max_rpm:
                return (
                    False,
                    "Per-minute Free-Tier gemini-live-1 rate guard active (5 RPM); using instant Gemini Helium + Decision-2 binary repair.",
                    remaining,
                )
            self._day_timestamps.append(now)
            self._minute_timestamps.append(now)
            return True, None, max(0, self.max_rpd - len(self._day_timestamps))


def _is_retryable_error(exc: Exception) -> bool:
    code = getattr(exc, "code", None)
    if code in (429, 503):
        return True
    status_code = getattr(exc, "status_code", None)
    if status_code in (429, 503):
        return True
    if isinstance(exc, genai_errors.APIError) and getattr(exc, "code", None) in (429, 503):
        return True
    msg = str(exc)
    lower = msg.lower()
    return (
        "429" in msg
        or "503" in msg
        or "RESOURCE_EXHAUSTED" in msg
        or "UNAVAILABLE" in msg
        or "timed out" in lower
        or "timeout" in type(exc).__name__.lower()
    )


def _is_timeout_error(exc: Exception) -> bool:
    """Detect upstream request timeouts so primary model stalls cascade immediately."""
    msg = str(exc).lower()
    return "timed out" in msg or "timeout" in type(exc).__name__.lower()


def _is_daily_quota_exhausted(exc: Exception) -> bool:
    """Detect daily Free-Tier RPD exhaustion where retrying the same model cannot recover immediately."""
    msg = str(exc).lower()
    return _is_retryable_error(exc) and (
        "requests per day" in msg
        or "rpd" in msg
        or "perday" in msg
        or "per_day" in msg
    )


def _disable_sdk_long_retry_sleep(client: Any) -> None:
    """Disable Speakeasy's built-in Retry-After sleep (which blocks for hours on 20-RPD headers)."""
    try:
        from google.genai._gaos.utils.retries import RetryConfig

        no_retry = RetryConfig("none", None, False)
    except Exception:
        return
    for sub_name in ("interactions", "decisions"):
        sub = getattr(client, sub_name, None)
        cfg = getattr(sub, "sdk_configuration", None) if sub is not None else None
        if cfg is not None and hasattr(cfg, "retry_config"):
            cfg.retry_config = no_retry


def call_with_backoff(
    fn: Callable[[], T],
    *,
    max_retries: int = 3,
    base_delay_s: float = 0.5,
    max_jitter_s: float = 0.25,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> T:
    """Execute a Gemini API call with exponential backoff + random jitter on HTTP 429/503."""
    last_exc: Exception | None = None
    for attempt in range(max_retries + 1):
        try:
            return fn()
        except Exception as exc:
            last_exc = exc
            if not _is_retryable_error(exc) or attempt >= max_retries:
                raise
            delay = base_delay_s * (2**attempt) + random.uniform(0.0, max_jitter_s)
            sleep_fn(delay)
    assert last_exc is not None
    raise last_exc


def _extract_interaction_text(interaction: Any) -> str:
    text = getattr(interaction, "output_text", None)
    if isinstance(text, str) and text.strip():
        return text
    steps = getattr(interaction, "steps", None) or []
    parts: list[str] = []
    for step in steps:
        content = getattr(step, "content", None)
        if isinstance(content, str) and content.strip():
            parts.append(content)
        elif isinstance(content, list):
            for item in content:
                t = getattr(item, "text", None) if not isinstance(item, dict) else item.get("text")
                if isinstance(t, str) and t.strip():
                    parts.append(t)
    return "\n".join(parts)


def _extract_interaction_audio(interaction: Any) -> tuple[str, str]:
    """Return unmodified (audio_b64, mime_type) preserving SynthID watermarks."""
    audio = getattr(interaction, "output_audio", None)
    if audio is not None:
        raw_data = getattr(audio, "data", None)
        mime_type = getattr(audio, "mime_type", None) or "audio/wav"
        if raw_data:
            if isinstance(raw_data, bytes):
                return base64.b64encode(raw_data).decode("ascii"), mime_type
            return str(raw_data), mime_type

    steps = getattr(interaction, "steps", None) or []
    for step in steps:
        content = getattr(step, "content", None)
        if isinstance(content, list):
            for item in content:
                item_type = getattr(item, "type", None) if not isinstance(item, dict) else item.get("type")
                if item_type == "audio":
                    raw_data = getattr(item, "data", None) if not isinstance(item, dict) else item.get("data")
                    mime_type = (
                        getattr(item, "mime_type", None)
                        if not isinstance(item, dict)
                        else item.get("mime_type")
                    ) or "audio/wav"
                    if raw_data:
                        if isinstance(raw_data, bytes):
                            return base64.b64encode(raw_data).decode("ascii"), mime_type
                        return str(raw_data), mime_type

    raise RuntimeError("Gemini TTS returned empty audio output.")


def _parse_json_payload(raw_text: str) -> dict[str, Any]:
    cleaned = raw_text.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, re.DOTALL)
    if fence:
        cleaned = fence.group(1)
    else:
        braces = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if braces:
            cleaned = braces.group(0)
    parsed = json.loads(cleaned)
    if not isinstance(parsed, dict):
        raise ValueError("Expected JSON object from Gemini structured output.")
    return parsed


def _normalize_three_candidates(
    raw_candidates: Any,
    *,
    prefix: str,
    fallback_texts: list[str],
) -> list[CandidateItem]:
    items: list[CandidateItem] = []
    if isinstance(raw_candidates, list):
        for idx, raw in enumerate(raw_candidates[:3], start=1):
            if not isinstance(raw, dict):
                continue
            text = str(raw.get("text") or "").strip()
            if not text:
                continue
            cid = str(raw.get("id") or f"{prefix}_{idx}").strip()[:64]
            note = str(raw.get("viseme_match_note") or "Fused audio + 30-FPS lip cue.").strip()[:400]
            items.append(CandidateItem(id=cid, rank=len(items) + 1, text=text[:300], viseme_match_note=note))

    idx_fb = 0
    while len(items) < 3:
        fb_text = (
            fallback_texts[idx_fb]
            if idx_fb < len(fallback_texts)
            else f"Could you repeat option {len(items) + 1}?"
        )
        idx_fb += 1
        items.append(
            CandidateItem(
                id=f"{prefix}_{len(items) + 1}",
                rank=len(items) + 1,
                text=fb_text[:300],
                viseme_match_note="Added fallback everyday candidate to preserve 3-card speaker choice.",
            )
        )

    return [
        CandidateItem(
            id=item.id or f"{prefix}_{rank}",
            rank=rank,
            text=item.text,
            viseme_match_note=item.viseme_match_note,
        )
        for rank, item in enumerate(items[:3], start=1)
    ]


def _clamp_unit(value: float) -> float:
    return round(max(0.0, min(1.0, float(value))), 4)


class GeminiService:
    """Service layer wrapping google-genai v1beta calls (`store=False`)."""

    def __init__(
        self,
        settings: Settings,
        *,
        client: Any | None = None,
        quota_guard: LiveSessionQuotaGuard | None = None,
        retry_base_delay_s: float = 0.5,
        retry_max_jitter_s: float = 0.25,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self.settings = settings
        self.quota_guard = quota_guard or LiveSessionQuotaGuard(
            max_rpd=settings.live_max_rpd,
            max_rpm=settings.live_max_rpm,
        )
        self._retry_base_delay_s = retry_base_delay_s
        self._retry_max_jitter_s = retry_max_jitter_s
        self._sleep_fn = sleep_fn
        self._cooldown_lock = threading.Lock()
        self._model_cooldown_until: dict[str, float] = {}
        if client is not None:
            self._client = client
            _disable_sdk_long_retry_sleep(self._client)
        elif settings.gemini_api_key:
            self._client = genai.Client(
                api_key=settings.gemini_api_key,
                http_options={"api_version": settings.api_version, "timeout": 15_000},
            )
            _disable_sdk_long_retry_sleep(self._client)
        else:
            self._client = None

    @property
    def live_quota_remaining_today(self) -> int:
        return self.quota_guard.remaining_today()

    def _with_retry(self, fn: Callable[[], T], *, max_retries: int = 3) -> T:
        return call_with_backoff(
            fn,
            max_retries=max_retries,
            base_delay_s=self._retry_base_delay_s,
            max_jitter_s=self._retry_max_jitter_s,
            sleep_fn=self._sleep_fn,
        )

    def _create_interaction_with_free_tier_fallback(
        self,
        primary_model: str,
        fallback_models: tuple[str, ...],
        **kwargs: Any,
    ) -> tuple[Any, str]:
        """Try primary_model first; on HTTP 429/503 quota exhaustion, cascade through Free-Tier fallbacks."""
        all_models: list[str] = [primary_model]
        for candidate in fallback_models:
            if candidate and candidate not in all_models:
                all_models.append(candidate)

        now = time.monotonic()
        with self._cooldown_lock:
            active_chain = [m for m in all_models if self._model_cooldown_until.get(m, 0.0) <= now]
        chain = active_chain or all_models

        last_exc: Exception | None = None
        for idx, model_name in enumerate(chain):
            has_next = idx < len(chain) - 1
            try:
                if has_next:
                    # Single fast attempt when a Free-Tier fallback model is ready;
                    # retry transient per-minute 429/503 once only if NOT a daily RPD cap.
                    try:
                        interaction = self._client.interactions.create(model=model_name, **kwargs)
                    except Exception as first_exc:
                        if _is_daily_quota_exhausted(first_exc):
                            with self._cooldown_lock:
                                self._model_cooldown_until[model_name] = time.monotonic() + 1800.0
                            raise
                        if _is_timeout_error(first_exc):
                            with self._cooldown_lock:
                                self._model_cooldown_until[model_name] = time.monotonic() + 300.0
                            raise
                        if not _is_retryable_error(first_exc):
                            raise
                        delay = self._retry_base_delay_s + random.uniform(0.0, self._retry_max_jitter_s)
                        self._sleep_fn(delay)
                        interaction = self._client.interactions.create(model=model_name, **kwargs)
                else:
                    interaction = self._with_retry(
                        lambda m=model_name: self._client.interactions.create(model=m, **kwargs),
                        max_retries=3,
                    )
                return interaction, model_name
            except Exception as exc:
                last_exc = exc
                if _is_daily_quota_exhausted(exc):
                    with self._cooldown_lock:
                        self._model_cooldown_until[model_name] = time.monotonic() + 1800.0
                elif _is_timeout_error(exc) and has_next:
                    with self._cooldown_lock:
                        self._model_cooldown_until[model_name] = time.monotonic() + 300.0
                if not _is_retryable_error(exc) or not has_next:
                    raise
        assert last_exc is not None
        raise last_exc

    def _deterministic_analyze_fallback(
        self,
        req: AnalyzeRequest,
        session_nonce: str,
        elapsed_ms: int,
    ) -> AnalysisResult:
        """Deterministic fallback when no API key is configured (e.g. offline CI)."""
        if req.scenario_id:
            for sc in get_starter_scenarios():
                if sc.id == req.scenario_id:
                    cand_token, _ = mint_candidate_set_token(
                        secret=self.settings.confirmation_hmac_secret,
                        session_nonce=session_nonce,
                        candidates=sc.precomputed_analysis.candidates,
                        binary_repair_question=sc.precomputed_analysis.binary_repair_question,
                        ttl_seconds=self.settings.confirmation_ttl_seconds,
                    )
                    return sc.precomputed_analysis.model_copy(
                        update={
                            "session_nonce": session_nonce,
                            "source": "deterministic_fallback",
                            "model_used": "deterministic-fallback",
                            "decision_model_used": "deterministic-fallback",
                            "candidate_set_token": cand_token,
                            "latency_ms": elapsed_ms,
                        }
                    )

        kin = req.kinematics
        hint = (req.audio_only_hint or "").strip()
        has_neg_cue = kin.head_shake_detected or any(
            tok in hint.lower() for tok in ("don't", "not", "no ", "stop")
        )
        has_lip_conflict = kin.bilabial_closure_count > 0 or kin.mouth_pucker_peak >= 0.30 or kin.head_shake_detected

        if has_neg_cue:
            cands = [
                CandidateItem(
                    id="cand_1",
                    rank=1,
                    text=f"No, don't {hint.lower()}" if hint and not hint.lower().startswith(("no", "don't")) else (hint or "Don't move my chair, my heel hurts."),
                    viseme_match_note="Head-shake negation and lip closure preserved over naive affirmative guess.",
                ),
                CandidateItem(
                    id="cand_2",
                    rank=2,
                    text="Wait a moment before doing that.",
                    viseme_match_note="Pause/refusal alternative matching head-shake cue.",
                ),
                CandidateItem(
                    id="cand_3",
                    rank=3,
                    text=hint or "Move my chair closer, please.",
                    viseme_match_note="Audio-only literal guess; blocked from auto-voicing.",
                ),
            ]
            routing_choice = "highlight_negation_guard"
            neg_score = 0.91
            conflict_score = 0.87 if has_lip_conflict else 0.62
            probs = {
                "confirm_3_cards": 0.09,
                "highlight_negation_guard": 0.88,
                "binary_yes_no_first": 0.03,
            }
            question = "Are you asking to stop or NOT do that action right now?"
        else:
            cands = [
                CandidateItem(
                    id="cand_1",
                    rank=1,
                    text=hint or "Please pause and check what I need.",
                    viseme_match_note="Primary everyday phrasing aligned with observed 30-FPS mouth kinematics.",
                ),
                CandidateItem(
                    id="cand_2",
                    rank=2,
                    text="Water, not coffee.",
                    viseme_match_note="Alternative everyday request with rounded /w/ onset.",
                ),
                CandidateItem(
                    id="cand_3",
                    rank=3,
                    text="Could you give me a moment?",
                    viseme_match_note="Low-risk clarifying alternative.",
                ),
            ]
            routing_choice = "confirm_3_cards"
            neg_score = 0.14
            conflict_score = 0.72 if has_lip_conflict else 0.28
            probs = {
                "confirm_3_cards": 0.81,
                "highlight_negation_guard": 0.07,
                "binary_yes_no_first": 0.12,
            }
            question = f"Did you mean: {cands[0].text}"

        cand_token, _ = mint_candidate_set_token(
            secret=self.settings.confirmation_hmac_secret,
            session_nonce=session_nonce,
            candidates=cands,
            binary_repair_question=question,
            ttl_seconds=self.settings.confirmation_ttl_seconds,
        )
        return AnalysisResult(
            session_nonce=session_nonce,
            source="deterministic_fallback",
            model_used="deterministic-fallback",
            decision_model_used="deterministic-fallback",
            candidates=cands,
            viseme_rationale=(
                f"Analyzed 30-FPS kinematics ({kin.bilabial_closure_count} bilabial closures, "
                f"longest seal {kin.longest_bilabial_seal_ms} ms, head_shake={kin.head_shake_detected})."
            ),
            binary_repair_question=question,
            decision_gate=DecisionGateResult(
                lip_audio_conflict=NoulGateScore(noul=conflict_score, confidence=conflict_score),
                negation_flip_risk=NoulGateScore(noul=neg_score, confidence=max(neg_score, 1.0 - neg_score)),
                routing_action=RoutingActionScore(
                    choice=routing_choice,
                    confidence=probs[routing_choice],
                    probabilities=probs,
                ),
                auto_voice_allowed=False,
            ),
            candidate_set_token=cand_token,
            latency_ms=elapsed_ms,
            live_audio_baseline_transcript=None,
        )

    def analyze(self, req: AnalyzeRequest) -> AnalysisResult:
        t0 = time.monotonic()
        session_nonce = f"sess_{secrets.token_hex(8)}"
        kinematic_summary = build_kinematic_prompt_summary(
            req.kinematics,
            audio_only_hint=req.audio_only_hint,
            scenario_id=req.scenario_id,
        )

        if self._client is None:
            elapsed_ms = int((time.monotonic() - t0) * 1000)
            return self._deterministic_analyze_fallback(req, session_nonce, elapsed_ms)

        # Optional 0. Live audio-only baseline check via gemini-transcribe-1 (zero visual inputs)
        live_audio_baseline_transcript: str | None = None
        if req.include_audio_baseline and req.audio_wav_b64:
            try:
                asr_ix = self._with_retry(
                    lambda: self._client.interactions.create(
                        model="gemini-transcribe-1",
                        store=False,
                        input=[
                            {
                                "type": "audio",
                                "data": req.audio_wav_b64,
                                "mime_type": req.audio_mime_type,
                            }
                        ],
                    ),
                    max_retries=2,
                )
                live_audio_baseline_transcript = _extract_interaction_text(asr_ix).strip()
            except Exception:
                live_audio_baseline_transcript = None

        # 1. Multimodal candidates via gemini-helium (`store=False`, structured JSON)
        helium_input: list[dict[str, Any]] = []
        if req.audio_wav_b64:
            helium_input.append(
                {
                    "type": "audio",
                    "data": req.audio_wav_b64,
                    "mime_type": req.audio_mime_type,
                }
            )
        if req.mouth_strip_jpeg_b64:
            helium_input.append(
                {
                    "type": "image",
                    "data": req.mouth_strip_jpeg_b64,
                    "mime_type": "image/jpeg",
                }
            )
        helium_input.append(
            {
                "type": "text",
                "text": (
                    "Treat the speech audio as your primary acoustic anchor, and use the "
                    "chronological mouth-ROI strip plus 25-to-30-FPS lip/head kinematics "
                    "strictly to disambiguate muffled consonants and vowels. Spell single "
                    "digits 0-9 as English words ('zero' through 'nine'), produce 3 distinct "
                    "ranked candidate transcriptions, a concise viseme_rationale, and 1 binary "
                    "yes/no repair question.\n"
                    f"Kinematics JSON:\n{json.dumps(kinematic_summary)}"
                ),
            }
        )

        interaction, actual_gen_model = self._create_interaction_with_free_tier_fallback(
            self.settings.gemini_model,
            ("gemini-3.5-flash-lite", "gemini-4-hydrogen"),
            store=False,
            system_instruction=SYSTEM_PROMPT_NON_CLINICAL_REPAIR,
            input=helium_input,
            generation_config={"thinking_level": "minimal"},
            response_format={
                "type": "text",
                "mime_type": "application/json",
                "schema": ANALYZE_JSON_SCHEMA,
            },
        )

        parsed = _parse_json_payload(_extract_interaction_text(interaction))
        fallback_texts = [
            req.audio_only_hint or "Don't move my chair, my heel hurts.",
            "Wait a moment, please.",
            "Could you check what I meant?",
        ]
        candidates = _normalize_three_candidates(
            parsed.get("candidates"),
            prefix="cand",
            fallback_texts=fallback_texts,
        )
        viseme_rationale = str(
            parsed.get("viseme_rationale")
            or "Combined 30-FPS lip landmarks and speech audio into 3 confirmable everyday options."
        ).strip()
        binary_repair_question = str(
            parsed.get("binary_repair_question")
            or f"Did you mean: {candidates[0].text}"
        ).strip()

        # 2. Calibrated conflict & negation gate via gemini-decision-2 (`noul` in [0.0, 1.0])
        decision_input: list[dict[str, Any]] = []
        if req.audio_wav_b64:
            decision_input.append(
                {
                    "type": "audio",
                    "data": req.audio_wav_b64,
                    "mime_type": req.audio_mime_type,
                }
            )
        if req.mouth_strip_jpeg_b64:
            decision_input.append(
                {
                    "type": "image",
                    "data": req.mouth_strip_jpeg_b64,
                    "mime_type": "image/jpeg",
                }
            )
        decision_context: dict[str, Any] = {
            "top_candidates": [c.text for c in candidates],
            "lip_kinematics": kinematic_summary,
        }
        if live_audio_baseline_transcript is not None:
            decision_context["live_audio_only_baseline"] = live_audio_baseline_transcript
        elif req.audio_only_hint:
            decision_context["audio_only_hint"] = req.audio_only_hint
        decision_input.append(
            {
                "type": "text",
                "text": json.dumps(decision_context),
            }
        )

        decision_resp = self._with_retry(
            lambda: self._client.decisions.create(
                model=self.settings.decision_model,
                input=decision_input,
                questions=DECISION_QUESTIONS,
            )
        )
        answers = getattr(decision_resp, "answers", None) or {}

        lip_ans = answers.get("lip_audio_conflict")
        neg_ans = answers.get("negation_flip_risk")
        route_ans = answers.get("routing_action")

        lip_noul = _clamp_unit(getattr(lip_ans, "noul", 0.5))
        lip_conf = _clamp_unit(getattr(lip_ans, "confidence", lip_noul))
        neg_noul = _clamp_unit(getattr(neg_ans, "noul", 0.5))
        neg_conf = _clamp_unit(getattr(neg_ans, "confidence", neg_noul))

        raw_choice = str(getattr(route_ans, "choice", "confirm_3_cards"))
        routing_choice = raw_choice if raw_choice in VALID_ROUTING_CHOICES else "confirm_3_cards"
        routing_conf = _clamp_unit(getattr(route_ans, "confidence", 0.5))
        raw_probs = getattr(route_ans, "probabilities", None) or {
            "confirm_3_cards": 1.0 if routing_choice == "confirm_3_cards" else 0.0,
            "highlight_negation_guard": 1.0 if routing_choice == "highlight_negation_guard" else 0.0,
            "binary_yes_no_first": 1.0 if routing_choice == "binary_yes_no_first" else 0.0,
        }
        routing_probs = {str(k): _clamp_unit(v) for k, v in raw_probs.items()}

        cand_token, _ = mint_candidate_set_token(
            secret=self.settings.confirmation_hmac_secret,
            session_nonce=session_nonce,
            candidates=candidates,
            binary_repair_question=binary_repair_question,
            ttl_seconds=self.settings.confirmation_ttl_seconds,
        )
        elapsed_ms = int((time.monotonic() - t0) * 1000)
        return AnalysisResult(
            session_nonce=session_nonce,
            source="live_gemini_api",
            model_used=actual_gen_model,
            decision_model_used=self.settings.decision_model,
            candidates=candidates,
            viseme_rationale=viseme_rationale,
            binary_repair_question=binary_repair_question,
            decision_gate=DecisionGateResult(
                lip_audio_conflict=NoulGateScore(noul=lip_noul, confidence=lip_conf),
                negation_flip_risk=NoulGateScore(noul=neg_noul, confidence=neg_conf),
                routing_action=RoutingActionScore(
                    choice=routing_choice,
                    confidence=routing_conf,
                    probabilities=routing_probs,
                ),
                auto_voice_allowed=False,
            ),
            candidate_set_token=cand_token,
            latency_ms=elapsed_ms,
            live_audio_baseline_transcript=live_audio_baseline_transcript,
        )

    def synthesize_confirmed_voice(self, req: VoiceConfirmedRequest) -> VoiceConfirmedResponse:
        """Synthesize confirmed text via gemini-3.8-flash-lite-tts (`store=False`, SynthID intact)."""
        t0 = time.monotonic()

        if self._client is None:
            wav_b64 = synthesize_speech_like_wav_b64(
                seed_key=f"tts:{req.confirmed_text}",
                duration_ms=900,
                f0_hz=152.0,
                formants_hz=(540.0, 1750.0, 2500.0),
                bilabial_windows_ms=[(260, 340)],
                noise_level=0.005,
            )
            elapsed_ms = int((time.monotonic() - t0) * 1000)
            return VoiceConfirmedResponse(
                audio_wav_b64=wav_b64,
                mime_type="audio/wav",
                model_used="synthetic-tone-fallback",
                source="deterministic_fallback",
                provenance_label="Offline synthetic tone preview (no Gemini TTS called)",
                confirmed_text=req.confirmed_text,
                latency_ms=elapsed_ms,
            )

        tts_interaction, actual_tts_model = self._create_interaction_with_free_tier_fallback(
            self.settings.tts_model,
            ("gemini-3.8-flash-tts",),
            store=False,
            input=[
                {
                    "type": "text",
                    "text": req.confirmed_text,
                    "annotations": [
                        {
                            "type": "speech_metadata",
                            "style": "calm and clear everyday speech",
                        }
                    ],
                }
            ],
            response_format={"type": "audio", "mime_type": "audio/wav"},
            generation_config={"speech_config": [{"voice": req.voice}]},
        )
        audio_b64, mime_type = _extract_interaction_audio(tts_interaction)
        elapsed_ms = int((time.monotonic() - t0) * 1000)
        return VoiceConfirmedResponse(
            audio_wav_b64=audio_b64,
            mime_type=mime_type,
            model_used=actual_tts_model,
            source="live_gemini_tts",
            provenance_label=(
                "AI-voiced via Gemini (SynthID watermark preserved) · Speaker-confirmed"
            ),
            confirmed_text=req.confirmed_text,
            latency_ms=elapsed_ms,
        )

    def create_live_session(
        self,
        req: LiveSessionRequest,
        *,
        verified_question: str,
        verified_candidates: list[str],
    ) -> LiveSessionResponse:
        """Mint an ephemeral WebRTC auth_token for gemini-live-1 (`store=False`) from verified server data."""
        if self._client is None:
            return LiveSessionResponse(
                live_available=False,
                api_version="v1beta",
                reason=(
                    "Live gemini-live-1 session unavailable without server GEMINI_API_KEY; "
                    "using instant Gemini Helium + Decision-2 binary repair."
                ),
                live_quota_remaining_today=self.quota_guard.remaining_today(),
                fallback_endpoint="/api/repair-turn",
            )

        allowed, limit_reason, remaining = self.quota_guard.try_acquire()
        if not allowed:
            return LiveSessionResponse(
                live_available=False,
                api_version="v1beta",
                reason=limit_reason,
                live_quota_remaining_today=remaining,
                fallback_endpoint="/api/repair-turn",
            )

        candidates_block = "\n".join(f"- {c}" for c in verified_candidates) or "- (none)"
        instruction = (
            f"{SYSTEM_PROMPT_LIVE_REPAIR}\n"
            f"Binary question to ask: {verified_question}\n"
            f"Prior candidates:\n{candidates_block}"
        )

        try:
            interaction = self._with_retry(
                lambda: self._client.interactions.create(
                    model=self.settings.live_model,
                    store=False,
                    system_instruction=instruction,
                    generation_config={
                        "thinking_level": "minimal",
                        "speech_config": [{"voice": "Fola", "language": "en-US"}],
                    },
                    api_version=self.settings.api_version,
                )
            )
            token_obj = self._with_retry(
                lambda: self._client.interactions.auth_tokens.create(
                    interaction.id,
                    api_version=self.settings.api_version,
                )
            )
            auth_token = getattr(token_obj, "auth_token", None)
            if not auth_token:
                raise RuntimeError("Empty auth_token returned by Gemini Live Interactions.")
            return LiveSessionResponse(
                live_available=True,
                interaction_id=str(interaction.id),
                auth_token=str(auth_token),
                model_used=self.settings.live_model,
                api_version="v1beta",
                live_quota_remaining_today=remaining,
                fallback_endpoint="/api/repair-turn",
            )
        except Exception as exc:
            reason = (
                "Daily Free-Tier gemini-live-1 session budget or upstream rate limit reached; "
                "using instant Gemini Helium + Decision-2 binary repair."
                if _is_retryable_error(exc)
                else f"Live WebRTC repair temporarily unavailable ({type(exc).__name__}); using instant binary repair."
            )
            return LiveSessionResponse(
                live_available=False,
                api_version="v1beta",
                reason=reason,
                live_quota_remaining_today=self.quota_guard.remaining_today(),
                fallback_endpoint="/api/repair-turn",
            )

    def repair_turn(self, req: RepairTurnRequest) -> RepairTurnResponse:
        """Resolve a 1-turn binary yes/no repair answer via gemini-helium (`store=False`)."""
        prior = [c.strip() for c in req.prior_candidates if c.strip()]
        fallback_yes = [
            prior[0] if len(prior) >= 1 else "Don't move my chair right now.",
            prior[1] if len(prior) >= 2 else "Please wait a moment first.",
            "Yes, please keep it just like that.",
        ]
        fallback_no = [
            prior[1] if len(prior) >= 2 else "No, I meant something different.",
            prior[2] if len(prior) >= 3 else "Let's try a different option.",
            "Wait, let me say that another way.",
        ]
        fallback_texts = fallback_yes if req.yes_no_answer == "yes" else fallback_no

        if self._client is None:
            candidates = _normalize_three_candidates(
                [
                    {
                        "id": "rep_1",
                        "rank": 1,
                        "text": fallback_texts[0],
                        "viseme_match_note": f"Narrowed after speaker answered '{req.yes_no_answer}'.",
                    },
                    {
                        "id": "rep_2",
                        "rank": 2,
                        "text": fallback_texts[1],
                        "viseme_match_note": f"Secondary narrowed option for '{req.yes_no_answer}'.",
                    },
                    {
                        "id": "rep_3",
                        "rank": 3,
                        "text": fallback_texts[2],
                        "viseme_match_note": "Safe clarifying fallback still requiring confirmation.",
                    },
                ],
                prefix="rep",
                fallback_texts=fallback_texts,
            )
            followup = "Is option 1 the exact message you want me to voice?"
            cand_token, _ = mint_candidate_set_token(
                secret=self.settings.confirmation_hmac_secret,
                session_nonce=req.session_nonce,
                candidates=candidates,
                binary_repair_question=followup,
                ttl_seconds=self.settings.confirmation_ttl_seconds,
            )
            return RepairTurnResponse(
                session_nonce=req.session_nonce,
                candidates=candidates,
                followup_yes_no_question=followup,
                model_used="deterministic-fallback",
                candidate_set_token=cand_token,
            )

        prompt_payload = {
            "binary_repair_question": req.binary_repair_question,
            "yes_no_answer": req.yes_no_answer,
            "prior_candidates": prior,
            "extra_hint": req.extra_hint,
        }
        interaction, actual_repair_model = self._create_interaction_with_free_tier_fallback(
            self.settings.gemini_model,
            ("gemini-3.5-flash-lite", "gemini-4-hydrogen"),
            store=False,
            system_instruction=SYSTEM_PROMPT_REPAIR_TURN,
            input=[
                {
                    "type": "text",
                    "text": (
                        "Refine the speaker's 3 everyday candidate phrases based on their "
                        "binary yes/no answer. Return JSON matching the schema.\n"
                        f"{json.dumps(prompt_payload)}"
                    ),
                }
            ],
            generation_config={"thinking_level": "minimal"},
            response_format={
                "type": "text",
                "mime_type": "application/json",
                "schema": REPAIR_TURN_JSON_SCHEMA,
            },
        )
        parsed = _parse_json_payload(_extract_interaction_text(interaction))
        candidates = _normalize_three_candidates(
            parsed.get("candidates"),
            prefix="rep",
            fallback_texts=fallback_texts,
        )
        followup = str(
            parsed.get("followup_yes_no_question")
            or f"Is '{candidates[0].text}' the exact phrase you want voiced?"
        ).strip()
        cand_token, _ = mint_candidate_set_token(
            secret=self.settings.confirmation_hmac_secret,
            session_nonce=req.session_nonce,
            candidates=candidates,
            binary_repair_question=followup,
            ttl_seconds=self.settings.confirmation_ttl_seconds,
        )
        return RepairTurnResponse(
            session_nonce=req.session_nonce,
            candidates=candidates,
            followup_yes_no_question=followup,
            model_used=actual_repair_model,
            candidate_set_token=cand_token,
        )
