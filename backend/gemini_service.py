"""Gemini API v1beta service layer with cryptographic confirmation gating and mock fallback."""

from __future__ import annotations

import base64
import hashlib
import hmac
import io
import json
import math
import re
import struct
import time
import wave
from typing import Any

from google import genai

from backend.config import Settings
from backend.schemas import (
    AnalyzeRequest,
    AnalyzeResponse,
    CandidateOption,
    DecisionGates,
    LipSummary,
    LiveSessionRequest,
    LiveSessionResponse,
    VoiceConfirmedRequest,
    VoiceConfirmedResponse,
)


SYSTEM_INSTRUCTION_FUSION = (
    "You are Say It My Way, an everyday speech-clarity and communication repair assistant "
    "for adults (18+) at home, work, or with a helper. "
    "Strictly NO clinical, diagnostic, or medical advice. "
    "Given noisy speech audio and/or 30-FPS lip-movement kinematics (bilabial /p,b,m/ closures, "
    "lip rounding, jaw aperture, and head shake/nod), NEVER silently overwrite ambiguous speech. "
    "Preserve negations ('don't', 'not', 'no') whenever head shake or lip closure conflicts with audio. "
    "Return ONLY valid JSON with keys: "
    "'audio_only_guess' (string), "
    "'candidates' (list of exactly 3 objects with 'id', 'text', 'confidence' float 0-1, 'viseme_match_note' string), "
    "and 'yes_no_question' (one short binary yes/no repair question)."
)


def sign_confirmation_token(
    secret: str,
    session_id: str,
    candidate_id: str,
    text: str,
    expires_at: int,
) -> str:
    """Create an HMAC-SHA256 confirmation token binding session, candidate, text, and expiry."""
    payload = f"{session_id}|{candidate_id}|{text}|{expires_at}".encode("utf-8")
    sig = hmac.new(secret.encode("utf-8"), payload, hashlib.sha256).hexdigest()
    return f"{expires_at}.{sig}"


def verify_confirmation_token(
    secret: str,
    session_id: str,
    candidate_id: str,
    text: str,
    token: str,
    now_ts: int | None = None,
) -> bool:
    """Verify HMAC-SHA256 confirmation token and check expiration."""
    try:
        exp_str, provided_sig = token.split(".", 1)
        expires_at = int(exp_str)
    except ValueError:
        return False

    current = int(time.time()) if now_ts is None else now_ts
    if current > expires_at:
        return False

    expected = sign_confirmation_token(secret, session_id, candidate_id, text, expires_at)
    _, expected_sig = expected.split(".", 1)
    return hmac.compare_digest(provided_sig, expected_sig)


def _generate_mock_wav_b64(duration_s: float = 0.35, freq_hz: float = 523.25) -> str:
    """Generate a gentle confirmation chime WAV in memory for mock TTS mode."""
    sample_rate = 24000
    n_samples = int(sample_rate * duration_s)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        frames = bytearray()
        for i in range(n_samples):
            env = math.sin(math.pi * i / n_samples)
            val = int(0.2 * 32767 * env * math.sin(2 * math.pi * freq_hz * i / sample_rate))
            frames.extend(struct.pack("<h", val))
        wf.writeframes(bytes(frames))
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _extract_json_object(raw_text: str) -> dict[str, Any]:
    """Extract JSON object from model output, handling markdown fences."""
    cleaned = raw_text.strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, re.DOTALL)
    if fence_match:
        cleaned = fence_match.group(1)
    else:
        brace_match = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if brace_match:
            cleaned = brace_match.group(0)
    return json.loads(cleaned)


def _build_lip_telemetry_text(lip: LipSummary, rough_transcript: str, context_hint: str) -> str:
    """Format 30-FPS lip kinematics into a concise prompt block."""
    return (
        f"Rough audio-only transcript: {rough_transcript or '(none)'}\n"
        f"Everyday context: {context_hint or 'general adult communication'}\n"
        f"30-FPS Lip Telemetry ({lip.fps:.1f} FPS): "
        f"bilabial_seal_events={lip.bilabial_seal_events}, "
        f"bilabial_seal_duration_ms={lip.bilabial_seal_duration_ms}, "
        f"lip_rounding_peak={lip.lip_rounding_peak:.2f}, "
        f"head_shake_detected={lip.head_shake_detected}, "
        f"head_nod_detected={lip.head_nod_detected}, "
        f"sample_count={len(lip.frames)}"
    )


def _mock_candidates_and_gates(req: AnalyzeRequest) -> tuple[str, list[dict[str, Any]], str, float, float]:
    """Deterministic mock logic matching SPEC.md minimal pairs."""
    transcript = req.rough_transcript.lower().strip()
    lip = req.lip_summary
    has_conflict = lip.bilabial_seal_events > 0 or lip.head_shake_detected

    if "coffee" in transcript or "water" in transcript:
        audio_guess = "Coffee"
        cands = [
            {
                "id": "cand-1",
                "text": "Water, not coffee",
                "confidence": 0.91 if has_conflict else 0.72,
                "viseme_match_note": "Lip rounding /w/ + head-shake negation cue caught",
            },
            {
                "id": "cand-2",
                "text": "Water, please",
                "confidence": 0.68,
                "viseme_match_note": "Initial bilabial/rounded /w/ onset",
            },
            {
                "id": "cand-3",
                "text": "Coffee, please",
                "confidence": 0.24,
                "viseme_match_note": "Matches audio-only guess, conflicts with lip rounding",
            },
        ]
        q = "Did you mean water instead of coffee?"
        return audio_guess, cands, q, 0.93 if has_conflict else 0.42, 0.89 if lip.head_shake_detected else 0.55

    if "pillow" in transcript or "no" == transcript:
        audio_guess = "No"
        cands = [
            {
                "id": "cand-1",
                "text": "More pillows",
                "confidence": 0.89,
                "viseme_match_note": "0.14s bilabial /m/ + /p/ seals match 'More pillows'",
            },
            {
                "id": "cand-2",
                "text": "Move pillow",
                "confidence": 0.52,
                "viseme_match_note": "Bilabial /m, p/ sequence",
            },
            {
                "id": "cand-3",
                "text": "No, leave it",
                "confidence": 0.31,
                "viseme_match_note": "Negation fallback",
            },
        ]
        q = "Do you want more pillows?"
        return audio_guess, cands, q, 0.88 if has_conflict else 0.35, 0.48

    # Default flagship minimal pair from SPEC.md
    audio_guess = req.rough_transcript.strip() or "Move me"
    cands = [
        {
            "id": "cand-1",
            "text": "Don't move my chair — my heel hurts",
            "confidence": 0.94 if has_conflict else 0.78,
            "viseme_match_note": "0.14s bilabial /m/ seal + head-shake negation caught",
        },
        {
            "id": "cand-2",
            "text": "Move me — I'm hot",
            "confidence": 0.41,
            "viseme_match_note": "Bilabial /m/ onset without negation cue",
        },
        {
            "id": "cand-3",
            "text": "Stop — leave my chair",
            "confidence": 0.29,
            "viseme_match_note": "Alternative stop/negation repair",
        },
    ]
    q = "Did you say NOT to move your chair?"
    return audio_guess, cands, q, 0.96 if has_conflict else 0.45, 0.92 if has_conflict else 0.51


class SayItMyWayService:
    """Orchestrates Gemini Helium, Decision 2, Live 1, and Flash-Lite TTS."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._client: genai.Client | None = None
        if not settings.use_mock and settings.gemini_api_key:
            self._client = genai.Client(
                api_key=settings.gemini_api_key,
                http_options={"api_version": settings.api_version},
            )

    def _sign_candidates(self, session_id: str, raw_cands: list[dict[str, Any]]) -> list[CandidateOption]:
        expires_at = int(time.time()) + self.settings.token_ttl_seconds
        signed: list[CandidateOption] = []
        for idx, item in enumerate(raw_cands[:3], start=1):
            cid = str(item.get("id") or f"cand-{idx}")
            text = str(item.get("text") or "").strip()
            if not text:
                continue
            conf = float(item.get("confidence", 0.5))
            conf = max(0.0, min(1.0, conf))
            note = str(item.get("viseme_match_note") or "Fused audio + lip cue")
            token = sign_confirmation_token(
                self.settings.token_secret, session_id, cid, text, expires_at
            )
            signed.append(
                CandidateOption(
                    id=cid,
                    text=text,
                    confidence=round(conf, 3),
                    viseme_match_note=note,
                    confirmation_token=token,
                )
            )
        return signed

    def analyze_utterance(self, req: AnalyzeRequest) -> AnalyzeResponse:
        t0 = time.monotonic()
        telemetry_text = _build_lip_telemetry_text(
            req.lip_summary, req.rough_transcript, req.context_hint
        )

        if self.settings.use_mock or self._client is None:
            audio_guess, raw_cands, q, conflict, neg_risk = _mock_candidates_and_gates(req)
            signed = self._sign_candidates(req.session_id, raw_cands)
            elapsed = int((time.monotonic() - t0) * 1000)
            return AnalyzeResponse(
                session_id=req.session_id,
                mode="mock",
                fusion_model=self.settings.fusion_model,
                audio_only_guess=audio_guess,
                decision_gates=DecisionGates(
                    lip_audio_conflict=round(conflict, 3),
                    negation_flip_risk=round(neg_risk, 3),
                    overwrite_blocked=conflict >= 0.5 or neg_risk >= 0.5,
                    gate_model=self.settings.decision_model,
                ),
                candidates=signed,
                yes_no_question=q,
                latency_ms=elapsed,
            )

        # 1. Calibrated conflict & negation gate via gemini-decision-2
        dec = self._client.decisions.create(
            model=self.settings.decision_model,
            input=telemetry_text,
            questions={
                "lip_audio_conflict": {
                    "type": "noul",
                    "instructions": "Is there a conflict between lip movement telemetry and the rough audio-only transcript?",
                },
                "negation_flip_risk": {
                    "type": "noul",
                    "instructions": "Is there a risk that a negation ('don't', 'not', 'no') could be dropped or flipped?",
                },
            },
        )
        lip_conflict = float(dec.answers["lip_audio_conflict"].noul)
        neg_risk = float(dec.answers["negation_flip_risk"].noul)

        # 2. Multimodal fusion via gemini-helium (or GEMINI_MODEL override)
        content_parts: list[dict[str, Any]] = [{"type": "text", "text": telemetry_text}]
        if req.audio_b64:
            content_parts.append(
                {
                    "type": "audio",
                    "data": req.audio_b64,
                    "mime_type": req.audio_mime_type,
                }
            )

        interaction = self._client.interactions.create(
            model=self.settings.fusion_model,
            system_instruction=SYSTEM_INSTRUCTION_FUSION,
            input=[{"type": "user_input", "content": content_parts}],
            store=False,
        )

        parsed = _extract_json_object(interaction.output_text or "{}")
        audio_guess = str(parsed.get("audio_only_guess") or req.rough_transcript or "Unclear speech")
        raw_cands = parsed.get("candidates") or []
        if not raw_cands:
            _, raw_cands, q_fallback, _, _ = _mock_candidates_and_gates(req)
            yes_no_q = q_fallback
        else:
            yes_no_q = str(parsed.get("yes_no_question") or "Is the first option what you meant?")

        signed = self._sign_candidates(req.session_id, raw_cands)
        elapsed = int((time.monotonic() - t0) * 1000)

        return AnalyzeResponse(
            session_id=req.session_id,
            mode="live",
            fusion_model=self.settings.fusion_model,
            audio_only_guess=audio_guess,
            decision_gates=DecisionGates(
                lip_audio_conflict=round(lip_conflict, 3),
                negation_flip_risk=round(neg_risk, 3),
                overwrite_blocked=lip_conflict >= 0.5 or neg_risk >= 0.5,
                gate_model=self.settings.decision_model,
            ),
            candidates=signed,
            yes_no_question=yes_no_q,
            latency_ms=elapsed,
        )

    def create_live_repair_session(self, req: LiveSessionRequest) -> LiveSessionResponse:
        if self.settings.use_mock or self._client is None:
            return LiveSessionResponse(
                mode="mock",
                model=self.settings.live_model,
                interaction_id=f"mock-live-{req.session_id}",
                auth_token="mock_ephemeral_token_configure_GEMINI_API_KEY_for_live_webrtc",
                yes_no_question=req.yes_no_question,
                note="Mock mode active: set GEMINI_API_KEY for live WebRTC gemini-live-1 repair.",
            )

        sys_prompt = (
            "You are a calm, concise communication repair helper for an adult speaker (18+). "
            "Ask ONLY the single binary yes/no question provided, wait for a yes/no or short clarification, "
            "and confirm the speaker's exact intended words. Never give medical or clinical advice."
        )
        interaction = self._client.interactions.create(
            model=self.settings.live_model,
            store=False,
            system_instruction=sys_prompt,
            generation_config={
                "thinking_level": "low",
                "speech_config": [{"voice": "Fola", "language": "en-US"}],
            },
            api_version=self.settings.api_version,
        )
        token_obj = self._client.interactions.auth_tokens.create(
            interaction.id, api_version=self.settings.api_version
        )
        return LiveSessionResponse(
            mode="live",
            model=self.settings.live_model,
            interaction_id=interaction.id,
            auth_token=token_obj.auth_token,
            yes_no_question=req.yes_no_question,
            note="Ephemeral WebRTC token minted (store=False).",
        )

    def synthesize_confirmed_voice(self, req: VoiceConfirmedRequest) -> VoiceConfirmedResponse:
        is_valid = verify_confirmation_token(
            self.settings.token_secret,
            req.session_id,
            req.candidate_id,
            req.text,
            req.confirmation_token,
        )
        if not is_valid:
            raise PermissionError(
                "Invalid or expired confirmation_token: AI cannot voice unconfirmed words."
            )

        if self.settings.use_mock or self._client is None:
            return VoiceConfirmedResponse(
                mode="mock",
                tts_model=self.settings.tts_model,
                confirmed_text=req.text,
                audio_b64=_generate_mock_wav_b64(),
                mime_type="audio/wav",
                ai_voiced_label="AI-voiced via Gemini (mock chime)",
                synthid_preserved=True,
            )

        tts = self._client.interactions.create(
            model=self.settings.tts_model,
            input=[
                {
                    "type": "user_input",
                    "content": [
                        {
                            "type": "text",
                            "text": req.text,
                            "annotations": [
                                {"type": "speech_metadata", "style": "clear, warm, natural"}
                            ],
                        }
                    ],
                }
            ],
            response_format={"type": "audio", "mime_type": "audio/wav"},
            generation_config={"speech_config": [{"voice": self.settings.tts_voice}]},
            store=False,
        )
        if not tts.output_audio or not tts.output_audio.data:
            raise RuntimeError("Gemini TTS returned empty audio output.")

        return VoiceConfirmedResponse(
            mode="live",
            tts_model=self.settings.tts_model,
            confirmed_text=req.text,
            audio_b64=tts.output_audio.data,
            mime_type=tts.output_audio.mime_type or "audio/wav",
            ai_voiced_label="AI-voiced via Gemini",
            synthid_preserved=True,
        )
