# Shared Full-Stack & Evaluation Contract — `Say It My Way`

All `/swarm` workers (`backend-builder`, `frontend-builder`, `eval-builder`) MUST adhere strictly to these types, endpoints, and directory ownership boundaries so branches merge cleanly with zero conflicts.

## 1. Directory Ownership (Strict Zero-Overlap)

- **Root shared files (Coordinator only — workers do NOT edit):**
  - `SPEC.md`, `DESIGN.md`, `.gitignore`, `.env.example`, `THIRD_PARTY_NOTICES.md`, `contracts/api_contract.md`, `docs/**`
- **`backend-builder` owns exclusively:**
  - `backend/**`
  - `tests/backend/**`
  - `pyproject.toml`, `Dockerfile`
- **`frontend-builder` owns exclusively:**
  - `frontend/**` (including `frontend/package.json`, `frontend/src/**`, `frontend/public/**`, `frontend/tests/**`)
- **`eval-builder` owns exclusively:**
  - `eval/**` (excluding gitignored `eval/cache/` and `eval/raw/`)
  - `tests/eval/**`

---

## 2. Backend HTTP API Contract (`http://127.0.0.1:8000` in dev; Vite proxies `/api` -> `http://127.0.0.1:8000`)

### 2.1 `GET /api/health`
Response `200 OK`:
```json
{
  "status": "ok",
  "api_version": "v1beta",
  "gemini_key_configured": true,
  "models": {
    "multimodal_candidates": "gemini-helium",
    "decision_gate": "gemini-decision-2",
    "live_repair": "gemini-live-1",
    "confirmed_tts": "gemini-3.8-flash-lite-tts"
  },
  "store_policy": false,
  "live_quota_remaining_today": 18
}
```

### 2.2 `GET /api/scenarios`
Returns the 5 Click-1 Mute-Safe Sandbox scenarios (4 everyday adult 18+ disambiguation cases + 1 `"A case our system got wrong"` `/p, b, m/` intra-viseme honesty limit case). Each scenario includes:
```json
{
  "scenarios": [
    {
      "id": "chair_heel_negation",
      "title": "Chair & heel discomfort",
      "is_honesty_limit_case": false,
      "context_note": "Adult speaker at home with quiet speech and background room noise",
      "intended_meaning": "Don't move my chair, my heel hurts.",
      "audio_only_baseline": {
        "transcript": "Move my chair.",
        "failure_mode": "Weak nasal negation ('don't') dropped under noise -> polarity inverted into opposite action."
      },
      "duration_ms": 2400,
      "bilabial_window_ms": [420, 560],
      "kinematics": {
        "fps": 30,
        "frame_count": 72,
        "bilabial_closure_count": 3,
        "longest_bilabial_seal_ms": 140,
        "mouth_close_peak": 0.81,
        "mouth_pucker_peak": 0.24,
        "jaw_open_peak": 0.46,
        "head_shake_detected": true,
        "head_nod_detected": false,
        "frames": [
          {
            "t_ms": 0,
            "mouth_close": 0.12,
            "mouth_pucker": 0.08,
            "jaw_open": 0.18,
            "lip_aperture": 0.16,
            "lip_spread": 0.44,
            "head_yaw_deg": -2.0,
            "head_pitch_deg": 0.5
          }
        ]
      },
      "sample_audio_wav_b64": "<real 16kHz mono PCM WAV base64>",
      "mouth_strip_jpeg_b64": "<real privacy-cropped 6-frame mouth-ROI JPEG base64>",
      "media_attribution": "Real RGB capture: CREMA-D (Cao et al., 2014, ODbL v1.0)",
      "precomputed_analysis": {
        "session_nonce": "demo_dont_forget_jacket_negation",
        "source": "recorded_real_capture",
        "model_used": "gemini-3.5-flash-lite",
        "decision_model_used": "gemini-decision-2",
        "candidate_set_token": "<server-signed HMAC-SHA256 token>",
        "candidates": [
          {
            "id": "cand_1",
            "rank": 1,
            "text": "Don't move my chair, my heel hurts.",
            "viseme_match_note": "Head-shake negation + 140 ms bilabial seal on 'move' / 'my' + unrounded spread vowel on 'heel'."
          },
          {
            "id": "cand_2",
            "rank": 2,
            "text": "Don't move me yet, wait a minute.",
            "viseme_match_note": "Matches head-shake refusal and bilabial closure, alternative trailing phrase."
          },
          {
            "id": "cand_3",
            "rank": 3,
            "text": "Move my chair closer, please.",
            "viseme_match_note": "Acoustic match without negation; shown for speaker choice, blocked from auto-voicing."
          }
        ],
        "viseme_rationale": "30-FPS landmarks captured a 140 ms bilabial seal and lateral head-shake oscillation that contradict an affirmative 'Move my chair' command.",
        "binary_repair_question": "Are you asking us NOT to move your chair right now?",
        "decision_gate": {
          "lip_audio_conflict": { "noul": 0.91, "confidence": 0.91 },
          "negation_flip_risk": { "noul": 0.94, "confidence": 0.94 },
          "routing_action": {
            "choice": "highlight_negation_guard",
            "confidence": 0.88,
            "probabilities": {
              "confirm_3_cards": 0.09,
              "highlight_negation_guard": 0.88,
              "binary_yes_no_first": 0.03
            }
          },
          "auto_voice_allowed": false
        }
      }
    }
  ]
}
```
> Note: `auto_voice_allowed` is **ALWAYS `false`** across the entire system by design — `Say It My Way` never voices without an explicit speaker confirmation token.

### 2.3 `POST /api/analyze`
Accepts live mic + 30-FPS MediaPipe kinematics (or a Click-1 scenario's `sample_audio_wav_b64` + `kinematics` when the user clicks `"Run live Gemini API check"`):
Request JSON:
```json
{
  "audio_wav_b64": "<base64 audio/wav or audio/webm>",
  "audio_mime_type": "audio/wav",
  "mouth_strip_jpeg_b64": "<optional base64 image/jpeg 3-keyframe mouth ROI strip or null>",
  "kinematics": {
    "fps": 30,
    "frame_count": 72,
    "bilabial_closure_count": 3,
    "longest_bilabial_seal_ms": 140,
    "mouth_close_peak": 0.81,
    "mouth_pucker_peak": 0.24,
    "jaw_open_peak": 0.46,
    "head_shake_detected": true,
    "head_nod_detected": false
  },
  "audio_only_hint": null,
  "scenario_id": null,
  "include_audio_baseline": true
}
```
Response `200 OK`: Same shape as `precomputed_analysis` above (with `"source": "live_gemini_api"` when live key executes, `"latency_ms": <int>`, and optional `"live_audio_baseline_transcript"` from `gemini-transcribe-1`).

### 2.4 `POST /api/confirm`
Mints the cryptographic `HMAC-SHA256` speaker confirmation token when the speaker explicitly selects a candidate via tap, keyboard (`1`/`2`/`3`), or head-nod dwell (`600 ms`).
Request JSON:
```json
{
  "session_nonce": "abc123...",
  "candidate_id": "cand_1",
  "confirmed_text": "Don't move my chair, my heel hurts.",
  "confirmation_method": "tap",
  "candidate_set_token": "<token from /api/scenarios or /api/analyze>"
}
```
(`confirmation_method` enum: `"tap" | "keyboard" | "head_nod" | "binary_repair_confirm"`)
Response `200 OK`:
```json
{
  "confirmation_token": "<payload_b64url>.<hmac_sha256_hex>",
  "confirmed_text": "Don't move my chair, my heel hurts.",
  "issued_at": 1798765000,
  "expires_in_seconds": 300
}
```

### 2.5 `POST /api/voice-confirmed`
Cryptographically gated TTS synthesis via `models/gemini-3.8-flash-lite-tts` (`v1beta`, `store=False`).
- **MUST return `HTTP 403 Forbidden`** if `confirmation_token` is missing, malformed, expired (`> 300s`), or its `confirmed_text` / `session_nonce` does not match the HMAC signature!
Request JSON:
```json
{
  "session_nonce": "abc123...",
  "confirmed_text": "Don't move my chair, my heel hurts.",
  "confirmation_token": "<payload_b64url>.<hmac_sha256_hex>",
  "voice": "Kore"
}
```
Response `200 OK`:
```json
{
  "audio_wav_b64": "<unmodified base64 WAV from gemini-3.8-flash-lite-tts preserving SynthID>",
  "mime_type": "audio/wav",
  "model_used": "gemini-3.8-flash-lite-tts",
  "provenance_label": "AI-voiced via Gemini (SynthID watermark preserved) · Speaker-confirmed",
  "confirmed_text": "Don't move my chair, my heel hurts.",
  "latency_ms": 380
}
```

### 2.6 `POST /api/live-session` (Click-2 Opt-In Ephemeral WebRTC Token)
Reserved strictly for explicit Click-2 `"Start Live Voice Repair"` (`models/gemini-live-1`, `5 RPM / 20 RPD / 5 concurrent` Free Tier; default server budget guard `18 RPD`).
Request JSON:
```json
{
  "session_nonce": "abc123...",
  "binary_repair_question": "Are you asking us NOT to move your chair right now?",
  "prior_candidates": [
    "Don't move my chair, my heel hurts.",
    "Don't move me yet, wait a minute.",
    "Move my chair closer, please."
  ],
  "candidate_set_token": "<token from /api/scenarios or /api/analyze>"
}
```
Response `200 OK` (when quota available):
```json
{
  "live_available": true,
  "interaction_id": "interactions/...",
  "auth_token": "auth_tokens/...",
  "model_used": "gemini-live-1",
  "api_version": "v1beta",
  "live_quota_remaining_today": 17,
  "fallback_endpoint": "/api/repair-turn"
}
```
Response `200 OK` (when `20 RPD` cap reached or offline — graceful degradation, never crashes UI):
```json
{
  "live_available": false,
  "reason": "Daily Free-Tier gemini-live-1 session budget conserved; using instant Gemini Helium + Decision-2 binary repair.",
  "live_quota_remaining_today": 0,
  "fallback_endpoint": "/api/repair-turn"
}
```

### 2.7 `POST /api/repair-turn` (1-Turn Binary Yes/No Repair Resolution)
Resolves a `"None of these"` repair turn when the speaker answers `"yes"` or `"no"` (via button, head nod/shake, or short audio clip) using `gemini-helium` + `gemini-decision-2` (`10,000 RPD` FREE), returning narrow refined candidates that **still require `/api/confirm` before voicing**.
Request JSON:
```json
{
  "session_nonce": "abc123...",
  "binary_repair_question": "Are you asking us NOT to move your chair right now?",
  "yes_no_answer": "yes",
  "prior_candidates": [
    "Don't move my chair, my heel hurts.",
    "Don't move me yet, wait a minute.",
    "Move my chair closer, please."
  ],
  "extra_hint": null,
  "candidate_set_token": "<token from /api/scenarios or /api/analyze>"
}
```
Response `200 OK`:
```json
{
  "session_nonce": "abc123...",
  "candidates": [
    { "id": "rep_1", "rank": 1, "text": "Don't move my chair, my heel hurts.", "viseme_match_note": "Confirmed refusal to move chair." },
    { "id": "rep_2", "rank": 2, "text": "Don't move my chair right now.", "viseme_match_note": "Direct refusal to move chair." },
    { "id": "rep_3", "rank": 3, "text": "Please stop touching my chair.", "viseme_match_note": "Urgent chair refusal." }
  ],
  "followup_yes_no_question": "Does your heel hurt right now?",
  "model_used": "gemini-helium",
  "candidate_set_token": "<refreshed server-signed HMAC-SHA256 token>"
}
```

---

## 3. Offline Benchmark Output Contract (`eval/results/benchmark_summary.json` & `frontend/public/eval_summary.json`)

`eval-builder` writes `eval/results/benchmark_summary.json` (and `eval/results/ablation_report.md`), and the coordinator copies/syncs the summary JSON so the UI's `Offline benchmark` view displays real verified metrics (`real numbers or "—"`):
```json
{
  "generated_at": "2027-01-01T...",
  "citation_torgo": "Rudzicz, F., Namasivayam, A. K., & Wolff, T. (2012). The TORGO database of acoustic and articulatory speech from speakers with dysarthria. Language Resources and Evaluation, 46(4), 523-541.",
  "citation_cremad": "Cao, H., Cooper, D. G., Keutmann, M. K., Gur, R. C., Nenkova, A., & Verma, R. (2014). CREMA-D: Crowd-sourced Emotional Multimodal Actors Dataset (ODbL v1.0).",
  "protocol": {
    "speaker_overlap_pct": 0.0,
    "mic_deduplicated": true,
    "out_of_fold_calibration": true,
    "raw_patient_files_committed": 0,
    "utterance_count": 32,
    "speaker_count": 8
  },
  "arms": [
    {
      "arm_id": "arm1_asr_top1",
      "label": "Arm 1: Audio-only ASR top-1 baseline",
      "speaker_macro_wer": 0.412,
      "recall_at_3": 0.562,
      "negation_preservation_rate": 0.625,
      "unconfirmed_silent_overwrite_rate": 0.375,
      "oof_ece": null,
      "oof_brier": null,
      "latency_p50_ms": 210,
      "latency_p95_ms": 340
    }
  ],
  "intra_viseme_honesty_note": "Bilabial homophones (/p, b, m/, e.g. 'pat' vs 'bat' vs 'mat') share an identical lip seal at 30 FPS and require residual acoustic voicing or speaker confirmation."
}
```
*(Exact numbers above are schema examples only — `eval-builder` MUST populate `eval/results/benchmark_summary.json` exclusively from real executed code outputs, never hardcoded guesses!)*
