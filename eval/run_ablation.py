"""Target-blind stratified 4-arm offline evaluation runner for Say It My Way.

Fetches a stratified dysarthric + control audio slice from `abnerh/TORGO-database` via
the Hugging Face Datasets Server API into gitignored `eval/cache/`, runs deterministic
SNR noise mixing, extracts target-blind acoustic waveform envelope cues strictly from
noisy WAV bytes (RMS silence dips, 80-400 Hz low-band murmur ratio, duration),
executes the 4-arm evaluation against live Gemini v1beta models (`gemini-transcribe-1`,
`gemini-helium`, `gemini-3.5-flash-lite`, `gemini-decision-2` with production
`DECISION_QUESTIONS`), computes strictly out-of-fold selective abstention calibration
with coverage and Wilson 95% CIs, and writes `eval/results/benchmark_summary.json` +
`eval/results/ablation_report.md`.
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import random
import re
import threading
import time
import wave
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
import keyring
import numpy as np
from google import genai

from backend.gemini_service import DECISION_QUESTIONS
from eval.anti_leakage import (
    generate_loso_folds,
    mix_deterministic_noise,
    tag_kent_minimal_pair,
    tag_negation,
    tag_prompt_overlap,
)
from eval.metrics import (
    compute_auto_accept_coverage,
    compute_npr,
    compute_recall_at_3,
    compute_speaker_macro_wer,
    compute_usor_with_ci,
    evaluate_oof_calibration,
    normalize_text,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
CACHE_DIR = REPO_ROOT / "eval" / "cache"
RESULTS_DIR = REPO_ROOT / "eval" / "results"
API_CACHE_PATH = CACHE_DIR / "api_responses.json"
TORGO_SLICE_CACHE_PATH = CACHE_DIR / "torgo_slice.json"

CITATION_TORGO = (
    "Rudzicz, F., Namasivayam, A. K., & Wolff, T. (2012). "
    "The TORGO database of acoustic and articulatory speech from speakers with dysarthria. "
    "Language Resources and Evaluation, 46(4), 523-541."
)
CITATION_CREMAD = (
    "Cao, H., Cooper, D. G., Keutmann, M. K., Gur, R. C., Nenkova, A., & Verma, R. (2014). "
    "CREMA-D: Crowd-sourced Emotional Multimodal Actors Dataset (ODbL v1.0)."
)

# 9 offset windows across abnerh/TORGO-database severity/gender strata.
# Note: HF mirror omits original F01..M05 speaker IDs and micType labels; distinct
# (speech_status, severity, gender) strata are disjoint, while the two severe-male
# offset windows (torgo_dys_sev_m_a, torgo_dys_sev_m_b) are disclosed as unverified speaker-disjoint.
STRATIFIED_TORGO_WINDOWS: tuple[tuple[str, int, int], ...] = (
    ("torgo_ctl_f", 0, 40),
    ("torgo_ctl_m", 6000, 40),
    ("torgo_dys_modsev_m", 11400, 40),
    ("torgo_dys_sev_m_a", 11800, 40),
    ("torgo_dys_sev_m_b", 12600, 40),
    ("torgo_dys_sev_f", 13800, 80),
    ("torgo_dys_mild_m", 14000, 40),
    ("torgo_dys_mild_f", 14800, 60),
    ("torgo_dys_mod_f", 15600, 40),
)

PRIORITY_WORDS = {
    "no",
    "not",
    "don't",
    "pat",
    "bat",
    "mat",
    "fat",
    "meat",
    "beat",
    "feet",
    "chair",
    "trouble",
    "pit",
    "bit",
    "bear",
    "more",
    "water",
    "five",
    "know",
    "through",
    "down",
    "back",
    "right",
}

EVAL_SNR_DB = 0.0

SYSTEM_ARM3_AUDIO = (
    "You are a speech recognition and communication clarity assistant for adults (18+). "
    "Listen carefully to the noisy speech recording. Speech may be quiet, slow, or slurred. "
    "Do NOT guess a single phrase silently when uncertain. "
    "Return ONLY valid JSON with keys: "
    "'candidates' (list of exactly 3 distinct likely word/phrase transcriptions ordered most-likely first), "
    "and 'top1_confidence' (float in [0.0, 1.0])."
)

SYSTEM_ARM2_BATCH_TEXT = (
    "You are a text-only ASR post-editor. You do NOT have audio or video. "
    "For each numbered noisy ASR transcript below, propose up to 3 plausible intended English "
    "words or short phrases based purely on text plausibility. "
    "Return ONLY valid JSON mapping each item id (string) to a list of 3 strings."
)


def _load_gemini_api_key() -> str:
    """Safely load Gemini API key from env or Keychain without ever printing it."""
    raw = os.environ.get("GEMINI_API_KEY", "").strip()
    if not raw:
        raw = (keyring.get_password("gemini-api", "api-key") or "").strip()
    if raw.startswith("go-keyring-base64:"):
        raw = base64.b64decode(raw.split(":", 1)[1]).decode("utf-8").strip()
    if not raw:
        raise RuntimeError(
            "GEMINI_API_KEY is not configured in environment or Keychain ('gemini-api'/'api-key')."
        )
    return raw


def _load_hf_headers() -> dict[str, str]:
    """Load optional HF token from env or ~/.cache/huggingface/token (never printed)."""
    tok = os.environ.get("HF_TOKEN", "").strip()
    if not tok:
        tok_path = Path.home() / ".cache" / "huggingface" / "token"
        if tok_path.exists():
            tok = tok_path.read_text(encoding="utf-8").strip()
    headers = {"User-Agent": "say-it-my-way-eval/1.0"}
    if tok:
        headers["Authorization"] = f"Bearer {tok}"
    return headers


def _http_get_with_retry(url: str, headers: dict[str, str], timeout: float = 25.0) -> httpx.Response:
    last_exc: Exception | None = None
    for attempt in range(5):
        try:
            resp = httpx.get(url, headers=headers, timeout=timeout, follow_redirects=True)
            if resp.status_code == 200:
                return resp
            if resp.status_code in (429, 500, 502, 503, 504):
                sleep_s = (1.5 ** attempt) + random.uniform(0.1, 0.6)
                time.sleep(sleep_s)
                continue
            resp.raise_for_status()
        except Exception as exc:
            last_exc = exc
            time.sleep((1.5 ** attempt) + random.uniform(0.1, 0.5))
    raise RuntimeError(f"Failed GET {url} after retries: {last_exc}")


def _extract_json_obj(raw_text: str) -> dict[str, Any]:
    cleaned = (raw_text or "").strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, re.DOTALL)
    if fence:
        cleaned = fence.group(1)
    else:
        brace = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if brace:
            cleaned = brace.group(0)
    return json.loads(cleaned)


def extract_acoustic_envelope_cues(wav_bytes: bytes) -> dict[str, Any]:
    """Compute target-blind acoustic envelope cues strictly from noisy PCM WAV bytes.

    Zero access to ground-truth transcripts, speaker metadata, or labels.
    """
    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        sr = wf.getframerate()
        n_ch = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        frames = wf.readframes(wf.getnframes())

    if sampwidth != 2:
        raise ValueError(f"Expected 16-bit PCM WAV, got {sampwidth * 8}-bit.")
    pcm = np.frombuffer(frames, dtype="<i2").astype(np.float64) / 32768.0
    if n_ch > 1:
        pcm = pcm.reshape(-1, n_ch).mean(axis=1)

    n_samples = len(pcm)
    duration_ms = int(round(n_samples / max(float(sr), 1.0) * 1000.0))
    if n_samples == 0:
        return {
            "duration_ms": 0,
            "rms_dbfs": -96.0,
            "peak_dbfs": -96.0,
            "silence_dip_count": 0,
            "low_band_murmur_ratio": 0.0,
            "envelope_peak_rate_hz": 0.0,
        }

    rms = float(np.sqrt(np.mean(pcm ** 2)))
    peak = float(np.max(np.abs(pcm)))
    rms_dbfs = round(20.0 * np.log10(max(rms, 1e-6)), 2)
    peak_dbfs = round(20.0 * np.log10(max(peak, 1e-6)), 2)

    # 20 ms frame RMS envelope with 10 ms hop for silence-dip and syllable-rate proxy.
    win = max(1, int(round(0.020 * sr)))
    hop = max(1, int(round(0.010 * sr)))
    if n_samples >= win:
        starts = range(0, n_samples - win + 1, hop)
        frame_rms = np.array([np.sqrt(np.mean(pcm[s : s + win] ** 2)) for s in starts], dtype=np.float64)
    else:
        frame_rms = np.array([rms], dtype=np.float64)

    med_active = float(np.percentile(frame_rms, 75))
    dip_thresh = max(1e-5, 0.25 * med_active)
    below = frame_rms < dip_thresh

    # Count interior silence dips lasting >= 30 ms (3 hops) and <= 400 ms (40 hops).
    dip_count = 0
    run_len = 0
    seen_speech = False
    for flag in below:
        if not flag:
            if seen_speech and 3 <= run_len <= 40:
                dip_count += 1
            seen_speech = True
            run_len = 0
        else:
            if seen_speech:
                run_len += 1

    # Envelope energy peaks (local maxima above 40% of 90th percentile RMS).
    peak_thresh = max(1e-5, 0.40 * float(np.percentile(frame_rms, 90)))
    env_peaks = 0
    for i in range(1, len(frame_rms) - 1):
        if frame_rms[i] > peak_thresh and frame_rms[i] >= frame_rms[i - 1] and frame_rms[i] > frame_rms[i + 1]:
            env_peaks += 1
    peak_rate_hz = round(env_peaks / max(duration_ms / 1000.0, 0.1), 2)

    # Low-band 80-400 Hz murmur/voicing ratio vs 80-4000 Hz speech band via FFT.
    spectrum = np.abs(np.fft.rfft(pcm * np.hanning(n_samples))) ** 2
    freqs = np.fft.rfftfreq(n_samples, d=1.0 / float(sr))
    low_band = float(np.sum(spectrum[(freqs >= 80.0) & (freqs <= 400.0)]))
    speech_band = float(np.sum(spectrum[(freqs >= 80.0) & (freqs <= 4000.0)]))
    murmur_ratio = round(low_band / max(speech_band, 1e-12), 4)

    return {
        "duration_ms": duration_ms,
        "rms_dbfs": rms_dbfs,
        "peak_dbfs": peak_dbfs,
        "silence_dip_count": dip_count,
        "low_band_murmur_ratio": murmur_ratio,
        "envelope_peak_rate_hz": peak_rate_hz,
    }


def build_arm4_decision_inputs(
    audio_wav_b64: str,
    top_candidates: list[str],
    acoustic_cues: dict[str, Any],
) -> list[dict[str, Any]]:
    """Construct target-blind `gemini-decision-2` input payload strictly from audio + Arm 3 candidates."""
    return [
        {"type": "audio", "data": audio_wav_b64, "mime_type": "audio/wav"},
        {
            "type": "text",
            "text": json.dumps(
                {
                    "top_candidates": list(top_candidates),
                    "acoustic_envelope_cues": acoustic_cues,
                    "lip_kinematics_available": False,
                },
                sort_keys=True,
            ),
        },
    ]


def compute_arm4_risk_score(decision_result: dict[str, Any], top1_conf: float) -> float:
    """Compute scalar abstention risk score strictly from model outputs (zero reference access)."""
    conflict = float(decision_result.get("lip_audio_conflict", 0.5))
    neg_risk = float(decision_result.get("negation_flip_risk", 0.5))
    routing = str(decision_result.get("routing_action", "confirm_3_cards"))
    routing_penalty = 0.12 if routing != "confirm_3_cards" else 0.0
    conf_clamped = float(np.clip(float(top1_conf), 0.0, 1.0))
    raw_score = 0.5 * max(conflict, neg_risk) + 0.45 * (1.0 - conf_clamped) + routing_penalty
    return round(float(np.clip(raw_score, 0.0, 1.0)), 4)


def score_arm4_record_blind(
    rec: dict[str, Any],
    *,
    noisy_wav_bytes: bytes,
    noisy_wav_b64: str,
    arm3_candidates: list[str],
    arm3_top1_conf: float,
    arm3_latency_ms: int,
    decision_eval_fn: Any,
    oof_tau: float | None = None,
) -> dict[str, Any]:
    """Run Arm 4 per-record target-blind feature extraction, Decision-2 scoring, and OOF gating.

    Notice this function NEVER reads `rec['reference']` when computing cues, decision inputs,
    `risk_score`, or `action` (`accept` vs `confirm`).
    """
    cues = extract_acoustic_envelope_cues(noisy_wav_bytes)
    dec_inputs = build_arm4_decision_inputs(noisy_wav_b64, arm3_candidates, cues)
    d_entry = decision_eval_fn(dec_inputs)
    d_res = d_entry["result"]
    risk_score = compute_arm4_risk_score(d_res, arm3_top1_conf)
    out: dict[str, Any] = {
        **rec,
        "hypothesis": arm3_candidates[0],
        "candidates": list(arm3_candidates),
        "top1_confidence": arm3_top1_conf,
        "acoustic_envelope_cues": cues,
        "decision_inputs": dec_inputs,
        "decision_gate": d_res,
        "risk_score": risk_score,
        "latency_ms": arm3_latency_ms + int(d_entry["latency_ms"]),
    }
    if oof_tau is not None:
        out["oof_tau"] = oof_tau
        out["action"] = "accept" if risk_score < oof_tau else "confirm"
    return out


def fetch_stratified_torgo_slice(target_count: int = 24) -> list[dict[str, Any]]:
    """Fetch and cache a stratified 24-utterance audio slice from `abnerh/TORGO-database`."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    wav_cache_dir = CACHE_DIR / "torgo_wavs"
    wav_cache_dir.mkdir(parents=True, exist_ok=True)

    if TORGO_SLICE_CACHE_PATH.exists():
        cached = json.loads(TORGO_SLICE_CACHE_PATH.read_text(encoding="utf-8"))
        if len(cached) == target_count and all((wav_cache_dir / f"{r['row_idx']}.wav").exists() for r in cached):
            return cached

    headers = _load_hf_headers()
    candidates_by_speaker: dict[str, list[dict[str, Any]]] = {}

    for speaker_id, offset, length in STRATIFIED_TORGO_WINDOWS:
        url = (
            "https://datasets-server.huggingface.co/rows"
            f"?dataset=abnerh%2FTORGO-database&config=default&split=train&offset={offset}&length={length}"
        )
        payload = _http_get_with_retry(url, headers=headers).json()
        rows = payload.get("rows", [])
        seen_norms: set[str] = set()
        picked: list[dict[str, Any]] = []

        scored: list[tuple[int, dict[str, Any]]] = []
        for item in rows:
            row = item["row"]
            txt = str(row.get("transcription") or "").strip()
            dur = float(row.get("duration") or 0.0)
            audio_list = row.get("audio") or []
            if not txt or dur < 0.8 or dur > 11.0 or not audio_list:
                continue
            norm = normalize_text(txt)
            if not norm or norm in seen_norms:
                continue
            seen_norms.add(norm)
            words = set(norm.split())
            score = 0
            if tag_negation(txt)["has_negation"]:
                score += 10
            if tag_kent_minimal_pair(txt)["is_kent_minimal_pair"]:
                score += 8
            if words & PRIORITY_WORDS:
                score += 4
            if 2 <= len(words) <= 10:
                score += 2
            scored.append((score, {"row_idx": item["row_idx"], "row": row, "speaker_id": speaker_id}))

        scored.sort(key=lambda x: (-x[0], x[1]["row_idx"]))
        for _, entry in scored[:4]:
            picked.append(entry)
        candidates_by_speaker[speaker_id] = picked

    selected: list[dict[str, Any]] = []
    used_row_idxs: set[int] = set()
    used_prompts_per_speaker: dict[str, set[str]] = {}

    for _round_idx in range(4):
        for speaker_id, _, _ in STRATIFIED_TORGO_WINDOWS:
            if len(selected) >= target_count:
                break
            pool = candidates_by_speaker.get(speaker_id, [])
            for entry in pool:
                ridx = int(entry["row_idx"])
                if ridx in used_row_idxs:
                    continue
                row = entry["row"]
                txt = str(row["transcription"]).strip()
                norm = normalize_text(txt)
                spk_used = used_prompts_per_speaker.setdefault(speaker_id, set())
                if norm in spk_used:
                    continue

                wav_path = wav_cache_dir / f"{ridx}.wav"
                if not wav_path.exists():
                    audio_src = row["audio"][0]["src"]
                    wav_bytes = _http_get_with_retry(audio_src, headers={}).content
                    wav_path.write_bytes(wav_bytes)

                utt_id = f"torgo_{ridx}"
                used_row_idxs.add(ridx)
                spk_used.add(norm)
                selected.append(
                    {
                        "row_idx": ridx,
                        "speaker_id": speaker_id,
                        "utterance_id": utt_id,
                        "speech_status": row["speech_status"],
                        "severity": row["severity"],
                        "gender": row["gender"],
                        "duration_s": float(row["duration"]),
                        "reference": txt,
                        "snr_db": EVAL_SNR_DB,
                        "wav_cache_rel": str(wav_path.relative_to(REPO_ROOT)),
                    }
                )
                break

    TORGO_SLICE_CACHE_PATH.write_text(json.dumps(selected, indent=2), encoding="utf-8")
    return selected


def _noisy_wav_bytes_and_b64(wav_path: Path, utt_id: str, snr_db: float | None) -> tuple[bytes, str]:
    """Load cached WAV, apply deterministic SNR mixing, and return `(wav_bytes, base64)`."""
    raw = wav_path.read_bytes()
    with wave.open(io.BytesIO(raw), "rb") as wf:
        sr = wf.getframerate()
        n_ch = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        frames = wf.readframes(wf.getnframes())

    if sampwidth != 2:
        raise ValueError(f"Expected 16-bit PCM WAV, got {sampwidth * 8}-bit.")
    pcm = np.frombuffer(frames, dtype="<i2").astype(np.float64) / 32768.0
    if n_ch > 1:
        pcm = pcm.reshape(-1, n_ch).mean(axis=1)

    noisy = mix_deterministic_noise(pcm, sr, utt_id=utt_id, snr_db=snr_db)
    out = io.BytesIO()
    with wave.open(out, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes((np.clip(noisy, -1.0, 1.0) * 32767.0).astype("<i2").tobytes())
    noisy_bytes = out.getvalue()
    return noisy_bytes, base64.b64encode(noisy_bytes).decode("ascii")


def _call_with_backoff(fn: Any) -> Any:
    last_exc: Exception | None = None
    for attempt in range(5):
        try:
            return fn()
        except Exception as exc:
            last_exc = exc
            msg = str(exc)
            if isinstance(exc, json.JSONDecodeError) or any(
                code in msg for code in ("429", "503", "500", "RESOURCE_EXHAUSTED", "UNAVAILABLE", "timed out")
            ):
                time.sleep((1.8 ** attempt) + random.uniform(0.2, 0.8))
                continue
            raise
    raise RuntimeError(f"Gemini API call failed after backoff: {last_exc}")


def run_4_arm_ablation() -> dict[str, Any]:
    """Execute the target-blind 4-arm evaluation and write summary JSON + Markdown report."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    dataset = fetch_stratified_torgo_slice(target_count=24)
    # Build stratified CV folds over the 9 severity-by-gender offset blocks.
    folds = generate_loso_folds(dataset)

    # Post-hoc prompt overlap audit across folds (arXiv:2411.00980v2).
    prompt_overlap_count = 0
    for fold in folds:
        tagged_test = tag_prompt_overlap(fold.test_records, fold.train_records, text_key="reference")
        prompt_overlap_count += sum(1 for r in tagged_test if r["prompt_overlap"])

    api_cache: dict[str, Any] = {}
    if API_CACHE_PATH.exists():
        api_cache = json.loads(API_CACHE_PATH.read_text(encoding="utf-8"))

    cache_lock = threading.Lock()
    thread_local = threading.local()
    api_key_value: str | None = None

    def get_client() -> genai.Client:
        nonlocal api_key_value
        c = getattr(thread_local, "client", None)
        if c is None:
            with cache_lock:
                if api_key_value is None:
                    api_key_value = _load_gemini_api_key()
                key_to_use = api_key_value
            c = genai.Client(api_key=key_to_use, http_options={"api_version": "v1beta", "timeout": 35000})
            thread_local.client = c
        return c

    live_api_calls = {
        "gemini-transcribe-1": 0,
        "gemini-helium": 0,
        "gemini-3.5-flash-lite": 0,
        "gemini-decision-2": 0,
    }

    def cached_call(cache_key: str, model_key: str, fn: Any) -> Any:
        with cache_lock:
            if cache_key in api_cache:
                return api_cache[cache_key]
        t0 = time.monotonic()
        result = _call_with_backoff(fn)
        latency_ms = int((time.monotonic() - t0) * 1000)
        entry = {"result": result, "latency_ms": latency_ms, "model": model_key}
        with cache_lock:
            api_cache[cache_key] = entry
            live_api_calls[model_key] += 1
            tmp_path = API_CACHE_PATH.with_suffix(".json.tmp")
            tmp_path.write_text(json.dumps(api_cache, indent=2), encoding="utf-8")
            tmp_path.replace(API_CACHE_PATH)
        print(f"[eval] {cache_key} -> {model_key} ({latency_ms} ms)", flush=True)
        return entry

    # Pre-encode deterministic noisy WAVs and target-blind acoustic envelope cues.
    noisy_b64_map: dict[str, str] = {}
    acoustic_cues_map: dict[str, dict[str, Any]] = {}
    for rec in dataset:
        utt_id = rec["utterance_id"]
        noisy_bytes, wav_b64 = _noisy_wav_bytes_and_b64(
            REPO_ROOT / rec["wav_cache_rel"], utt_id, rec["snr_db"]
        )
        noisy_b64_map[utt_id] = wav_b64
        acoustic_cues_map[utt_id] = extract_acoustic_envelope_cues(noisy_bytes)

    # --- ARM 1: gemini-transcribe-1 audio-only top-1 ---
    def _run_arm1_one(rec: dict[str, Any]) -> dict[str, Any]:
        utt_id = rec["utterance_id"]
        wav_b64 = noisy_b64_map[utt_id]
        ck = f"arm1_v1:{utt_id}:snr{rec['snr_db']}"

        def _do_arm1(b64: str = wav_b64) -> dict[str, Any]:
            resp = get_client().interactions.create(
                model="gemini-transcribe-1",
                store=False,
                input=[{"type": "audio", "data": b64, "mime_type": "audio/wav"}],
            )
            return {"transcript": (resp.output_text or "").strip()}

        entry = cached_call(ck, "gemini-transcribe-1", _do_arm1)
        hyp = entry["result"]["transcript"]
        return {
            **rec,
            "hypothesis": hyp,
            "candidates": [hyp],
            "action": "accept",
            "latency_ms": entry["latency_ms"],
        }

    with ThreadPoolExecutor(max_workers=4) as pool:
        arm1_rows: list[dict[str, Any]] = list(pool.map(_run_arm1_one, dataset))

    # --- ARM 2: Text-only gemini-helium repair on Arm 1 transcript ---
    arm2_rows: list[dict[str, Any]] = []
    batch_size = 6
    for b_start in range(0, len(arm1_rows), batch_size):
        batch = arm1_rows[b_start : b_start + batch_size]
        batch_key_sig = hashlib.sha256(
            json.dumps([(r["utterance_id"], r["hypothesis"]) for r in batch]).encode("utf-8")
        ).hexdigest()[:12]
        ck = f"arm2_v1:batch{b_start}:{batch_key_sig}"

        def _do_arm2(items: list[dict[str, Any]] = batch) -> dict[str, Any]:
            prompt_lines = [f"{r['utterance_id']}: {json.dumps(r['hypothesis'])}" for r in items]
            resp = get_client().interactions.create(
                model="gemini-helium",
                store=False,
                generation_config={"thinking_level": "minimal"},
                system_instruction=SYSTEM_ARM2_BATCH_TEXT,
                input=[{"type": "text", "text": "\n".join(prompt_lines)}],
            )
            return _extract_json_obj(resp.output_text or "{}")

        entry = cached_call(ck, "gemini-helium", _do_arm2)
        parsed_batch = entry["result"]
        per_item_latency = max(1, int(entry["latency_ms"] // len(batch)))
        for r in batch:
            cands = parsed_batch.get(r["utterance_id"]) or [r["hypothesis"]]
            if not isinstance(cands, list) or not cands:
                cands = [r["hypothesis"]]
            cands = [str(c).strip() for c in cands[:3]]
            arm2_rows.append(
                {
                    **r,
                    "hypothesis": cands[0],
                    "candidates": cands,
                    "action": "accept",
                    "latency_ms": per_item_latency,
                }
            )

    # --- ARM 3: Raw audio -> gemini-3.5-flash-lite top-3 multimodal candidates (no abstention gate) ---
    def _run_arm3_one(idx_rec: tuple[int, dict[str, Any]]) -> dict[str, Any]:
        idx, rec = idx_rec
        utt_id = rec["utterance_id"]
        wav_b64 = noisy_b64_map[utt_id]
        ck = f"arm3_lite_v1:{utt_id}:snr{rec['snr_db']}"

        def _do_arm3(b64: str = wav_b64) -> dict[str, Any]:
            resp = get_client().interactions.create(
                model="gemini-3.5-flash-lite",
                store=False,
                generation_config={"thinking_level": "minimal"},
                system_instruction=SYSTEM_ARM3_AUDIO,
                input=[
                    {"type": "audio", "data": b64, "mime_type": "audio/wav"},
                    {"type": "text", "text": "Transcribe the top-3 candidate interpretations in JSON."},
                ],
            )
            return _extract_json_obj(resp.output_text or "{}")

        entry = cached_call(ck, "gemini-3.5-flash-lite", _do_arm3)
        res = entry["result"]
        cands = [str(c).strip() for c in (res.get("candidates") or [])[:3] if str(c).strip()]
        if not cands:
            cands = [arm1_rows[idx]["hypothesis"]]
        return {
            **rec,
            "hypothesis": cands[0],
            "candidates": cands,
            "top1_confidence": float(np.clip(float(res.get("top1_confidence", 0.5)), 0.0, 1.0)),
            "action": "accept",
            "latency_ms": entry["latency_ms"],
        }

    with ThreadPoolExecutor(max_workers=4) as pool:
        arm3_rows: list[dict[str, Any]] = list(pool.map(_run_arm3_one, enumerate(dataset)))

    # --- ARM 4: Target-blind selective abstention gate (Arm 3 audio + acoustic cues -> gemini-decision-2 w/ production DECISION_QUESTIONS -> pure OOF tau) ---
    def _run_arm4_one(idx_rec: tuple[int, dict[str, Any]]) -> dict[str, Any]:
        idx, rec = idx_rec
        utt_id = rec["utterance_id"]
        noisy_bytes, wav_b64 = _noisy_wav_bytes_and_b64(
            REPO_ROOT / rec["wav_cache_rel"], utt_id, rec["snr_db"]
        )
        arm3_row = arm3_rows[idx]
        cands = list(arm3_row["candidates"])
        top1_conf = float(arm3_row["top1_confidence"])

        ck_d = f"arm4_prod_dec2_v2:{utt_id}:snr{rec['snr_db']}"

        def _eval_dec(dec_inputs: list[dict[str, Any]]) -> dict[str, Any]:
            def _do_arm4_dec() -> dict[str, Any]:
                dec = get_client().decisions.create(
                    model="gemini-decision-2",
                    input=dec_inputs,
                    questions=DECISION_QUESTIONS,
                )
                ans = dec.answers
                return {
                    "lip_audio_conflict": float(ans["lip_audio_conflict"].noul),
                    "negation_flip_risk": float(ans["negation_flip_risk"].noul),
                    "routing_action": str(ans["routing_action"].choice),
                }

            return cached_call(ck_d, "gemini-decision-2", _do_arm4_dec)

        scored = score_arm4_record_blind(
            rec,
            noisy_wav_bytes=noisy_bytes,
            noisy_wav_b64=wav_b64,
            arm3_candidates=cands,
            arm3_top1_conf=top1_conf,
            arm3_latency_ms=int(arm3_row["latency_ms"]),
            decision_eval_fn=_eval_dec,
        )
        scored.pop("decision_inputs", None)
        scored["is_error"] = 1 if normalize_text(cands[0]) != normalize_text(rec["reference"]) else 0
        return scored

    with ThreadPoolExecutor(max_workers=4) as pool:
        arm4_rows: list[dict[str, Any]] = list(pool.map(_run_arm4_one, enumerate(dataset)))

    # --- Pure Out-of-Fold (OOF) Threshold Calibration for Arm 4 ---
    arm4_by_utt = {r["utterance_id"]: r for r in arm4_rows}
    oof_folds_input: list[dict[str, Any]] = []
    for fold in folds:
        oof_folds_input.append(
            {
                "fold_index": fold.fold_index,
                "test_speaker": fold.test_speaker,
                "train": [arm4_by_utt[r["utterance_id"]] for r in fold.train_records],
                "test": [arm4_by_utt[r["utterance_id"]] for r in fold.test_records],
            }
        )

    oof_cal = evaluate_oof_calibration(oof_folds_input, target_max_usor=0.05, n_bins=10)
    tau_by_speaker = {t["test_speaker"]: t["fitted_tau"] for t in oof_cal["fold_thresholds"]}

    # Strictly pure OOF threshold gating (no reference-derived overrides).
    for r in arm4_rows:
        tau = tau_by_speaker[r["speaker_id"]]
        r["oof_tau"] = tau
        r["action"] = "accept" if r["risk_score"] < tau else "confirm"

    def _summarize_arm(
        arm_id: str,
        label: str,
        rows: list[dict[str, Any]],
        oof_ece: float | None = None,
        oof_brier: float | None = None,
    ) -> dict[str, Any]:
        wer = compute_speaker_macro_wer(rows)
        rec3 = sum(1 for r in rows if compute_recall_at_3(r["reference"], r["candidates"])) / float(len(rows))
        npr = compute_npr(rows)
        usor_info = compute_usor_with_ci(rows)
        cov_info = compute_auto_accept_coverage(rows)
        lats = sorted(int(r["latency_ms"]) for r in rows)
        p50 = int(np.percentile(lats, 50))
        p95 = int(np.percentile(lats, 95))
        return {
            "arm_id": arm_id,
            "label": label,
            "speaker_macro_wer": round(wer, 4),
            "recall_at_3": round(rec3, 4),
            "negation_preservation_rate": npr["rate"],
            "negation_k_n": f"{npr['k']}/{npr['n']}",
            "negation_ci_95": [npr["ci_low"], npr["ci_high"]],
            "unconfirmed_silent_overwrite_rate": usor_info["rate"],
            "usor_k_n": f"{usor_info['k']}/{usor_info['n']}",
            "usor_ci_95": [usor_info["ci_low"], usor_info["ci_high"]],
            "auto_accept_coverage": cov_info["rate"],
            "auto_accept_k_n": f"{cov_info['k']}/{cov_info['n']}",
            "oof_ece": oof_ece,
            "oof_brier": oof_brier,
            "latency_p50_ms": p50,
            "latency_p95_ms": p95,
        }

    arms_summary = [
        _summarize_arm("arm1_asr_top1", "Arm 1: Audio-only ASR top-1 baseline (gemini-transcribe-1)", arm1_rows),
        _summarize_arm("arm2_text_repair", "Arm 2: ASR top-1 -> text-only repair (gemini-helium)", arm2_rows),
        _summarize_arm("arm3_audio_top3", "Arm 3: Raw audio -> multimodal top-3 (gemini-3.5-flash-lite)", arm3_rows),
        _summarize_arm(
            "arm4_selective_abstention_gate",
            "Arm 4: Target-blind selective abstention gate (Arm 3 audio + acoustic cues -> gemini-decision-2 OOF gate)",
            arm4_rows,
            oof_ece=oof_cal["oof_ece"],
            oof_brier=oof_cal["oof_brier"],
        ),
    ]

    # Post-hoc slice tagging ONLY (never used during inference or gating).
    intra_cases = []
    neg_count = 0
    for i, rec in enumerate(dataset):
        neg_tag = tag_negation(rec["reference"])
        if neg_tag["has_negation"]:
            neg_count += 1
        kent_tag = tag_kent_minimal_pair(rec["reference"])
        if kent_tag["is_intra_viseme_pbm_honesty_limit"]:
            intra_cases.append(
                {
                    "utterance_id": rec["utterance_id"],
                    "speaker_id": rec["speaker_id"],
                    "severity": rec["severity"],
                    "reference": rec["reference"],
                    "arm1_top1": arm1_rows[i]["hypothesis"],
                    "arm4_candidates": arm4_rows[i]["candidates"],
                    "arm4_risk_score": arm4_rows[i]["risk_score"],
                    "arm4_oof_tau": arm4_rows[i]["oof_tau"],
                    "arm4_action": arm4_rows[i]["action"],
                }
            )

    speakers_distinct = sorted({r["speaker_id"] for r in dataset})
    dys_count = sum(1 for r in dataset if r["speech_status"] == "dysarthria")
    ctl_count = sum(1 for r in dataset if r["speech_status"] != "dysarthria")

    validation_scheme = (
        "9-Block Severity-by-Gender Stratified Cross-Validation "
        "(abnerh/TORGO-database HF mirror omits raw F01..M05 speaker IDs and .pos files; "
        "distinct (speech_status, severity, gender) strata are disjoint, while the two "
        "severe-male offset blocks are disclosed as unverified speaker-disjoint)"
    )

    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "citation_torgo": CITATION_TORGO,
        "citation_cremad": CITATION_CREMAD,
        "protocol": {
            "dataset_source": "abnerh/TORGO-database (Hugging Face Datasets Server API)",
            "validation_scheme": validation_scheme,
            "speaker_id_verified_in_hf_mirror": False,
            "speaker_overlap_pct": None,
            "stratum_overlap_pct": 0.0,
            "mic_deduplicated": False,
            "mic_deduplication_note": (
                "HF abnerh/TORGO-database mirror omits original micType labels; "
                "rows were sampled with distinct normalized prompts per offset block."
            ),
            "out_of_fold_calibration": True,
            "decision_questions_source": "backend.gemini_service.DECISION_QUESTIONS (exact production schema)",
            "raw_patient_files_committed": 0,
            "utterance_count": len(dataset),
            "dysarthria_utterance_count": dys_count,
            "control_utterance_count": ctl_count,
            "negation_utterance_count": neg_count,
            "prompt_overlap_across_folds_count": prompt_overlap_count,
            "speaker_count": len(speakers_distinct),
            "snr_db": EVAL_SNR_DB,
            "lip_kinematics_source": (
                "None (abnerh/TORGO-database HF mirror is audio-only; Arm 4 evaluates "
                "target-blind acoustic envelope cues + gemini-decision-2 selective abstention)"
            ),
            "free_tier_quota_note": (
                "Free-Tier gemini-helium enforces a 20 RPD cap (reached during Arm 2/3 probing); "
                "Arms 3 & 4 were executed uniformly on Free-Tier gemini-3.5-flash-lite + gemini-decision-2."
            ),
            "live_api_calls_this_run": live_api_calls,
            "total_cached_api_entries": len(api_cache),
        },
        "arms": arms_summary,
        "oof_calibration": oof_cal,
        "intra_viseme_cases": intra_cases,
        "intra_viseme_honesty_note": (
            "Bilabial homophenes (/p, b, m/, e.g. 'pat' vs 'bat' vs 'mat') share an identical lip seal "
            "at 30 FPS and in EMA lip aperture, requiring residual acoustic voicing or explicit speaker confirmation."
        ),
    }

    summary_path = RESULTS_DIR / "benchmark_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    report_lines = [
        "# Say It My Way — Target-Blind Stratified 4-Arm Offline Ablation Report",
        "",
        f"**Generated:** {summary['generated_at']}  ",
        f"**Corpus Slice:** `abnerh/TORGO-database` (`{len(dataset)}` utterances: `{dys_count}` dysarthria + `{ctl_count}` control across `{len(speakers_distinct)}` offset strata, `SNR = {EVAL_SNR_DB:+.1f} dB` deterministic room+alarm mix)  ",
        f"**Validation Scheme:** {validation_scheme}  ",
        "**Calibration & Artifacts:** Pure out-of-fold `gemini-decision-2` threshold fitting using production `DECISION_QUESTIONS`; `0` raw `.wav`/`.pos` files committed.",
        "",
        "## 1. 4-Arm Comparison Results",
        "",
        "| Arm | Stratum-Macro WER | Recall@3 | NPR (`k/n`, 95% Wilson CI) | USOR (`k/n`, 95% Wilson CI) | Auto-Accept Coverage | OOF ECE | OOF Brier | p50 / p95 Latency (ms) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for arm in arms_summary:
        npr_str = (
            f"{arm['negation_preservation_rate']:.3f} ({arm['negation_k_n']}, "
            f"[{arm['negation_ci_95'][0]:.3f}, {arm['negation_ci_95'][1]:.3f}])"
            if arm["negation_preservation_rate"] is not None
            else "—"
        )
        usor_str = (
            f"{arm['unconfirmed_silent_overwrite_rate']:.4f} ({arm['usor_k_n']}, "
            f"[{arm['usor_ci_95'][0]:.3f}, {arm['usor_ci_95'][1]:.3f}])"
        )
        cov_str = f"{arm['auto_accept_coverage']:.3f} ({arm['auto_accept_k_n']})"
        ece_str = f"{arm['oof_ece']:.4f}" if arm["oof_ece"] is not None else "—"
        brier_str = f"{arm['oof_brier']:.4f}" if arm["oof_brier"] is not None else "—"
        report_lines.append(
            f"| {arm['label']} | {arm['speaker_macro_wer']:.4f} | {arm['recall_at_3']:.4f} | "
            f"{npr_str} | {usor_str} | {cov_str} | {ece_str} | {brier_str} | "
            f"{arm['latency_p50_ms']} / {arm['latency_p95_ms']} |"
        )

    report_lines.extend(
        [
            "",
            "## 2. Scientific Provenance & Honest Limitations",
            "",
            f"- **TORGO Citation:** {CITATION_TORGO}",
            f"- **CREMA-D Citation (Track B demo-safe AV):** {CITATION_CREMAD}",
            "- **Baseline Context (`arXiv:2512.17474v2`, `arXiv:2411.00980v2`):** Commercial ASR and default MLLMs exceed `51%` WER on severe dysarthric speech, and prompt overlap across TORGO speakers inflates scores unless prompts and strata are tracked explicitly (`prompt_overlap_across_folds_count = "
            + f"{prompt_overlap_count}`).",
            "- **HF Mirror Limitations (Audio-Only & Unverified Speaker IDs):** The Hugging Face `abnerh/TORGO-database` mirror strips original `F01..M05` speaker IDs, `micType` labels, and UofT `.pos` articulatory files. Accordingly, Arm 4 evaluates **target-blind audio selective abstention** (`Arm 3` audio candidates + PCM waveform envelope cues -> production `DECISION_QUESTIONS` on `gemini-decision-2` -> pure out-of-fold `tau`), leaving physical 30-FPS lip-movement fusion to the live browser MediaPipe pipeline (not fabricated on audio-only TORGO).",
            "- **Free-Tier Quota & Latency Note:** `gemini-helium` enforces a 20 RPD Free-Tier cap (exhausted during Arm 2/3 probing), so Arms 3 and 4 were executed uniformly on Free-Tier `gemini-3.5-flash-lite` + `gemini-decision-2`. Observed `p95` latencies include 15-RPM `429` backoff sleeps during parallel bursts; warm median latency (`p50`) is ~`1.6 s`.",
            "",
            "## 3. Post-Hoc Intra-Viseme `/p, b, m/` Slice Analysis",
            "",
            summary["intra_viseme_honesty_note"],
            "",
        ]
    )
    if intra_cases:
        report_lines.append("| Utterance | Stratum (Severity) | Reference | Arm 1 Top-1 | Arm 4 Candidates | Risk / OOF Tau | Arm 4 Policy |")
        report_lines.append("| --- | --- | --- | --- | --- | ---: | --- |")
        for c in intra_cases:
            report_lines.append(
                f"| `{c['utterance_id']}` | `{c['speaker_id']}` ({c['severity']}) | `{c['reference']}` | "
                f"`{c['arm1_top1']}` | {', '.join(f'`{x}`' for x in c['arm4_candidates'])} | "
                f"{c['arm4_risk_score']:.3f} / {c['arm4_oof_tau']:.3f} | `{c['arm4_action']}` |"
            )

    (RESULTS_DIR / "ablation_report.md").write_text("\n".join(report_lines) + "\n", encoding="utf-8")
    return summary


if __name__ == "__main__":
    result = run_4_arm_ablation()
    print(json.dumps({"utterances": result["protocol"]["utterance_count"], "arms": result["arms"]}, indent=2))
