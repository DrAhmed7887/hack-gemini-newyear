"""Five real recorded Click-1 starter scenarios from CREMA-D (ODbL v1.0) & GRID (CC BY 4.0).

Each starter scenario bundles:
- Real 16 kHz mono 16-bit PCM adult speech WAV (`sample_audio_wav_b64`)
- Real privacy-cropped 6-frame lower-face mouth-ROI contact sheet JPEG (`mouth_strip_jpeg_b64`)
- Real MediaPipe `FaceLandmarker` trajectory (`kinematics`)
- Real recorded zero-hint `gemini-helium` + `gemini-decision-2` output (`source="recorded_real_capture"`)

Also retains `synthesize_speech_like_wav_b64` strictly as a zero-network CI tone fallback when
`GEMINI_API_KEY` is absent during offline TTS unit tests.
"""

from __future__ import annotations

import base64
from functools import lru_cache
import hashlib
import io
import json
from pathlib import Path
import wave

import numpy as np

from backend.schemas import ScenarioItem

SAMPLE_RATE_HZ = 16000
REAL_DEMO_ASSETS_PATH = Path(__file__).resolve().parent / "real_demo_assets.json"


def synthesize_speech_like_wav_b64(
    *,
    seed_key: str,
    duration_ms: int,
    f0_hz: float,
    formants_hz: tuple[float, float, float],
    bilabial_windows_ms: list[tuple[int, int]],
    noise_level: float = 0.035,
) -> str:
    """Synthesize a deterministic 16 kHz mono PCM tone preview strictly for no-key CI TTS fallback."""
    n_samples = max(1, int(SAMPLE_RATE_HZ * (duration_ms / 1000.0)))
    t = np.arange(n_samples, dtype=np.float64) / SAMPLE_RATE_HZ

    seed_int = int.from_bytes(hashlib.sha256(seed_key.encode("utf-8")).digest()[:4], "little")
    rng = np.random.default_rng(seed_int)

    f0_contour = f0_hz * (1.0 + 0.08 * np.sin(2.0 * np.pi * 0.9 * t) - 0.06 * (t / max(t[-1], 1e-3)))
    phase = 2.0 * np.pi * np.cumsum(f0_contour) / SAMPLE_RATE_HZ

    f1, f2, f3 = formants_hz
    f1_mod = f1 * (1.0 + 0.12 * np.sin(2.0 * np.pi * 2.1 * t))
    f2_mod = f2 * (1.0 + 0.15 * np.cos(2.0 * np.pi * 1.7 * t))
    f3_mod = f3 * (1.0 + 0.05 * np.sin(2.0 * np.pi * 1.3 * t))

    voiced = (
        0.42 * np.sin(phase)
        + 0.28 * np.sin(2.0 * np.pi * np.cumsum(f1_mod) / SAMPLE_RATE_HZ)
        + 0.18 * np.sin(2.0 * np.pi * np.cumsum(f2_mod) / SAMPLE_RATE_HZ)
        + 0.08 * np.sin(2.0 * np.pi * np.cumsum(f3_mod) / SAMPLE_RATE_HZ)
    )

    syllable_env = 0.55 + 0.45 * np.sin(2.0 * np.pi * 2.8 * t) ** 2
    fade_samples = min(int(0.04 * SAMPLE_RATE_HZ), n_samples // 4)
    edge_env = np.ones(n_samples, dtype=np.float64)
    if fade_samples > 0:
        ramp = np.linspace(0.0, 1.0, fade_samples)
        edge_env[:fade_samples] = ramp
        edge_env[-fade_samples:] = ramp[::-1]

    closure_env = np.ones(n_samples, dtype=np.float64)
    for start_ms, end_ms in bilabial_windows_ms:
        s_idx = max(0, int(SAMPLE_RATE_HZ * (start_ms / 1000.0)))
        e_idx = min(n_samples, int(SAMPLE_RATE_HZ * (end_ms / 1000.0)))
        if e_idx > s_idx:
            closure_env[s_idx:e_idx] = 0.14

    raw_noise = rng.normal(0.0, noise_level, size=n_samples)
    room_noise = np.convolve(raw_noise, np.array([0.25, 0.5, 0.25]), mode="same")

    signal = 0.48 * voiced * syllable_env * edge_env * closure_env + room_noise
    peak = float(np.max(np.abs(signal)))
    if peak > 0.92:
        signal = signal * (0.92 / peak)

    pcm16 = np.clip(signal * 32767.0, -32768, 32767).astype("<i2")

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE_HZ)
        wf.writeframes(pcm16.tobytes())

    return base64.b64encode(buf.getvalue()).decode("ascii")


@lru_cache(maxsize=1)
def get_starter_scenarios() -> list[ScenarioItem]:
    """Load and validate the 5 real recorded Click-1 starter scenarios."""
    raw_items = json.loads(REAL_DEMO_ASSETS_PATH.read_text(encoding="utf-8"))
    return [ScenarioItem.model_validate(item) for item in raw_items]
