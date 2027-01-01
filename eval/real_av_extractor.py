"""Real Audio-Visual Corpus Downloader & 30-FPS MediaPipe Feature Extractor (Track-B).

Downloads real, permissively licensed RGB speech video clips into gitignored
`eval/cache/track_b_av/` from:
1. CREMA-D (`Cao et al., IEEE TAC 2014`, DOI `10.1109/TAFFC.2014.2336244`;
   License: ODbL v1.0 / DbCL v1.0) — 4 disjoint adult actors (`1001..1004`) x 6
   everyday non-clinical sentences = 24 utterances.
2. GRID Audio-Visual Corpus (`Cooke et al., JASA 2006`, DOI `10.1121/1.2229005`;
   Zenodo Record `3625687`, License: CC BY 4.0) — 4 disjoint adult speakers
   (`s2..s5`) x 6 utterances (4 inter-viseme contrasts + 2 intra-viseme `/b, p, m/`
   bilabial homophone controls) = 24 utterances fetched via HTTP 206 Range requests.

For all 48 real clips across 8 verified speaker-disjoint IDs (`0.0%` speaker overlap),
extracts:
- Clean 16 kHz mono 16-bit PCM WAV via `ffmpeg`
- Deterministically degraded room-noise + muffled-consonant 16 kHz WAV (`snr_db=+0.5`,
  `cutoff_hz=1750.0`)
- Real per-frame MediaPipe `FaceLandmarker` kinematics (`KinematicsPayload`)
- Privacy-safe 6-frame chronological mouth-only ROI contact-sheet JPEG (`816x144`,
  strictly lower face below nose tip; zero eyes or upper face)
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import math
import random
import shutil
import struct
import subprocess
import time
import wave
import zlib
from pathlib import Path
from typing import Any, Sequence

import cv2
import httpx
import mediapipe as mp
import numpy as np
from PIL import Image, ImageDraw

from backend.kinematics import detect_bilabial_windows, summarize_frames
from backend.schemas import KinematicFrame, KinematicsPayload

REPO_ROOT = Path(__file__).resolve().parents[1]
CACHE_ROOT = REPO_ROOT / "eval" / "cache"
MODEL_TASK_PATH = CACHE_ROOT / "models" / "face_landmarker.task"
TRACK_B_CACHE_DIR = CACHE_ROOT / "track_b_av"
RAW_VIDEO_DIR = TRACK_B_CACHE_DIR / "raw_videos"
CLEAN_WAV_DIR = TRACK_B_CACHE_DIR / "clean_wav"
NOISY_WAV_DIR = TRACK_B_CACHE_DIR / "noisy_wav"
STRIPS_DIR = TRACK_B_CACHE_DIR / "mouth_strips"
MANIFEST_CACHE_PATH = TRACK_B_CACHE_DIR / "track_b_manifest.json"
GRID_CD_CACHE_PATH = TRACK_B_CACHE_DIR / "grid_central_dirs.json"

FACE_LANDMARKER_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)
CREMA_VIDEO_BASE_URL = (
    "https://media.githubusercontent.com/media/CheyneyComputerScience/"
    "CREMA-D/master/VideoFlash"
)
GRID_ZENODO_FILES_URL = "https://zenodo.org/api/records/3625687/files"

CITATION_CREMAD_FULL = (
    "Cao, H., Cooper, D. G., Keutmann, M. K., Gur, R. C., Nenkova, A., & Verma, R. (2014). "
    "CREMA-D: Crowd-sourced Emotional Multimodal Actors Dataset. "
    "IEEE Transactions on Affective Computing, 5(4), 377-390. License: ODbL v1.0 / DbCL v1.0."
)
CITATION_GRID_FULL = (
    "Cooke, M., Barker, J., Cunningham, S., & Shao, X. (2006). "
    "An audio-visual corpus for speech perception and automatic speech recognition. "
    "The Journal of the Acoustical Society of America, 120(5), 2421-2424. "
    "Zenodo Record 3625687. License: CC BY 4.0."
)

# 6 everyday non-clinical sentences from CREMA-D (excluding clinical-word sentence ITS).
CREMAD_SENTENCES: dict[str, str] = {
    "DFA": "Don't forget a jacket.",
    "WSI": "We'll stop in a couple of minutes.",
    "IOM": "I'm on my way to the meeting.",
    "MTI": "Maybe tomorrow it will be cold.",
    "IWL": "I would like a new alarm clock.",
    "TAI": "The airplane is almost full.",
}
CREMAD_ACTORS: tuple[str, ...] = ("1001", "1002", "1003", "1004")
GRID_SPEAKERS: tuple[str, ...] = ("s2", "s3", "s4", "s5")

# GRID deterministic 6-slot grammar (Cooke et al., 2006)
GRID_COMMANDS: dict[str, str] = {"b": "bin", "l": "lay", "p": "place", "s": "set"}
GRID_COLORS: dict[str, str] = {"b": "blue", "g": "green", "r": "red", "w": "white"}
GRID_PREPOSITIONS: dict[str, str] = {"a": "at", "b": "by", "i": "in", "w": "with"}
GRID_DIGITS: dict[str, str] = {
    "1": "one",
    "2": "two",
    "3": "three",
    "4": "four",
    "5": "five",
    "6": "six",
    "7": "seven",
    "8": "eight",
    "9": "nine",
    "z": "zero",
}
GRID_ADVERBS: dict[str, str] = {"a": "again", "n": "now", "p": "please", "s": "soon"}

TRACK_B_SNR_DB = 0.5
TRACK_B_LPF_CUTOFF_HZ = 1750.0


def decode_grid_code(code: str) -> str:
    """Deterministically decode a 6-character GRID utterance code into its transcript."""
    c = code.strip().lower()
    if len(c) != 6:
        raise ValueError(f"Expected 6-char GRID code, got '{code}'.")
    cmd = GRID_COMMANDS[c[0]]
    color = GRID_COLORS[c[1]]
    prep = GRID_PREPOSITIONS[c[2]]
    letter = c[3]
    if not ("a" <= letter <= "z") or letter == "w":
        raise ValueError(f"Invalid GRID letter slot '{letter}' in '{code}'.")
    digit = GRID_DIGITS[c[4]]
    adv = GRID_ADVERBS[c[5]]
    return f"{cmd} {color} {prep} {letter} {digit} {adv}"


def _http_get_bytes(
    url: str,
    *,
    headers: dict[str, str] | None = None,
    timeout: float = 35.0,
    expected_statuses: tuple[int, ...] = (200, 206),
) -> bytes:
    req_headers = {"User-Agent": "say-it-my-way-track-b-eval/1.0"}
    if headers:
        req_headers.update(headers)
    last_exc: Exception | None = None
    for attempt in range(5):
        try:
            resp = httpx.get(url, headers=req_headers, follow_redirects=True, timeout=timeout)
            if resp.status_code in expected_statuses:
                return resp.content
            if resp.status_code in (429, 500, 502, 503, 504):
                time.sleep((1.5**attempt) + random.uniform(0.1, 0.5))
                continue
            resp.raise_for_status()
        except Exception as exc:
            last_exc = exc
            time.sleep((1.5**attempt) + random.uniform(0.1, 0.5))
    raise RuntimeError(f"HTTP GET failed for {url}: {last_exc}")


def ensure_face_landmarker_model(model_path: Path = MODEL_TASK_PATH) -> Path:
    """Ensure the official MediaPipe `face_landmarker.task` bundle exists locally."""
    model_path.parent.mkdir(parents=True, exist_ok=True)
    if model_path.exists() and model_path.stat().st_size > 1_000_000:
        return model_path
    data = _http_get_bytes(FACE_LANDMARKER_URL, timeout=60.0, expected_statuses=(200,))
    model_path.write_bytes(data)
    return model_path


def fetch_grid_central_directory(speaker: str) -> dict[str, dict[str, Any]]:
    """Fetch and cache a GRID speaker's ZIP central directory via HTTP 206 Range (~80 KB)."""
    TRACK_B_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cached_all: dict[str, dict[str, dict[str, Any]]] = {}
    if GRID_CD_CACHE_PATH.exists():
        try:
            cached_all = json.loads(GRID_CD_CACHE_PATH.read_text(encoding="utf-8"))
        except Exception:
            cached_all = {}
    if speaker in cached_all and len(cached_all[speaker]) >= 900:
        return cached_all[speaker]

    url = f"{GRID_ZENODO_FILES_URL}/{speaker}.zip/content"
    r0 = httpx.get(
        url,
        headers={"Range": "bytes=0-0", "User-Agent": "say-it-my-way-track-b-eval/1.0"},
        follow_redirects=True,
        timeout=25.0,
    )
    content_range = r0.headers.get("Content-Range", "")
    if "/" not in content_range:
        raise RuntimeError(f"Zenodo did not return Content-Range for {url}: {r0.status_code}")
    total_size = int(content_range.split("/")[-1])

    tail_len = min(total_size, 131072)
    tail = _http_get_bytes(
        url,
        headers={"Range": f"bytes={total_size - tail_len}-{total_size - 1}"},
        expected_statuses=(206,),
    )
    eocd_pos = tail.rfind(b"PK\x05\x06")
    if eocd_pos < 0:
        raise RuntimeError(f"ZIP EOCD signature not found in {url}")
    _, _, _, _, _, cd_size, cd_offset, _ = struct.unpack_from("<4sHHHHIIH", tail, eocd_pos)

    cd_bytes = _http_get_bytes(
        url,
        headers={"Range": f"bytes={cd_offset}-{cd_offset + cd_size - 1}"},
        expected_statuses=(206,),
    )

    entries: dict[str, dict[str, Any]] = {}
    pos = 0
    while pos < len(cd_bytes):
        if cd_bytes[pos : pos + 4] != b"PK\x01\x02":
            break
        (
            _,
            _,
            _,
            _,
            comp_method,
            _,
            _,
            _,
            comp_size,
            uncomp_size,
            fn_len,
            ex_len,
            cm_len,
            _,
            _,
            _,
            local_header_offset,
        ) = struct.unpack_from("<4sHHHHHHIIIHHHHHII", cd_bytes, pos)
        fname = cd_bytes[pos + 46 : pos + 46 + fn_len].decode("utf-8", "replace")
        pos += 46 + fn_len + ex_len + cm_len

        base = fname.split("/")[-1]
        if not base.endswith(".mpg") or base.startswith("._") or "__MACOSX" in fname:
            continue
        code = base[:-4].lower()
        if len(code) == 6:
            entries[code] = {
                "filename": fname,
                "local_header_offset": int(local_header_offset),
                "comp_size": int(comp_size),
                "uncomp_size": int(uncomp_size),
                "comp_method": int(comp_method),
            }

    cached_all[speaker] = entries
    GRID_CD_CACHE_PATH.write_text(json.dumps(cached_all, indent=2), encoding="utf-8")
    return entries


def download_grid_mpg_clip(
    speaker: str,
    code: str,
    entry_meta: dict[str, Any],
    dest_path: Path,
) -> Path:
    """Download a single `.mpg` clip from a Zenodo GRID speaker ZIP via HTTP 206 Range."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    if dest_path.exists() and dest_path.stat().st_size > 50_000:
        return dest_path

    url = f"{GRID_ZENODO_FILES_URL}/{speaker}.zip/content"
    lhoff = int(entry_meta["local_header_offset"])
    csize = int(entry_meta["comp_size"])
    comp_method = int(entry_meta["comp_method"])

    # Fetch local header + extra margin + compressed payload in a single Range GET
    end_byte = lhoff + 128 + csize
    chunk = _http_get_bytes(
        url,
        headers={"Range": f"bytes={lhoff}-{end_byte}"},
        timeout=40.0,
        expected_statuses=(206,),
    )
    if chunk[:4] != b"PK\x03\x04":
        raise RuntimeError(f"Invalid ZIP local header for {speaker}/{code}.mpg")
    fn_len, ex_len = struct.unpack_from("<HH", chunk, 26)
    data_start = 30 + fn_len + ex_len
    comp_payload = chunk[data_start : data_start + csize]

    if comp_method == 0:
        raw_mpg = comp_payload
    elif comp_method == 8:
        raw_mpg = zlib.decompress(comp_payload, -zlib.MAX_WBITS)
    else:
        raise RuntimeError(f"Unsupported ZIP compression method {comp_method} for {speaker}/{code}")

    dest_path.write_bytes(raw_mpg)
    return dest_path


def select_grid_speaker_clips(codes: Sequence[str]) -> list[dict[str, Any]]:
    """Deterministically select 6 clips (4 inter-viseme + 2 intra-viseme /b,p,m/) for a GRID speaker."""
    sorted_codes = sorted(set(c.lower() for c in codes if len(c) == 6))
    if len(sorted_codes) < 6:
        raise ValueError(f"Need at least 6 valid GRID codes, got {len(sorted_codes)}.")

    chosen: list[dict[str, Any]] = []
    used: set[str] = set()

    # 1. Pick the tightest intra-viseme /b, p, m/ letter pair (2 clips sharing max surrounding context)
    pbm_codes = [c for c in sorted_codes if c[3] in {"b", "p", "m"}]
    best_pair: tuple[int, str, str] | None = None
    for i in range(len(pbm_codes)):
        c1 = pbm_codes[i]
        for j in range(i + 1, len(pbm_codes)):
            c2 = pbm_codes[j]
            if c1[3] == c2[3]:
                continue
            shared_slots = sum(1 for k in (0, 1, 2, 4, 5) if c1[k] == c2[k])
            # Bonus if command or color is also bilabial/rounded ('b' or 'p')
            bonus = (1 if c1[0] in {"b", "p"} else 0) + (1 if c2[0] in {"b", "p"} else 0)
            score = shared_slots * 10 + bonus
            cand_key = (score, -ord(c1[0]), -ord(c2[0]))
            if best_pair is None or score > best_pair[0]:
                best_pair = (score, c1, c2)

    if best_pair is not None:
        _, p1, p2 = best_pair
        for code in (p1, p2):
            used.add(code)
            chosen.append(
                {
                    "code": code,
                    "contrast_group": "intra_viseme_pbm",
                    "is_intra_viseme_pbm_honesty_limit": True,
                    "is_inter_viseme_contrast": False,
                    "viseme_note": (
                        f"Intra-viseme bilabial letter '{code[3]}' (/b, p, m/ share identical external lip seal)."
                    ),
                }
            )

    # 2. Pick 4 distinct inter-viseme contrast templates:
    #    (a) blue + labiodental /f, v/
    #    (b) white (strong /w/ pucker) + alveolar /t, d, s, n/
    #    (c) green (spread /i:/) + labiodental/fricative /f, v, s, z/
    #    (d) red + open/dental letter /a, o, t, d, f/
    inter_predicates = [
        (
            lambda c: c[1] == "b" and c[3] in {"f", "v"},
            "Inter-viseme contrast: rounded 'blue' + labiodental /f, v/ (upper teeth on lower lip).",
        ),
        (
            lambda c: c[1] == "w" and c[3] in {"t", "d", "s", "n"},
            "Inter-viseme contrast: strongly puckered 'white' (/w/) + unsealed alveolar letter.",
        ),
        (
            lambda c: c[1] == "g" and c[3] in {"f", "v", "s", "z"},
            "Inter-viseme contrast: spread-lip 'green' (/i:/) + fricative letter.",
        ),
        (
            lambda c: c[1] == "r" and c[0] in {"l", "s"} and c[3] in {"a", "o", "f", "t", "d"},
            "Inter-viseme contrast: unsealed command ('lay'/'set') + 'red' + non-bilabial letter.",
        ),
    ]

    for pred, note in inter_predicates:
        matches = [c for c in sorted_codes if c not in used and pred(c)]
        if not matches:
            matches = [c for c in sorted_codes if c not in used and c[3] not in {"b", "p", "m"}]
        pick = matches[0]
        used.add(pick)
        chosen.append(
            {
                "code": pick,
                "contrast_group": "inter_viseme",
                "is_intra_viseme_pbm_honesty_limit": False,
                "is_inter_viseme_contrast": True,
                "viseme_note": note,
            }
        )

    while len(chosen) < 6:
        rem = [c for c in sorted_codes if c not in used]
        pick = rem[0]
        used.add(pick)
        is_pbm = pick[3] in {"b", "p", "m"}
        chosen.append(
            {
                "code": pick,
                "contrast_group": "intra_viseme_pbm" if is_pbm else "inter_viseme",
                "is_intra_viseme_pbm_honesty_limit": is_pbm,
                "is_inter_viseme_contrast": not is_pbm,
                "viseme_note": "Supplementary GRID utterance.",
            }
        )

    return chosen[:6]


def extract_clean_16k_wav(video_path: Path, wav_path: Path) -> bytes:
    """Extract mono 16 kHz 16-bit PCM WAV from a video file via `ffmpeg`."""
    wav_path.parent.mkdir(parents=True, exist_ok=True)
    if wav_path.exists() and wav_path.stat().st_size > 4_000:
        return wav_path.read_bytes()

    ffmpeg_bin = shutil.which("ffmpeg") or "/opt/homebrew/bin/ffmpeg"
    subprocess.run(
        [
            ffmpeg_bin,
            "-y",
            "-loglevel",
            "error",
            "-i",
            str(video_path),
            "-vn",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-sample_fmt",
            "s16",
            str(wav_path),
        ],
        check=True,
    )
    return wav_path.read_bytes()


def degrade_speech_acoustics(
    clean_wav_bytes: bytes,
    utt_id: str,
    *,
    snr_db: float = TRACK_B_SNR_DB,
    cutoff_hz: float = TRACK_B_LPF_CUTOFF_HZ,
) -> bytes:
    """Apply deterministic consonant muffling + modulated speech-band room noise to a 16 kHz WAV.

    Preserves natural human voice timbre on playback while masking weak high-frequency
    consonant bursts (/f, t, p, b, n/) so audio-only recognition faces genuine ambiguity.
    """
    with wave.open(io.BytesIO(clean_wav_bytes), "rb") as wf:
        sr = wf.getframerate()
        n_ch = wf.getnchannels()
        raw = wf.readframes(wf.getnframes())

    pcm = np.frombuffer(raw, dtype="<i2").astype(np.float64) / 32768.0
    if n_ch > 1:
        pcm = pcm.reshape(-1, n_ch).mean(axis=1)
    if len(pcm) == 0:
        return clean_wav_bytes

    # 1. Smooth 3rd-order Butterworth high-frequency roll-off above cutoff_hz
    freqs = np.fft.rfftfreq(len(pcm), d=1.0 / sr)
    spec = np.fft.rfft(pcm)
    atten = 1.0 / np.sqrt(1.0 + (freqs / max(cutoff_hz, 250.0)) ** 6)
    muffled = np.fft.irfft(spec * atten, n=len(pcm))

    # 2. Compute active-speech RMS (80th percentile of 20 ms frames)
    win = max(1, int(0.020 * sr))
    hop = max(1, int(0.010 * sr))
    if len(muffled) > win:
        frms = np.array(
            [np.sqrt(np.mean(muffled[i : i + win] ** 2)) for i in range(0, len(muffled) - win, hop)]
        )
        speech_rms = float(np.percentile(frms, 80))
    else:
        speech_rms = float(np.sqrt(np.mean(muffled**2)))
    speech_rms = max(speech_rms, 1e-4)

    # 3. Deterministic seeded speech-band room/babble noise (140..2800 Hz)
    seed_int = int.from_bytes(
        hashlib.sha256(f"{utt_id}:{snr_db}:{cutoff_hz}".encode("utf-8")).digest()[:4],
        "little",
    )
    rng = np.random.default_rng(seed_int)
    raw_noise = rng.normal(0.0, 1.0, size=len(pcm))
    nspec = np.fft.rfft(raw_noise)
    band = (1.0 / np.sqrt(1.0 + (140.0 / np.maximum(freqs, 1.0)) ** 4)) * (
        1.0 / np.sqrt(1.0 + (freqs / 2800.0) ** 4)
    )
    shaped_noise = np.fft.irfft(nspec * band, n=len(pcm))

    t = np.arange(len(pcm), dtype=np.float64) / float(sr)
    syllabic_mod = 0.72 + 0.28 * np.sin(2.0 * np.pi * 3.2 * t + rng.uniform(0.0, 2.0 * math.pi))
    shaped_noise = shaped_noise * syllabic_mod

    noise_rms = max(float(np.sqrt(np.mean(shaped_noise**2))), 1e-6)
    target_noise_rms = speech_rms / (10.0 ** (snr_db / 20.0))
    mixed = muffled + shaped_noise * (target_noise_rms / noise_rms)

    peak = float(np.max(np.abs(mixed)))
    if peak > 0.94:
        mixed = mixed * (0.94 / peak)

    out = io.BytesIO()
    with wave.open(out, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(np.clip(mixed * 32767.0, -32768, 32767).astype("<i2").tobytes())
    return out.getvalue()


def select_active_keyframe_indices(
    frame_records: Sequence[dict[str, Any]],
    num_keyframes: int = 6,
) -> list[int]:
    """Select `num_keyframes` chronological frame indices strictly inside the active speech window.

    Uses only target-blind audio RMS + lip kinematics (anchoring peak bilabial seal,
    peak lip rounding, and peak jaw opening alongside evenly spaced active frames).
    """
    n = len(frame_records)
    if n == 0:
        return []
    if n <= num_keyframes:
        return list(range(n))

    rms_vals = [float(f.get("audio_rms", 0.0)) for f in frame_records]
    p85_rms = float(np.percentile(rms_vals, 85)) if rms_vals else 0.0
    rms_thresh = max(1e-4, 0.22 * p85_rms)

    active = [
        i
        for i, f in enumerate(frame_records)
        if float(f.get("audio_rms", 0.0)) >= rms_thresh or float(f.get("lip_aperture", 0.0)) >= 0.14
    ]
    if len(active) >= num_keyframes:
        lo = max(0, active[0] - 1)
        hi = min(n - 1, active[-1] + 1)
    else:
        lo, hi = 0, n - 1

    # Start with evenly spaced grid across [lo, hi], then snap nearest interior slots to key extrema
    grid = [int(round(x)) for x in np.linspace(lo, hi, num_keyframes)]
    active_range = range(lo, hi + 1)
    peak_close_idx = max(active_range, key=lambda i: float(frame_records[i]["mouth_close"]))
    peak_pucker_idx = max(active_range, key=lambda i: float(frame_records[i]["mouth_pucker"]))
    peak_jaw_idx = max(active_range, key=lambda i: float(frame_records[i]["jaw_open"]))

    for special_idx in (peak_close_idx, peak_pucker_idx, peak_jaw_idx):
        if special_idx in grid:
            continue
        # Replace the closest interior grid point (1..num_keyframes-2) if within 3 frames
        interior_slots = list(range(1, num_keyframes - 1))
        nearest_slot = min(interior_slots, key=lambda s: abs(grid[s] - special_idx))
        if abs(grid[nearest_slot] - special_idx) <= 4:
            candidate_grid = list(grid)
            candidate_grid[nearest_slot] = special_idx
            if len(set(candidate_grid)) == num_keyframes:
                grid = sorted(candidate_grid)

    # Deduplicate while preserving exact count
    unique = sorted(set(grid))
    for cand in range(lo, hi + 1):
        if len(unique) >= num_keyframes:
            break
        if cand not in unique:
            unique.append(cand)
    return sorted(unique[:num_keyframes])


def extract_mediapipe_av_features(
    video_path: Path,
    audio_wav_bytes: bytes,
    strip_jpeg_path: Path,
    *,
    model_task_path: Path = MODEL_TASK_PATH,
) -> dict[str, Any]:
    """Run MediaPipe `FaceLandmarker` on a real video clip and write a 6-frame mouth-ROI strip.

    Strictly target-blind: reads only raw video pixels and audio waveform amplitude.
    Crops strictly below the nose tip (mouth + chin only) for privacy preservation.
    """
    ensure_face_landmarker_model(model_task_path)

    with wave.open(io.BytesIO(audio_wav_bytes), "rb") as wf:
        sr = wf.getframerate()
        pcm = np.frombuffer(wf.readframes(wf.getnframes()), dtype="<i2").astype(np.float64) / 32768.0
    duration_ms = int(round(len(pcm) / max(float(sr), 1.0) * 1000.0))

    cap = cv2.VideoCapture(str(video_path))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    if fps <= 1.0 or fps > 120.0:
        fps = 25.0

    BaseOptions = mp.tasks.BaseOptions
    FaceLandmarker = mp.tasks.vision.FaceLandmarker
    FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
    VisionRunningMode = mp.tasks.vision.RunningMode

    options = FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(model_task_path)),
        running_mode=VisionRunningMode.VIDEO,
        num_faces=1,
        output_face_blendshapes=True,
    )

    kinematic_frames: list[KinematicFrame] = []
    frame_records: list[dict[str, Any]] = []
    mouth_crops: list[Image.Image] = []
    total_video_frames = 0
    last_ts_ms = -1

    with FaceLandmarker.create_from_options(options) as landmarker:
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            t_ms = int(round(total_video_frames * 1000.0 / fps))
            if t_ms <= last_ts_ms:
                t_ms = last_ts_ms + 1
            last_ts_ms = t_ms
            total_video_frames += 1

            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            h, w, _ = rgb.shape
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            res = landmarker.detect_for_video(mp_img, t_ms)

            c_samp = int(round((t_ms / 1000.0) * sr))
            half_w = max(1, int(0.020 * sr))
            seg = pcm[max(0, c_samp - half_w) : min(len(pcm), c_samp + half_w)]
            audio_rms = float(np.sqrt(np.mean(seg**2))) if len(seg) else 0.0

            if not res.face_landmarks:
                continue

            pts = res.face_landmarks[0]
            bs = {
                b.category_name: float(b.score)
                for b in (res.face_blendshapes[0] if res.face_blendshapes else [])
            }

            eye_span = math.hypot((pts[263].x - pts[33].x) * w, (pts[263].y - pts[33].y) * h)
            eye_span = max(eye_span, 1e-3)
            inner_gap = math.hypot((pts[14].x - pts[13].x) * w, (pts[14].y - pts[13].y) * h) / eye_span
            mouth_width = math.hypot((pts[291].x - pts[61].x) * w, (pts[291].y - pts[61].y) * h) / eye_span

            # Combine ARKit blendshapes with normalized 3D/2D inner-vermilion geometry
            geom_close = max(0.0, min(1.0, 1.0 - (inner_gap / 0.085)))
            mouth_close = max(bs.get("mouthClose", 0.0), geom_close)

            # Lip rounding combines mouthPucker, mouthFunnel, and narrow horizontal corner span
            geom_round = max(0.0, min(1.0, (0.64 - mouth_width) / 0.22))
            mouth_pucker = max(
                bs.get("mouthPucker", 0.0),
                0.75 * bs.get("mouthFunnel", 0.0),
                0.70 * geom_round,
            )
            jaw_open = max(bs.get("jawOpen", 0.0), min(1.0, inner_gap / 0.28))
            lip_aperture = min(1.0, inner_gap / 0.26)
            lip_spread = max(0.0, min(1.0, (mouth_width - 0.50) / 0.45))

            # Approximate head yaw & pitch in degrees from nose tip vs inter-ocular midpoint
            eye_mid_x = 0.5 * (pts[33].x + pts[263].x) * w
            eye_mid_y = 0.5 * (pts[33].y + pts[263].y) * h
            nose_x = pts[1].x * w
            nose_y = pts[1].y * h
            yaw_deg = max(-89.0, min(89.0, ((nose_x - eye_mid_x) / eye_span) * 58.0))
            pitch_deg = max(-89.0, min(89.0, (((nose_y - eye_mid_y) / eye_span) - 0.36) * 65.0))

            kf = KinematicFrame(
                t_ms=t_ms,
                mouth_close=round(max(0.0, min(1.0, mouth_close)), 3),
                mouth_pucker=round(max(0.0, min(1.0, mouth_pucker)), 3),
                jaw_open=round(max(0.0, min(1.0, jaw_open)), 3),
                lip_aperture=round(max(0.0, min(1.0, lip_aperture)), 3),
                lip_spread=round(max(0.0, min(1.0, lip_spread)), 3),
                head_yaw_deg=round(yaw_deg, 2),
                head_pitch_deg=round(pitch_deg, 2),
            )
            kinematic_frames.append(kf)

            # Privacy-safe lower-face mouth ROI (strictly below nose tip pt_2)
            cx = 0.5 * (pts[61].x + pts[291].x) * w
            y_top = max(pts[2].y * h + 0.06 * eye_span, pts[0].y * h - 0.34 * eye_span)
            y_bot = min(float(h), max(pts[152].y * h + 0.05 * eye_span, pts[17].y * h + 0.34 * eye_span))
            box_h = max(32.0, y_bot - y_top)
            box_w = box_h * (136.0 / 124.0)
            x1 = int(max(0, round(cx - 0.5 * box_w)))
            x2 = int(min(w, round(cx + 0.5 * box_w)))
            y1 = int(max(0, round(y_top)))
            y2 = int(min(h, round(y_bot)))
            crop_img = Image.fromarray(rgb[y1:y2, x1:x2]).resize((136, 124), Image.Resampling.LANCZOS)
            mouth_crops.append(crop_img)

            frame_records.append(
                {
                    "t_ms": t_ms,
                    "audio_rms": audio_rms,
                    "mouth_close": kf.mouth_close,
                    "mouth_pucker": kf.mouth_pucker,
                    "jaw_open": kf.jaw_open,
                    "lip_aperture": kf.lip_aperture,
                    "lip_spread": kf.lip_spread,
                }
            )

    cap.release()

    if not kinematic_frames:
        raise RuntimeError(f"Zero MediaPipe face landmarks detected in {video_path}")

    # Normalize per-clip baseline head pose offset so static camera angle isn't misread as head shake
    med_yaw = float(np.median([f.head_yaw_deg for f in kinematic_frames]))
    med_pitch = float(np.median([f.head_pitch_deg for f in kinematic_frames]))
    centered_frames = [
        f.model_copy(
            update={
                "head_yaw_deg": round(max(-89.0, min(89.0, f.head_yaw_deg - med_yaw)), 2),
                "head_pitch_deg": round(max(-89.0, min(89.0, f.head_pitch_deg - med_pitch)), 2),
            }
        )
        for f in kinematic_frames
    ]

    kin_payload: KinematicsPayload = summarize_frames(centered_frames, fps=round(fps, 2))
    bilabial_windows = detect_bilabial_windows(centered_frames, fps=round(fps, 2))
    if bilabial_windows:
        best_win = max(bilabial_windows, key=lambda pair: pair[1] - pair[0])
    else:
        peak_f = max(centered_frames, key=lambda f: f.mouth_close)
        best_win = (max(0, peak_f.t_ms - 40), min(max(duration_ms, peak_f.t_ms + 40), peak_f.t_ms + 80))

    selected_indices = select_active_keyframe_indices(frame_records, num_keyframes=6)
    panel_w, panel_h, bar_h = 136, 124, 20
    sheet = Image.new("RGB", (panel_w * len(selected_indices), panel_h + bar_h), (18, 22, 28))
    draw = ImageDraw.Draw(sheet)
    sampled_ms: list[int] = []
    for k, fi in enumerate(selected_indices):
        x0 = k * panel_w
        sheet.paste(mouth_crops[fi], (x0, 0))
        draw.rectangle([x0, panel_h, x0 + panel_w - 1, panel_h + bar_h - 1], fill=(18, 22, 28))
        t_val = int(frame_records[fi]["t_ms"])
        sampled_ms.append(t_val)
        draw.text((x0 + 6, panel_h + 4), f"#{k + 1} {t_val}ms", fill=(232, 236, 242))

    strip_jpeg_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(strip_jpeg_path, format="JPEG", quality=86, optimize=True)

    return {
        "duration_ms": duration_ms,
        "video_fps": round(fps, 2),
        "total_video_frames": total_video_frames,
        "detected_face_frames": len(centered_frames),
        "face_detection_rate": round(len(centered_frames) / max(total_video_frames, 1), 4),
        "sampled_keyframe_ms": sampled_ms,
        "primary_bilabial_window_ms": [int(best_win[0]), int(best_win[1])],
        "kinematics": kin_payload.model_dump(),
    }


def build_or_load_track_b_dataset(*, force_rebuild: bool = False) -> list[dict[str, Any]]:
    """Download and extract all 48 real audio-visual clips (24 CREMA-D + 24 GRID)."""
    for d in (RAW_VIDEO_DIR, CLEAN_WAV_DIR, NOISY_WAV_DIR, STRIPS_DIR):
        d.mkdir(parents=True, exist_ok=True)

    if not force_rebuild and MANIFEST_CACHE_PATH.exists():
        cached = json.loads(MANIFEST_CACHE_PATH.read_text(encoding="utf-8"))
        if len(cached) == 48 and all(
            Path(item["noisy_wav_path"]).exists() and Path(item["strip_jpeg_path"]).exists()
            for item in cached
        ):
            return cached

    ensure_face_landmarker_model(MODEL_TASK_PATH)
    dataset: list[dict[str, Any]] = []

    # Part 1: 24 CREMA-D utterances (4 disjoint actors x 6 everyday sentences)
    for actor in CREMAD_ACTORS:
        speaker_id = f"cremad_{actor}"
        for sent_code, transcript in CREMAD_SENTENCES.items():
            utt_id = f"cremad_{actor}_{sent_code.lower()}"
            flv_name = f"{actor}_{sent_code}_NEU_XX.flv"
            video_path = RAW_VIDEO_DIR / flv_name
            if not (video_path.exists() and video_path.stat().st_size > 40_000):
                url = f"{CREMA_VIDEO_BASE_URL}/{flv_name}"
                video_path.write_bytes(_http_get_bytes(url, timeout=45.0, expected_statuses=(200,)))

            clean_wav_path = CLEAN_WAV_DIR / f"{utt_id}.wav"
            clean_bytes = extract_clean_16k_wav(video_path, clean_wav_path)

            noisy_wav_path = NOISY_WAV_DIR / f"{utt_id}_noisy.wav"
            noisy_bytes = degrade_speech_acoustics(clean_bytes, utt_id)
            noisy_wav_path.write_bytes(noisy_bytes)

            strip_path = STRIPS_DIR / f"{utt_id}_strip.jpg"
            av_feats = extract_mediapipe_av_features(video_path, clean_bytes, strip_path)

            has_neg = sent_code in {"DFA", "WSI"}
            dataset.append(
                {
                    "utterance_id": utt_id,
                    "corpus": "CREMA-D",
                    "license": "ODbL v1.0 / DbCL v1.0",
                    "speaker_id": speaker_id,
                    "sentence_code": sent_code,
                    "reference": transcript,
                    "contrast_group": "everyday_sentence_negation" if has_neg else "everyday_sentence",
                    "is_intra_viseme_pbm_honesty_limit": False,
                    "is_inter_viseme_contrast": True,
                    "has_negation": has_neg,
                    "viseme_note": f"CREMA-D actor {actor} neutral everyday sentence ({sent_code}).",
                    "clean_wav_path": str(clean_wav_path),
                    "noisy_wav_path": str(noisy_wav_path),
                    "strip_jpeg_path": str(strip_path),
                    **av_feats,
                }
            )

    # Part 2: 24 GRID utterances (4 disjoint speakers x 6 minimal-pair clips)
    for spk in GRID_SPEAKERS:
        speaker_id = f"grid_{spk}"
        entries = fetch_grid_central_directory(spk)
        picks = select_grid_speaker_clips(list(entries.keys()))
        for pick in picks:
            code = pick["code"]
            utt_id = f"grid_{spk}_{code}"
            transcript = decode_grid_code(code)
            video_path = RAW_VIDEO_DIR / f"{spk}_{code}.mpg"
            download_grid_mpg_clip(spk, code, entries[code], video_path)

            clean_wav_path = CLEAN_WAV_DIR / f"{utt_id}.wav"
            clean_bytes = extract_clean_16k_wav(video_path, clean_wav_path)

            noisy_wav_path = NOISY_WAV_DIR / f"{utt_id}_noisy.wav"
            noisy_bytes = degrade_speech_acoustics(clean_bytes, utt_id)
            noisy_wav_path.write_bytes(noisy_bytes)

            strip_path = STRIPS_DIR / f"{utt_id}_strip.jpg"
            av_feats = extract_mediapipe_av_features(video_path, clean_bytes, strip_path)

            dataset.append(
                {
                    "utterance_id": utt_id,
                    "corpus": "GRID",
                    "license": "CC BY 4.0",
                    "speaker_id": speaker_id,
                    "sentence_code": code,
                    "reference": transcript,
                    "contrast_group": pick["contrast_group"],
                    "is_intra_viseme_pbm_honesty_limit": bool(
                        pick["is_intra_viseme_pbm_honesty_limit"]
                    ),
                    "is_inter_viseme_contrast": bool(pick["is_inter_viseme_contrast"]),
                    "has_negation": False,
                    "viseme_note": pick["viseme_note"],
                    "clean_wav_path": str(clean_wav_path),
                    "noisy_wav_path": str(noisy_wav_path),
                    "strip_jpeg_path": str(strip_path),
                    **av_feats,
                }
            )

    MANIFEST_CACHE_PATH.write_text(json.dumps(dataset, indent=2), encoding="utf-8")
    return dataset


if __name__ == "__main__":
    t_start = time.monotonic()
    items = build_or_load_track_b_dataset(force_rebuild=True)
    dt = time.monotonic() - t_start
    speakers = sorted({it["speaker_id"] for it in items})
    avg_det = sum(it["face_detection_rate"] for it in items) / len(items)
    pbm_n = sum(1 for it in items if it["is_intra_viseme_pbm_honesty_limit"])
    neg_n = sum(1 for it in items if it["has_negation"])
    print(
        f"Extracted {len(items)} real AV clips across {len(speakers)} verified speakers in {dt:.1f}s "
        f"(mean MediaPipe face detection={avg_det*100:.1f}%, negation_n={neg_n}, intra_viseme_pbm_n={pbm_n})."
    )
