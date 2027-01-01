"""Unit and anti-leakage tests for Track-B real audio-visual extraction and blind scoring."""

from __future__ import annotations

import io
import wave
import numpy as np
import pytest

from eval.real_av_extractor import (
    decode_grid_code,
    degrade_speech_acoustics,
    select_active_keyframe_indices,
    select_grid_speaker_clips,
)
from eval.run_track_b_av_ablation import (
    SHARED_DOMAIN_CONTEXT,
    SYSTEM_ARM_B2_AUDIO_ONLY,
    SYSTEM_ARM_B3_AUDIOVISUAL,
    build_blind_kinematic_telemetry,
    score_track_b_arm4_blind,
)


def _make_clean_test_wav(duration_ms: int = 800, sr: int = 16000) -> bytes:
    n = int(sr * (duration_ms / 1000.0))
    t = np.arange(n, dtype=np.float64) / sr
    sig = 0.45 * np.sin(2.0 * np.pi * 210.0 * t)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes((sig * 32767.0).astype("<i2").tobytes())
    return buf.getvalue()


def test_decode_grid_code_exact_grammar() -> None:
    assert decode_grid_code("bbaf1n") == "bin blue at f one now"
    assert decode_grid_code("lwit9p") == "lay white in t nine please"
    assert decode_grid_code("pbbmzs") == "place blue by m zero soon"
    with pytest.raises(ValueError):
        decode_grid_code("bbaw1n")  # 'w' is excluded from GRID letter slot


def test_select_grid_speaker_clips_splits_inter_and_intra_viseme() -> None:
    sample_codes = [
        "bbab1n",
        "bbap1n",
        "bbaf2n",
        "lwit3p",
        "sgiv4a",
        "lrao5s",
        "srad6n",
    ]
    picks = select_grid_speaker_clips(sample_codes)
    assert len(picks) == 6
    intra = [p for p in picks if p["is_intra_viseme_pbm_honesty_limit"]]
    inter = [p for p in picks if p["is_inter_viseme_contrast"]]
    assert len(intra) == 2
    assert len(inter) == 4
    # Tightest /b,p,m/ pair bbab1n + bbap1n should be selected
    assert {p["code"] for p in intra} == {"bbab1n", "bbap1n"}


def test_degrade_speech_acoustics_is_deterministic_valid_16k_wav() -> None:
    clean = _make_clean_test_wav()
    out_a = degrade_speech_acoustics(clean, "test_utt_1", snr_db=0.5, cutoff_hz=1750.0)
    out_b = degrade_speech_acoustics(clean, "test_utt_1", snr_db=0.5, cutoff_hz=1750.0)
    out_c = degrade_speech_acoustics(clean, "test_utt_2", snr_db=0.5, cutoff_hz=1750.0)
    assert out_a == out_b
    assert out_a != out_c
    with wave.open(io.BytesIO(out_a), "rb") as wf:
        assert wf.getnchannels() == 1
        assert wf.getsampwidth() == 2
        assert wf.getframerate() == 16000


def test_select_active_keyframe_indices_trims_trailing_silence() -> None:
    # 30 frames: active speech in frames 3..18, dead silence in 19..29
    frames = []
    for i in range(30):
        active = 3 <= i <= 18
        frames.append(
            {
                "t_ms": i * 40,
                "audio_rms": 0.12 if active else 0.001,
                "mouth_close": 0.85 if i == 8 else 0.2,
                "mouth_pucker": 0.78 if i == 12 else 0.1,
                "jaw_open": 0.65 if i == 15 else 0.05,
                "lip_aperture": 0.25 if active else 0.01,
            }
        )
    idxs = select_active_keyframe_indices(frames, num_keyframes=6)
    assert len(idxs) == 6
    assert idxs == sorted(idxs)
    # Trailing silence frames 21..29 must be excluded
    assert max(idxs) <= 20


def test_track_b_scoring_is_strictly_target_blind() -> None:
    base_rec = {
        "utterance_id": "grid_s2_bbab1n",
        "speaker_id": "grid_s2",
        "reference": "bin blue at b one now",
        "sentence_code": "bbab1n",
        "contrast_group": "intra_viseme_pbm",
        "is_intra_viseme_pbm_honesty_limit": True,
        "has_negation": False,
        "sampled_keyframe_ms": [0, 200, 400, 600, 800, 1000],
        "kinematics": {
            "fps": 25.0,
            "frame_count": 6,
            "bilabial_closure_count": 2,
            "longest_bilabial_seal_ms": 120,
            "mouth_close_peak": 0.88,
            "mouth_pucker_peak": 0.62,
            "jaw_open_peak": 0.44,
            "head_shake_detected": False,
            "head_nod_detected": False,
            "frames": [
                {
                    "t_ms": k * 200,
                    "mouth_close": 0.88 if k == 1 else 0.2,
                    "mouth_pucker": 0.62 if k == 2 else 0.15,
                    "jaw_open": 0.44 if k == 3 else 0.12,
                    "lip_aperture": 0.04 if k == 1 else 0.22,
                    "lip_spread": 0.35,
                    "head_yaw_deg": 0.0,
                    "head_pitch_deg": 0.0,
                }
                for k in range(6)
            ],
        },
    }
    mutated_rec = {
        **base_rec,
        "reference": "Don't never stop refusing completely opposite label!",
        "sentence_code": "DFA",
        "contrast_group": "everyday_sentence_negation",
        "is_intra_viseme_pbm_honesty_limit": False,
        "has_negation": True,
    }

    assert build_blind_kinematic_telemetry(base_rec) == build_blind_kinematic_telemetry(mutated_rec)

    captured_inputs = []

    def fake_dec_eval(dec_inputs):
        captured_inputs.append(dec_inputs)
        return {
            "result": {
                "lip_audio_conflict": 0.72,
                "negation_flip_risk": 0.18,
                "routing_action": "confirm_3_cards",
                "routing_confidence": 0.84,
            },
            "latency_ms": 190,
        }

    s1 = score_track_b_arm4_blind(
        base_rec,
        noisy_wav_b64="UklGRg==",
        mouth_strip_jpeg_b64="/9j/4AAQ",
        b1_transcript="bin blue at p one now",
        b3_candidates=["bin blue at b one now", "bin blue at p one now", "bin blue at m one now"],
        b3_top1_conf=0.61,
        b3_latency_ms=800,
        decision_eval_fn=fake_dec_eval,
        oof_tau=0.45,
    )
    s2 = score_track_b_arm4_blind(
        mutated_rec,
        noisy_wav_b64="UklGRg==",
        mouth_strip_jpeg_b64="/9j/4AAQ",
        b1_transcript="bin blue at p one now",
        b3_candidates=["bin blue at b one now", "bin blue at p one now", "bin blue at m one now"],
        b3_top1_conf=0.61,
        b3_latency_ms=800,
        decision_eval_fn=fake_dec_eval,
        oof_tau=0.45,
    )

    assert captured_inputs[0] == captured_inputs[1]
    assert s1["risk_score"] == s2["risk_score"]
    assert s1["action"] == s2["action"]


def test_b2_and_b3_prompts_contain_zero_cremad_target_words() -> None:
    """Verify P1 invariant: zero CREMA-D target words leak into B2/B3 system prompts."""
    import re

    forbidden_cremad_words = {
        "forget",
        "jacket",
        "couple",
        "minutes",
        "meeting",
        "maybe",
        "tomorrow",
        "cold",
        "alarm",
        "clock",
        "airplane",
        "almost",
        "full",
        "dont",
    }
    for prompt_name, prompt_text in (
        ("SHARED_DOMAIN_CONTEXT", SHARED_DOMAIN_CONTEXT),
        ("SYSTEM_ARM_B2_AUDIO_ONLY", SYSTEM_ARM_B2_AUDIO_ONLY),
        ("SYSTEM_ARM_B3_AUDIOVISUAL", SYSTEM_ARM_B3_AUDIOVISUAL),
    ):
        tokens = {
            w.replace("'", "")
            for w in re.findall(r"[A-Za-z']+", prompt_text.lower())
        }
        leaked = tokens & forbidden_cremad_words
        assert not leaked, f"{prompt_name} leaked CREMA-D target words: {sorted(leaked)}"


def test_production_prompt_contains_zero_cremad_or_grid_slot_vocabulary() -> None:
    """Verify production SYSTEM_PROMPT_NON_CLINICAL_REPAIR has zero CREMA-D or GRID slot cheat-sheet words."""
    import re
    from backend.gemini_service import SYSTEM_PROMPT_NON_CLINICAL_REPAIR

    forbidden_prod_words = {
        "forget",
        "jacket",
        "airplane",
        "bin",
        "lay",
        "blue",
        "green",
        "white",
        "soon",
    }
    tokens = {
        w.replace("'", "")
        for w in re.findall(r"[A-Za-z']+", SYSTEM_PROMPT_NON_CLINICAL_REPAIR.lower())
    }
    leaked = tokens & forbidden_prod_words
    assert not leaked, f"Production prompt leaked corpus words: {sorted(leaked)}"


