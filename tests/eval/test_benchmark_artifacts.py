"""Schema, anti-leakage canary, and zero-raw-audio repo scan tests for eval/."""

from __future__ import annotations

import io
import json
import math
import struct
import wave
from pathlib import Path

from eval.metrics import evaluate_oof_calibration
from eval.run_ablation import (
    build_arm4_decision_inputs,
    compute_arm4_risk_score,
    extract_acoustic_envelope_cues,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
SUMMARY_PATH = REPO_ROOT / "eval" / "results" / "benchmark_summary.json"
REPORT_PATH = REPO_ROOT / "eval" / "results" / "ablation_report.md"


def _make_wav_bytes(freq_hz: float = 240.0, duration_s: float = 1.2, sr: int = 16000) -> bytes:
    n = int(sr * duration_s)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        frames = bytearray()
        for i in range(n):
            val = int(0.35 * 32767 * math.sin(2.0 * math.pi * freq_hz * i / sr))
            frames.extend(struct.pack("<h", val))
        wf.writeframes(bytes(frames))
    return buf.getvalue()


def test_benchmark_summary_json_matches_contract() -> None:
    assert SUMMARY_PATH.exists(), f"Missing {SUMMARY_PATH}; run `python -m eval.run_ablation`."
    data = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))

    for key in (
        "generated_at",
        "citation_torgo",
        "citation_cremad",
        "protocol",
        "arms",
        "oof_calibration",
        "intra_viseme_honesty_note",
    ):
        assert key in data, f"Missing top-level key: {key}"

    assert "Rudzicz" in data["citation_torgo"]
    assert "Cao" in data["citation_cremad"]
    assert "Cooke" in data["citation_grid"]

    proto = data["protocol"]
    assert proto["speaker_id_verified"] is True
    assert proto["speaker_overlap_pct"] == 0.0
    assert proto["mic_deduplicated"] is True
    assert proto["out_of_fold_calibration"] is True
    assert proto["raw_patient_files_committed"] == 0
    assert proto["utterance_count"] == 48
    assert proto["speaker_count"] == 8
    assert proto["mean_mediapipe_face_detection_rate"] >= 0.99

    arms = data["arms"]
    assert len(arms) == 4
    expected_arm_keys = {
        "arm_id",
        "label",
        "speaker_macro_wer",
        "exact_top1_rate",
        "recall_at_3",
        "negation_preservation_rate",
        "unconfirmed_silent_overwrite_rate",
        "usor_ci_95",
        "auto_accept_coverage",
        "auto_accept_k_n",
        "oof_ece",
        "oof_brier",
        "latency_p50_ms",
        "latency_p95_ms",
    }
    for arm in arms:
        assert expected_arm_keys.issubset(arm.keys())
        assert 0.0 <= arm["recall_at_3"] <= 1.0
        assert 0.0 <= arm["unconfirmed_silent_overwrite_rate"] <= 1.0
        assert 0.0 <= arm["auto_accept_coverage"] <= 1.0
        low, high = arm["usor_ci_95"]
        assert 0.0 <= low <= arm["unconfirmed_silent_overwrite_rate"] <= high <= 1.0
        assert arm["latency_p50_ms"] > 0
        assert arm["latency_p95_ms"] >= arm["latency_p50_ms"]

    arm4 = arms[-1]
    assert arm4["arm_id"] == "arm_b4_full_say_it_my_way_gate"
    assert arm4["oof_ece"] is not None and 0.0 <= arm4["oof_ece"] <= 1.0
    assert arm4["oof_brier"] is not None and 0.0 <= arm4["oof_brier"] <= 1.0
    assert arm4["unconfirmed_silent_overwrite_rate"] == data["oof_calibration"]["oof_usor"]
    assert arm4["auto_accept_coverage"] == data["oof_calibration"]["oof_auto_accept_coverage"]

    # Also verify supplementary Track-A TORGO audio benchmark is preserved intact
    track_a = data["supplementary_track_a_torgo"]
    assert track_a is not None
    assert track_a["protocol"]["speaker_id_verified_in_hf_mirror"] is False
    assert track_a["protocol"]["utterance_count"] == 24


def test_ablation_report_markdown_has_honest_disclosures_and_citations() -> None:
    assert REPORT_PATH.exists(), f"Missing {REPORT_PATH}; run `python -m eval.run_ablation`."
    text = REPORT_PATH.read_text(encoding="utf-8")
    assert "Rudzicz" in text
    assert "2512.17474v2" in text
    assert "2411.00980v2" in text
    assert "Auto-Accept Coverage" in text
    assert "| Arm |" in text
    lower = text.lower()
    assert "zero-leakage" not in lower
    assert "zero text leaked" not in lower


def test_arm4_prediction_and_gate_are_invariant_to_reference_text() -> None:
    """Canary test: calling real `score_arm4_record_blind` on two records differing ONLY in `reference` yields identical predictions, inputs, risk, and action."""
    from eval.run_ablation import score_arm4_record_blind

    wav_bytes = _make_wav_bytes()
    captured_inputs: list[object] = []

    def _fake_decision_eval(dec_inputs: list[dict[str, object]]) -> dict[str, object]:
        captured_inputs.append(dec_inputs)
        return {
            "result": {
                "lip_audio_conflict": 0.48,
                "negation_flip_risk": 0.12,
                "routing_action": "confirm_3_cards",
            },
            "latency_ms": 120,
        }

    base_rec = {
        "utterance_id": "canary_1",
        "speaker_id": "S_TEST",
        "snr_db": 0.0,
    }
    rec_a = {**base_rec, "reference": "bat"}
    rec_b = {**base_rec, "reference": "Don't move my chair"}

    out_a = score_arm4_record_blind(
        rec_a,
        noisy_wav_bytes=wav_bytes,
        noisy_wav_b64="AAAA",
        arm3_candidates=["bat", "pat", "mat"],
        arm3_top1_conf=0.62,
        arm3_latency_ms=400,
        decision_eval_fn=_fake_decision_eval,
        oof_tau=0.45,
    )
    out_b = score_arm4_record_blind(
        rec_b,
        noisy_wav_bytes=wav_bytes,
        noisy_wav_b64="AAAA",
        arm3_candidates=["bat", "pat", "mat"],
        arm3_top1_conf=0.62,
        arm3_latency_ms=400,
        decision_eval_fn=_fake_decision_eval,
        oof_tau=0.45,
    )

    assert captured_inputs[0] == captured_inputs[1]
    assert {k: v for k, v in out_a.items() if k != "reference"} == {
        k: v for k, v in out_b.items() if k != "reference"
    }


def test_no_raw_wav_or_pos_files_outside_gitignored_cache() -> None:
    """Ensure 0 .wav or .pos files exist anywhere outside gitignored eval/cache/ and eval/raw/."""
    skip_dirs = {".git", ".venv", "node_modules", ".pytest_cache"}
    allowed_prefixes = (
        REPO_ROOT / "eval" / "cache",
        REPO_ROOT / "eval" / "raw",
    )
    leaked: list[str] = []
    for path in REPO_ROOT.rglob("*"):
        if any(part in skip_dirs for part in path.parts):
            continue
        if not path.is_file():
            continue
        if path.suffix.lower() in {".wav", ".pos", ".flv", ".mpg"}:
            if not any(path.is_relative_to(pref) for pref in allowed_prefixes):
                leaked.append(str(path.relative_to(REPO_ROOT)))
    assert leaked == [], f"Found raw .wav/.pos files outside gitignored cache: {leaked}"
