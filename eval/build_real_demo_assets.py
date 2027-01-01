"""Deterministic, zero-override builder for the 5 Click-1 real starter scenarios.

Constructs `backend/real_demo_assets.json` and `frontend/src/data/realDemoScenarios.json`
directly from the exact Track-B benchmark clips (`SNR = +0.5 dB`, `LPF = 1750 Hz`, zero
custom per-clip noise) stored in `eval/cache/track_b_av/track_b_manifest.json` and
`eval/results/track_b_av_summary.json`.

Provenance & integrity rules:
- `candidates[0..2].text` come 100% unchanged from Track-B `b3_audiovisual_candidates`.
- `decision_gate` (`lip_audio_conflict.noul`, `negation_flip_risk.noul`,
  `routing_action.choice`, `routing_action.confidence`) comes 100% unchanged from
  Track-B `b4_decision_gate`, with `routing_action.probabilities = {}` (zero invented
  probabilities and zero routing overrides).
- Human-written comparative explanations (`failure_mode`, `viseme_match_note`,
  `viseme_rationale`, `binary_repair_question`) are explicitly prefixed with
  `"[Editorial note]"` so they are never mistaken for raw model prose.

Usage:
    .venv/bin/python -m eval.build_real_demo_assets
"""

from __future__ import annotations

import base64
import io
import json
import wave
from pathlib import Path
from typing import Any

import numpy as np

from eval.real_av_extractor import MANIFEST_CACHE_PATH, build_or_load_track_b_dataset
from eval.run_track_b_av_ablation import TRACK_B_SUMMARY_PATH

REPO_ROOT = Path(__file__).resolve().parents[1]
BACKEND_ASSETS_PATH = REPO_ROOT / "backend" / "real_demo_assets.json"
FRONTEND_ASSETS_PATH = REPO_ROOT / "frontend" / "src" / "data" / "realDemoScenarios.json"

STARTER_TRACK_B_SPECS: tuple[dict[str, Any], ...] = (
    {
        "id": "dont_forget_jacket_negation",
        "title": "Don't forget a jacket",
        "utterance_id": "cremad_1004_dfa",
        "is_honesty_limit_case": False,
        "context_note": "Everyday negation reminder (29.97 FPS CREMA-D video, +0.5 dB room noise, 1750 Hz roll-off)",
        "media_attribution": "Real RGB + 16 kHz speech capture: CREMA-D Actor 1004, DFA (Cao et al., 2014, ODbL v1.0)",
        "baseline_source": "b2",
        "failure_mode": (
            "[Editorial note] On Actor 1004 (+0.5 dB), zero-prompt Arm B1 matched 'Don't forget a jacket.' "
            "(while truncating Actor 1001 to 'Don't forget.' and dropping Actor 1002 to empty), whereas "
            "audio-only top-3 (Arm B2, shown above) substituted 'don't forget the jacket' (0.25 WER)."
        ),
        "viseme_notes": (
            "[Editorial note] Verbatim Arm B3 Rank-1 output (0.00 WER exact match; recovered 'a jacket' over Arm B2's 'the jacket').",
            "[Editorial note] Verbatim Arm B3 Rank-2 output exploring bilabial /p/ ('packet') under muffled high frequencies.",
            "[Editorial note] Verbatim Arm B3 Rank-3 output exploring bilabial /b/ ('bucket') for explicit speaker choice.",
        ),
        "viseme_rationale": (
            "[Editorial note] Track-B Arm B3 matched 'don't forget a jacket' at Rank 1 while Arm B4 "
            "(gemini-decision-2) scored 87.4% negation-flip risk and 78.4% lip-audio mismatch "
            "(routing_action='confirm_3_cards', risk={risk:.3f} > OOF tau={tau:.3f}), routing to explicit speaker confirmation."
        ),
        "binary_repair_question": "[Editorial note] Did you say 'Don't forget a jacket'?",
    },
    {
        "id": "we_ll_stop_couple_minutes",
        "title": "We'll stop in minutes",
        "utterance_id": "cremad_1001_wsi",
        "is_honesty_limit_case": False,
        "context_note": "Everyday stop request (29.97 FPS CREMA-D video, +0.5 dB room noise, 1750 Hz roll-off)",
        "media_attribution": "Real RGB + 16 kHz speech capture: CREMA-D Actor 1001, WSI (Cao et al., 2014, ODbL v1.0)",
        "baseline_source": "b1",
        "failure_mode": (
            "[Editorial note] Audio-only Arm B1 (gemini-transcribe-1) transcribed 'You stop it a couple of days.' "
            "(0.43 WER), and audio-only Arm B2 transcribed 'We'll stop it a couple of days.' (0.29 WER)."
        ),
        "viseme_notes": (
            "[Editorial note] Verbatim Arm B3 Rank-1 output (0.14 WER): recovered 'in' over Arm B2's 'it' (Arm B2 already recovered 'We'll'), while trailing 'minutes' remained misheard as 'days'.",
            "[Editorial note] Verbatim Arm B3 Rank-2 output (punctuation variant).",
            "[Editorial note] Verbatim Arm B3 Rank-3 output ('We will stop in a couple of days.').",
        ),
        "viseme_rationale": (
            "[Editorial note] Comparing Track-B arms: Arm B2 already recovered 'We'll' over Arm B1's 'You', "
            "and Arm B3 recovered 'in' over Arm B2's 'it' (0.29 -> 0.14 WER), yet both missed the muffled "
            "final word 'minutes' ('days'); Arm B4's 74.4% mismatch score blocks auto-commit so the speaker can repair."
        ),
        "binary_repair_question": "[Editorial note] Did you say 'couple of minutes' rather than 'couple of days'?",
    },
    {
        "id": "grid_bin_vs_set_rescue",
        "title": "Bilabial 'bin' rescue",
        "utterance_id": "grid_s5_bbaf1a",
        "is_honesty_limit_case": False,
        "context_note": "Minimal-pair command (native 25 FPS GRID video, +0.5 dB room noise, 1750 Hz roll-off)",
        "media_attribution": "Real RGB + 16 kHz speech capture: GRID Speaker s5, bbaf1a (Cooke et al., 2006, CC BY 4.0)",
        "baseline_source": "b1",
        "failure_mode": (
            "[Editorial note] Audio-only Arm B1 hallucinated 'Hinckley at Aqualate' (0.83 WER), while "
            "audio-only Arm B2 already heard 'f one again' ('set blue at f one again') but missed the initial bilabial 'bin'."
        ),
        "viseme_notes": (
            "[Editorial note] Verbatim Arm B3 Rank-1 output: recovered initial bilabial 'bin' over Arm B2's 'set', but missed trailing 'again' ('soon').",
            "[Editorial note] Verbatim Arm B3 Rank-2 output: exact intended command ('bin blue at f one again') recovered inside the 3-card deck.",
            "[Editorial note] Verbatim Arm B3 Rank-3 output: alternative trailing adverb ('now') with 'bin blue at f one' intact.",
        ),
        "viseme_rationale": (
            "[Editorial note] Audio-only Arm B2 already captured 'f one again' but guessed unsealed 'set'; "
            "adding the 25-FPS mouth strip and kinematics in Arm B3 recovered initial bilabial 'bin' across all "
            "three cards and placed the exact command at Rank 2 (lifting Recall@3 while Rank-1 WER tied at 0.17)."
        ),
        "binary_repair_question": "[Editorial note] Did your command end with 'again' ('bin blue at f one again')?",
    },
    {
        "id": "grid_labiodental_f_rescue",
        "title": "Labiodental /f/ rescue",
        "utterance_id": "grid_s2_bbaf1n",
        "is_honesty_limit_case": False,
        "context_note": "Minimal-pair command (native 25 FPS GRID video, +0.5 dB room noise, 1750 Hz roll-off)",
        "media_attribution": "Real RGB + 16 kHz speech capture: GRID Speaker s2, bbaf1n (Cooke et al., 2006, CC BY 4.0)",
        "baseline_source": "b1",
        "failure_mode": (
            "[Editorial note] Audio-only Arm B1 transcribed 'blue red one' (0.67 WER), and audio-only Arm B2 "
            "transcribed 'place blue at r one now' (0.33 WER), both missing the labiodental letter 'f'."
        ),
        "viseme_notes": (
            "[Editorial note] Verbatim Arm B3 Rank-1 output (0.17 WER, token F1 >= 0.90): recovered labiodental 'f' over Arm B2's 'r', though initial 'bin' was omitted.",
            "[Editorial note] Verbatim Arm B3 Rank-2 output contrasting bilabial 'b' in the letter slot.",
            "[Editorial note] Verbatim Arm B3 Rank-3 output contrasting bilabial 'p' in the letter slot.",
        ),
        "viseme_rationale": (
            "[Editorial note] Both audio-only arms missed the letter 'f' (Arm B1 dropped it; Arm B2 guessed 'r'); "
            "adding the 25-FPS mouth strip (#4 1120 ms teeth-on-lip contact) in Arm B3 recovered 'f' at Rank 1 "
            "('blue at f one now', 0.33 -> 0.17 WER), while still omitting initial 'bin' and routing to confirmation."
        ),
        "binary_repair_question": "[Editorial note] Did your phrase start with 'bin' ('bin blue at f one now')?",
    },
    {
        "id": "grid_bilabial_pbm_limit",
        "title": "A case our system got wrong",
        "utterance_id": "grid_s5_bbwm1s",
        "is_honesty_limit_case": True,
        "context_note": "Honest articulatory boundary (native 25 FPS GRID video, +0.5 dB room noise, 1750 Hz roll-off)",
        "media_attribution": "Real RGB + 16 kHz speech capture: GRID Speaker s5, bbwm1s (Cooke et al., 2006, CC BY 4.0)",
        "baseline_source": "b1",
        "failure_mode": (
            "[Editorial note] Audio-only Arm B1 scrambled the clip to 'in gray with one blue' (0.67 WER), and "
            "audio-only Arm B2 missed trailing 'soon' across all 3 cards ('bin blue with m one please/three/free')."
        ),
        "viseme_notes": (
            "[Editorial note] Verbatim Arm B3 Rank-1 miss: predicted trailing 'please' instead of 'soon' (tying Arm B2's 0.17 Rank-1 WER).",
            "[Editorial note] Verbatim Arm B3 Rank-2 recovery: exact intended phrase ('bin blue with m one soon') surfaced in the 3-card deck.",
            "[Editorial note] Verbatim Arm B3 Rank-3 output contrasting alveolar 'n' against bilabial 'm'.",
        ),
        "viseme_rationale": (
            "[Editorial note] External 25-FPS lip landmarks cannot separate /p, b, m/ homophenes and got Rank 1 "
            "wrong ('please' instead of 'soon'), yet surfaced the intended phrase at Rank 2 while Arm B4 "
            "(72.6% mismatch, routing_action='confirm_3_cards') blocked silent auto-voicing."
        ),
        "binary_repair_question": "[Editorial note] Did your phrase end with 'soon' ('bin blue with m one soon')?",
    },
)


def _peak_normalize_wav_b64(wav_bytes: bytes, target_peak: float = 0.72) -> tuple[str, int]:
    """Scale overall playback gain to -2.8 dBFS (preserving exact SNR and spectrum identically)."""
    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        sr = wf.getframerate()
        n_frames = wf.getnframes()
        pcm = np.frombuffer(wf.readframes(n_frames), dtype="<i2").astype(np.float64) / 32768.0
    dur_ms = int(round(n_frames / float(sr) * 1000.0))
    peak = max(float(np.max(np.abs(pcm))), 1e-6)
    scaled = np.clip(pcm * (target_peak / peak), -0.98, 0.98)
    out = io.BytesIO()
    with wave.open(out, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes((scaled * 32767.0).astype("<i2").tobytes())
    return base64.b64encode(out.getvalue()).decode("ascii"), dur_ms


def build_real_demo_assets_from_track_b() -> list[dict[str, Any]]:
    """Deterministically package 5 verbatim Track-B (+0.5 dB / 1750 Hz) captures with zero model overrides."""
    if not MANIFEST_CACHE_PATH.exists():
        build_or_load_track_b_dataset(force_rebuild=False)
    manifest = {
        r["utterance_id"]: r
        for r in json.loads(MANIFEST_CACHE_PATH.read_text(encoding="utf-8"))
    }
    summary = json.loads(TRACK_B_SUMMARY_PATH.read_text(encoding="utf-8"))
    records = {r["utterance_id"]: r for r in summary["per_utterance_records"]}

    scenarios: list[dict[str, Any]] = []
    for spec in STARTER_TRACK_B_SPECS:
        uid = spec["utterance_id"]
        m_rec = manifest[uid]
        tb_rec = records[uid]

        noisy_bytes = Path(m_rec["noisy_wav_path"]).read_bytes()
        wav_b64, dur_ms = _peak_normalize_wav_b64(noisy_bytes)
        jpg_b64 = base64.b64encode(Path(m_rec["strip_jpeg_path"]).read_bytes()).decode("ascii")

        baseline_txt = (
            tb_rec["b2_audio_candidates"][0]
            if spec["baseline_source"] == "b2"
            else tb_rec["b1_transcribe1_top1"]
        )
        b3_cands: list[str] = list(tb_rec["b3_audiovisual_candidates"])[:3]
        notes: tuple[str, str, str] = spec["viseme_notes"]
        candidates = [
            {
                "id": f"cand_{idx}",
                "rank": idx,
                "text": text,
                "viseme_match_note": notes[idx - 1],
            }
            for idx, text in enumerate(b3_cands, start=1)
        ]

        # Exact, unmodified gemini-decision-2 outputs from Track-B (zero routing overrides, zero fake probabilities)
        b4_gate = tb_rec["b4_decision_gate"]
        conflict_noul = round(float(b4_gate["lip_audio_conflict"]), 4)
        neg_noul = round(float(b4_gate["negation_flip_risk"]), 4)
        raw_choice = str(b4_gate["routing_action"])
        raw_routing_conf = round(float(b4_gate["routing_confidence"]), 4)

        win = m_rec["primary_bilabial_window_ms"]
        scenarios.append(
            {
                "id": spec["id"],
                "title": spec["title"],
                "is_honesty_limit_case": bool(spec["is_honesty_limit_case"]),
                "context_note": spec["context_note"],
                "intended_meaning": m_rec["reference"],
                "audio_only_baseline": {
                    "transcript": baseline_txt,
                    "failure_mode": spec["failure_mode"],
                },
                "duration_ms": dur_ms,
                "bilabial_window_ms": [int(win[0]), int(win[1])],
                "kinematics": m_rec["kinematics"],
                "sample_audio_wav_b64": wav_b64,
                "mouth_strip_jpeg_b64": jpg_b64,
                "media_attribution": spec["media_attribution"],
                "precomputed_analysis": {
                    "session_nonce": f"demo_{spec['id']}",
                    "source": "recorded_real_capture",
                    "model_used": "gemini-3.5-flash-lite",
                    "decision_model_used": "gemini-decision-2",
                    "candidates": candidates,
                    "viseme_rationale": spec["viseme_rationale"].format(
                        risk=float(tb_rec["b4_risk_score"]),
                        tau=float(tb_rec["b4_oof_tau"]),
                    ),
                    "binary_repair_question": spec["binary_repair_question"],
                    "decision_gate": {
                        "lip_audio_conflict": {
                            "noul": conflict_noul,
                            "confidence": round(max(conflict_noul, 1.0 - conflict_noul), 4),
                        },
                        "negation_flip_risk": {
                            "noul": neg_noul,
                            "confidence": round(max(neg_noul, 1.0 - neg_noul), 4),
                        },
                        "routing_action": {
                            "choice": raw_choice,
                            "confidence": raw_routing_conf,
                            "probabilities": {},
                        },
                        "auto_voice_allowed": False,
                    },
                    "candidate_set_token": "offline_fixture_token",
                    "latency_ms": None,
                },
            }
        )

    out_json = json.dumps(scenarios, indent=2)
    BACKEND_ASSETS_PATH.write_text(out_json, encoding="utf-8")
    FRONTEND_ASSETS_PATH.write_text(out_json, encoding="utf-8")
    return scenarios


if __name__ == "__main__":
    built = build_real_demo_assets_from_track_b()
    print(f"Deterministically packaged {len(built)} zero-override Track-B starter scenarios.")
    for s in built:
        an = s["precomputed_analysis"]
        print(
            f"  {s['id']:30s} | routing={an['decision_gate']['routing_action']['choice']} "
            f"({an['decision_gate']['routing_action']['confidence']}) | cands={[c['text'] for c in an['candidates']]}"
        )
