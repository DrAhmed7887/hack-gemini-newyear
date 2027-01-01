"""Schema, anti-leakage provenance, and zero-raw-audio repo scan tests for eval/results/."""

from __future__ import annotations

import json
from pathlib import Path

from eval.ag500_pos import extract_lip_kinematics_from_ema, parse_ag500_pos
from eval.run_ablation import _synthesize_viseme_pos_bytes

REPO_ROOT = Path(__file__).resolve().parents[2]
SUMMARY_PATH = REPO_ROOT / "eval" / "results" / "benchmark_summary.json"
REPORT_PATH = REPO_ROOT / "eval" / "results" / "ablation_report.md"


def test_benchmark_summary_json_matches_contract() -> None:
    assert SUMMARY_PATH.exists(), f"Missing {SUMMARY_PATH}; run `python -m eval.run_ablation`."
    data = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))

    for key in (
        "generated_at",
        "citation_torgo",
        "citation_cremad",
        "protocol",
        "arms",
        "intra_viseme_honesty_note",
    ):
        assert key in data, f"Missing top-level key: {key}"

    assert "Rudzicz" in data["citation_torgo"]
    assert "Cao" in data["citation_cremad"]

    proto = data["protocol"]
    assert proto["speaker_overlap_pct"] == 0.0
    assert proto["mic_deduplicated"] is True
    assert proto["out_of_fold_calibration"] is True
    assert proto["raw_patient_files_committed"] == 0
    assert 24 <= proto["utterance_count"] <= 32
    assert proto["speaker_count"] >= 6

    arms = data["arms"]
    assert len(arms) == 4
    expected_arm_keys = {
        "arm_id",
        "label",
        "speaker_macro_wer",
        "recall_at_3",
        "negation_preservation_rate",
        "unconfirmed_silent_overwrite_rate",
        "oof_ece",
        "oof_brier",
        "latency_p50_ms",
        "latency_p95_ms",
    }
    for arm in arms:
        assert expected_arm_keys.issubset(arm.keys())
        assert 0.0 <= arm["recall_at_3"] <= 1.0
        assert 0.0 <= arm["unconfirmed_silent_overwrite_rate"] <= 1.0
        assert arm["latency_p50_ms"] > 0
        assert arm["latency_p95_ms"] >= arm["latency_p50_ms"]

    arm4 = arms[-1]
    assert arm4["arm_id"] == "arm4_say_it_my_way"
    assert arm4["oof_ece"] is not None and 0.0 <= arm4["oof_ece"] <= 1.0
    assert arm4["oof_brier"] is not None and 0.0 <= arm4["oof_brier"] <= 1.0


def test_ablation_report_markdown_has_citations_and_honesty_section() -> None:
    assert REPORT_PATH.exists(), f"Missing {REPORT_PATH}; run `python -m eval.run_ablation`."
    text = REPORT_PATH.read_text(encoding="utf-8")
    assert "Rudzicz" in text
    assert "2512.17474v2" in text
    assert "2411.00980v2" in text
    assert "Intra-Viseme" in text
    assert "| Arm |" in text


def test_viseme_pos_synthesis_is_invariant_across_pbm_homophenes() -> None:
    """Prove /p, b, m/ minimal pairs yield identical AG500 lip kinematics (zero text leakage)."""
    b_pat = _synthesize_viseme_pos_bytes("pat", 2.0)
    b_bat = _synthesize_viseme_pos_bytes("bat", 2.0)
    b_mat = _synthesize_viseme_pos_bytes("mat", 2.0)
    assert b_pat == b_bat == b_mat

    kin = extract_lip_kinematics_from_ema(parse_ag500_pos(b_pat), sample_rate_hz=200.0)
    assert kin["bilabial_closure_count"] >= 1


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
        if path.suffix.lower() in {".wav", ".pos"}:
            if not any(path.is_relative_to(pref) for pref in allowed_prefixes):
                leaked.append(str(path.relative_to(REPO_ROOT)))
    assert leaked == [], f"Found raw .wav/.pos files outside gitignored cache: {leaked}"
