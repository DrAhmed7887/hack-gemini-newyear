"""Unit tests for evaluation metrics, Wilson CIs, USOR, ECE/Brier, and OOF threshold calibration."""

from __future__ import annotations

import pytest

from eval.metrics import (
    compute_auto_accept_coverage,
    compute_ece_and_brier,
    compute_npr,
    compute_recall_at_3,
    compute_speaker_macro_wer,
    compute_usor,
    compute_usor_with_ci,
    compute_wer,
    evaluate_oof_calibration,
    fit_oof_threshold,
    normalize_text,
    wilson_ci,
)


def test_normalize_text_and_wer() -> None:
    assert normalize_text("Don’t move my chair — my heel hurts!") == "don't move my chair my heel hurts"
    assert compute_wer("Don't move my chair", "don't move my chair.") == 0.0
    assert compute_wer("Don't move my chair", "move my chair") == pytest.approx(0.25)
    assert compute_wer("", "") == 0.0
    assert compute_wer("", "extra") == 1.0
    assert compute_wer("hello", "") == 1.0


def test_speaker_macro_wer_unweighted_across_speakers() -> None:
    records = [
        {"speaker_id": "S1", "reference": "one two", "hypothesis": "one two"},  # S1 WER = 0.0
        {"speaker_id": "S1", "reference": "three four", "hypothesis": "three four"},
        {"speaker_id": "S2", "reference": "alpha beta", "hypothesis": "alpha gamma"},  # S2 WER = 0.5
    ]
    assert compute_speaker_macro_wer(records) == pytest.approx(0.25)


def test_recall_at_3_and_wilson_ci() -> None:
    assert compute_recall_at_3("Don't move my chair", ["Move my chair", "Don't move my chair!", "Stop"]) is True
    assert compute_recall_at_3("one two three four five six seven eight nine ten", ["one two three four five six seven eight nine eleven"]) is True  # F1 = 0.90
    assert compute_recall_at_3("Don't move my chair", ["Move my chair", "Coffee please"]) is False

    low, high = wilson_ci(8, 10)
    assert 0.45 < low < 0.80 < high < 0.98

    npr = compute_npr(
        [
            {"reference": "Don't move my chair", "hypothesis": "Don't move my chair"},
            {"reference": "Water, not coffee", "hypothesis": "Coffee please"},
            {"reference": "More pillows", "hypothesis": "More pillows"},
        ]
    )
    assert npr["k"] == 1
    assert npr["n"] == 2
    assert npr["rate"] == pytest.approx(0.5)


def test_usor_and_ece_brier() -> None:
    records = [
        {"reference": "Don't move", "hypothesis": "Move", "action": "accept"},  # silent overwrite
        {"reference": "Water, not coffee", "hypothesis": "Coffee", "action": "confirm"},  # blocked!
        {"reference": "More pillows", "hypothesis": "More pillows", "action": "accept"},  # correct
    ]
    assert compute_usor(records) == pytest.approx(1.0 / 3.0)

    ece, brier = compute_ece_and_brier([0.9, 0.1, 0.8, 0.2], [1, 0, 1, 0], n_bins=10)
    assert ece == pytest.approx(0.15)
    assert brier == pytest.approx(0.025)


def test_oof_threshold_fitting_never_uses_held_out_fold() -> None:
    # Train folds have errors at risk >= 0.40 -> tau should be <= 0.40.
    tau = fit_oof_threshold([0.1, 0.2, 0.45, 0.8], [0, 0, 1, 1], target_max_usor=0.05)
    assert 0.20 < tau <= 0.45

    folds = [
        {
            "fold_index": 0,
            "test_speaker": "S1",
            "train": [
                {"risk_score": 0.10, "is_error": 0},
                {"risk_score": 0.20, "is_error": 0},
                {"risk_score": 0.60, "is_error": 1},
                {"risk_score": 0.85, "is_error": 1},
            ],
            "test": [
                {"risk_score": 0.15, "is_error": 0},
                {"risk_score": 0.75, "is_error": 1},
            ],
        },
        {
            "fold_index": 1,
            "test_speaker": "S2",
            "train": [
                {"risk_score": 0.15, "is_error": 0},
                {"risk_score": 0.75, "is_error": 1},
            ],
            "test": [
                {"risk_score": 0.10, "is_error": 0},
                {"risk_score": 0.20, "is_error": 0},
                {"risk_score": 0.60, "is_error": 1},
                {"risk_score": 0.85, "is_error": 1},
            ],
        },
    ]
    res = evaluate_oof_calibration(folds, target_max_usor=0.05)
    assert res["n_evaluated"] == 6
    assert res["oof_usor"] == 0.0
    assert 0.0 <= res["oof_ece"] <= 1.0
    assert 0.0 <= res["oof_brier"] <= 1.0

    # Mutating held-out test fold values must NEVER alter fitted fold thresholds.
    mutated_folds = [
        {
            **folds[0],
            "test": [{"risk_score": 0.99, "is_error": 0}, {"risk_score": 0.01, "is_error": 1}],
        },
        folds[1],
    ]
    res_mutated = evaluate_oof_calibration(mutated_folds, target_max_usor=0.05)
    assert res_mutated["fold_thresholds"][0]["fitted_tau"] == res["fold_thresholds"][0]["fitted_tau"]
    assert "oof_auto_accept_coverage" in res
    assert "oof_usor_ci_95" in res


def test_fit_oof_threshold_regularized_fallback_keeps_positive_coverage() -> None:
    # Even the lowest risk score (0.10) is an error -> no positive-coverage tau satisfies usor <= 0.05.
    # Fallback must pick a positive-coverage threshold minimizing usor + 0.15 * (1 - coverage), not tau=0.
    scores = [0.10, 0.20, 0.30, 0.80, 0.90]
    errs = [1, 0, 0, 1, 1]
    tau = fit_oof_threshold(scores, errs, target_max_usor=0.05)
    assert tau > 0.30
    assert tau <= 0.80

    usor_ci = compute_usor_with_ci(
        [
            {"reference": "a", "hypothesis": "b", "action": "accept"},
            {"reference": "c", "hypothesis": "c", "action": "accept"},
            {"reference": "d", "hypothesis": "e", "action": "confirm"},
        ]
    )
    assert usor_ci["k"] == 1
    assert usor_ci["n"] == 3
    cov = compute_auto_accept_coverage(
        [{"action": "accept"}, {"action": "accept"}, {"action": "confirm"}]
    )
    assert cov == {"k": 2, "n": 3, "rate": pytest.approx(0.6667)}
