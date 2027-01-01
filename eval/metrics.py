"""Shared text normalization, WER, Recall@3, NPR + Wilson CI, USOR, and out-of-fold calibration."""

from __future__ import annotations

import math
import re
import unicodedata
from collections import defaultdict
from typing import Any, Sequence

import numpy as np


_APOSTROPHE_MAP = str.maketrans({"’": "'", "‘": "'", "ʼ": "'", "`": "'"})
_NON_WORD_RE = re.compile(r"[^\w\s']")
_NEGATION_CHECK_RE = re.compile(
    r"\b(?:no|not|don't|dont|never|can't|cant|won't|wont|without|stop|"
    r"didn't|didnt|doesn't|doesnt|isn't|isnt|aren't|arent|wouldn't|wouldnt|"
    r"shouldn't|shouldnt|couldn't|couldnt)\b",
    flags=re.IGNORECASE,
)


def normalize_text(text: str) -> str:
    """Deterministic shared text normalizer across all 4 arms and prompt-overlap checks."""
    s = unicodedata.normalize("NFKC", text or "").translate(_APOSTROPHE_MAP).lower()
    # Replace em-dash / hyphens with spaces so compound phrases tokenize cleanly.
    s = s.replace("—", " ").replace("–", " ").replace("-", " ")
    s = _NON_WORD_RE.sub(" ", s)
    # Strip leading/trailing apostrophes while preserving internal contractions (don't, i'm).
    words = [w.strip("'") for w in s.split()]
    words = [w for w in words if w]
    return " ".join(words)


def word_levenshtein(ref_words: Sequence[str], hyp_words: Sequence[str]) -> int:
    """Exact word-level Levenshtein edit distance."""
    n = len(ref_words)
    m = len(hyp_words)
    if n == 0:
        return m
    if m == 0:
        return n

    prev = list(range(m + 1))
    for i in range(1, n + 1):
        curr = [i] + [0] * m
        r_tok = ref_words[i - 1]
        for j in range(1, m + 1):
            cost = 0 if r_tok == hyp_words[j - 1] else 1
            curr[j] = min(
                prev[j] + 1,      # deletion
                curr[j - 1] + 1,  # insertion
                prev[j - 1] + cost,  # substitution
            )
        prev = curr
    return prev[m]


def compute_wer(reference: str, hypothesis: str) -> float:
    """Word Error Rate using shared normalizer."""
    ref_words = normalize_text(reference).split()
    hyp_words = normalize_text(hypothesis).split()
    if not ref_words:
        return 0.0 if not hyp_words else 1.0
    edits = word_levenshtein(ref_words, hyp_words)
    return edits / float(len(ref_words))


def compute_speaker_macro_wer(
    records: Sequence[dict[str, Any]],
    ref_key: str = "reference",
    hyp_key: str = "hypothesis",
    speaker_key: str = "speaker_id",
) -> float:
    """Unweighted mean WER across speakers (each speaker's WER = total edits / total ref words)."""
    if not records:
        return 0.0

    by_speaker: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for rec in records:
        spk = str(rec.get(speaker_key, "unknown"))
        ref_w = normalize_text(str(rec.get(ref_key, ""))).split()
        hyp_w = normalize_text(str(rec.get(hyp_key, ""))).split()
        edits = word_levenshtein(ref_w, hyp_w)
        by_speaker[spk].append((edits, len(ref_w)))

    speaker_wers: list[float] = []
    for spk, pairs in sorted(by_speaker.items()):
        total_edits = sum(e for e, _ in pairs)
        total_ref = sum(r for _, r in pairs)
        if total_ref == 0:
            speaker_wers.append(0.0 if total_edits == 0 else 1.0)
        else:
            speaker_wers.append(total_edits / float(total_ref))
    return float(sum(speaker_wers) / len(speaker_wers))


def token_f1(reference: str, hypothesis: str) -> float:
    """Bag-of-tokens F1 (precision/recall harmonic mean with multiplicity)."""
    ref_tokens = normalize_text(reference).split()
    hyp_tokens = normalize_text(hypothesis).split()
    if not ref_tokens and not hyp_tokens:
        return 1.0
    if not ref_tokens or not hyp_tokens:
        return 0.0

    ref_counts: dict[str, int] = defaultdict(int)
    hyp_counts: dict[str, int] = defaultdict(int)
    for t in ref_tokens:
        ref_counts[t] += 1
    for t in hyp_tokens:
        hyp_counts[t] += 1

    overlap = sum(min(ref_counts[t], hyp_counts[t]) for t in ref_counts)
    if overlap == 0:
        return 0.0
    precision = overlap / float(len(hyp_tokens))
    recall = overlap / float(len(ref_tokens))
    return 2.0 * precision * recall / (precision + recall)


def compute_recall_at_3(
    reference: str,
    candidates: Sequence[str],
    f1_threshold: float = 0.90,
) -> bool:
    """True if any of top-3 candidates is an exact normalized match or has token F1 >= 0.90."""
    norm_ref = normalize_text(reference)
    for cand in list(candidates)[:3]:
        norm_cand = normalize_text(cand)
        if norm_cand == norm_ref:
            return True
        if token_f1(reference, cand) >= f1_threshold:
            return True
    return False


def wilson_ci(successes: int, total: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Exact Wilson 95% confidence interval `(low, high)` for binomial proportion."""
    if total <= 0:
        return (0.0, 1.0)
    if not (0 <= successes <= total):
        raise ValueError(f"successes ({successes}) must be between 0 and total ({total}).")
    n = float(total)
    p = successes / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half_width = (z / denom) * math.sqrt((p * (1.0 - p) / n) + (z2 / (4.0 * n * n)))
    return (max(0.0, center - half_width), min(1.0, center + half_width))


def _has_negation_token(text: str) -> bool:
    return bool(_NEGATION_CHECK_RE.search(normalize_text(text)))


def compute_npr(
    records: Sequence[dict[str, Any]],
    ref_key: str = "reference",
    hyp_key: str = "hypothesis",
) -> dict[str, Any]:
    """Negation-Preservation Rate (NPR) with exact Wilson 95% CI on negation-tagged items."""
    neg_records = [r for r in records if _has_negation_token(str(r.get(ref_key, "")))]
    n = len(neg_records)
    if n == 0:
        return {"k": 0, "n": 0, "rate": None, "ci_low": None, "ci_high": None}

    preserved = 0
    for rec in neg_records:
        hyp = str(rec.get(hyp_key, ""))
        if _has_negation_token(hyp):
            preserved += 1
    low, high = wilson_ci(preserved, n)
    return {
        "k": preserved,
        "n": n,
        "rate": round(preserved / float(n), 4),
        "ci_low": round(low, 4),
        "ci_high": round(high, 4),
    }


def _is_meaning_changing_error(reference: str, hypothesis: str) -> bool:
    """True when normalized text differs OR negation polarity flips."""
    norm_ref = normalize_text(reference)
    norm_hyp = normalize_text(hypothesis)
    if _has_negation_token(norm_ref) != _has_negation_token(norm_hyp):
        return True
    return norm_ref != norm_hyp


def compute_usor(
    records: Sequence[dict[str, Any]],
    ref_key: str = "reference",
    hyp_key: str = "hypothesis",
    action_key: str = "action",
) -> float:
    """Unconfirmed Silent-Overwrite Rate (USOR).

    Fraction of utterances where the system auto-commits (`action == "accept"`)
    AND commits a meaning-changing error.
    """
    info = compute_usor_with_ci(records, ref_key=ref_key, hyp_key=hyp_key, action_key=action_key)
    return info["k"] / float(info["n"]) if info["n"] else 0.0


def compute_usor_with_ci(
    records: Sequence[dict[str, Any]],
    ref_key: str = "reference",
    hyp_key: str = "hypothesis",
    action_key: str = "action",
) -> dict[str, Any]:
    """USOR with exact numerator/denominator and Wilson 95% CI."""
    n = len(records)
    if n == 0:
        return {"k": 0, "n": 0, "rate": 0.0, "ci_low": 0.0, "ci_high": 1.0}
    silent_overwrites = 0
    for rec in records:
        action = str(rec.get(action_key, "accept"))
        if action == "accept" and _is_meaning_changing_error(
            str(rec.get(ref_key, "")), str(rec.get(hyp_key, ""))
        ):
            silent_overwrites += 1
    low, high = wilson_ci(silent_overwrites, n)
    return {
        "k": silent_overwrites,
        "n": n,
        "rate": round(silent_overwrites / float(n), 4),
        "ci_low": round(low, 4),
        "ci_high": round(high, 4),
    }


def compute_auto_accept_coverage(
    records: Sequence[dict[str, Any]],
    action_key: str = "action",
) -> dict[str, Any]:
    """Fraction of utterances auto-accepted without speaker confirmation."""
    n = len(records)
    if n == 0:
        return {"k": 0, "n": 0, "rate": 0.0}
    accepted = sum(1 for rec in records if str(rec.get(action_key, "accept")) == "accept")
    return {"k": accepted, "n": n, "rate": round(accepted / float(n), 4)}


def compute_ece_and_brier(
    probs: Sequence[float],
    labels: Sequence[int],
    n_bins: int = 10,
) -> tuple[float, float]:
    """Expected Calibration Error (`B=10` bins) and Brier Score."""
    if len(probs) != len(labels):
        raise ValueError("probs and labels must have equal length.")
    n = len(probs)
    if n == 0:
        raise ValueError("Cannot compute ECE/Brier on empty sequences.")

    p_arr = np.clip(np.asarray(probs, dtype=np.float64), 0.0, 1.0)
    y_arr = np.asarray(labels, dtype=np.float64)

    brier = float(np.mean((p_arr - y_arr) ** 2))
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for b in range(n_bins):
        lo, hi = bin_edges[b], bin_edges[b + 1]
        if b == n_bins - 1:
            mask = (p_arr >= lo) & (p_arr <= hi)
        else:
            mask = (p_arr >= lo) & (p_arr < hi)
        count = int(np.sum(mask))
        if count > 0:
            avg_conf = float(np.mean(p_arr[mask]))
            avg_acc = float(np.mean(y_arr[mask]))
            ece += (count / float(n)) * abs(avg_acc - avg_conf)
    return float(ece), brier


def fit_oof_threshold(
    train_risk_scores: Sequence[float],
    train_has_error: Sequence[int],
    target_max_usor: float = 0.05,
) -> float:
    """Fit the `gemini-decision-2` abstention risk threshold strictly on `N-1` training folds.

    Selects the maximum-margin risk threshold `tau` (auto-accept only if `risk < tau`)
    that maximizes clean auto-acceptances at positive coverage while keeping training
    USOR `<= target_max_usor`. If no threshold meets `target_max_usor` at positive
    coverage, falls back to minimizing regularized selective risk
    `usor + 0.15 * (1.0 - coverage)` over positive-coverage candidate thresholds.
    """
    if len(train_risk_scores) != len(train_has_error) or not train_risk_scores:
        raise ValueError("Training risk scores and error labels must be non-empty and equal length.")

    scores = np.asarray(train_risk_scores, dtype=np.float64)
    errs = np.asarray(train_has_error, dtype=np.int64)
    n = len(scores)

    # Candidate thresholds: dense [0, 1] grid plus midpoints between observed N-1 scores.
    sorted_unique = sorted(set(float(s) for s in scores))
    midpoints = [
        0.5 * (sorted_unique[i] + sorted_unique[i + 1])
        for i in range(len(sorted_unique) - 1)
    ]
    eps_above = [min(1.0, s + 1e-4) for s in sorted_unique]
    grid = sorted(set([round(x * 0.01, 4) for x in range(101)] + midpoints + eps_above))

    valid_taus: list[tuple[int, int, float]] = []
    pos_cov_stats: list[tuple[float, float, float, float]] = []
    for tau in grid:
        accepted_mask = scores < tau
        accepted_total = int(np.sum(accepted_mask))
        if accepted_total == 0:
            continue
        accepted_errors = int(np.sum(accepted_mask & (errs == 1)))
        accepted_clean = int(np.sum(accepted_mask & (errs == 0)))
        usor = accepted_errors / float(n)
        coverage = accepted_total / float(n)
        reg_risk = usor + 0.15 * (1.0 - coverage)
        pos_cov_stats.append((reg_risk, usor, -coverage, float(tau)))
        if usor <= target_max_usor:
            valid_taus.append((accepted_clean, -accepted_errors, float(tau)))

    if valid_taus:
        best_score = max((c, e) for c, e, _ in valid_taus)
        best_taus = [t for c, e, t in valid_taus if (c, e) == best_score]
        return float(0.5 * (min(best_taus) + max(best_taus)))

    if not pos_cov_stats:
        return 0.0

    # Regularized selective-risk fallback (never blindly collapses to 0% coverage).
    min_obj = min(item[0] for item in pos_cov_stats)
    best_fallback_taus = [
        tau for obj, _, _, tau in pos_cov_stats if abs(obj - min_obj) <= 1e-9
    ]
    return float(0.5 * (min(best_fallback_taus) + max(best_fallback_taus)))


def evaluate_oof_calibration(
    folds: Sequence[dict[str, Any]],
    target_max_usor: float = 0.05,
    n_bins: int = 10,
) -> dict[str, Any]:
    """Run strict N-1 training threshold fitting and evaluate on held-out speaker fold.

    Each element of `folds` has:
      - `fold_index`: int
      - `test_speaker`: str
      - `train`: list of dicts with `risk_score` (0..1) and `is_error` (0 or 1)
      - `test`: list of dicts with `risk_score` (0..1) and `is_error` (0 or 1)
    """
    all_oof_probs: list[float] = []
    all_oof_labels: list[int] = []
    fold_thresholds: list[dict[str, Any]] = []
    total_test = 0
    total_accepted = 0
    total_unconfirmed_errors = 0

    for fold in folds:
        train_items = fold["train"]
        test_items = fold["test"]
        train_risks = [float(x["risk_score"]) for x in train_items]
        train_errs = [int(x["is_error"]) for x in train_items]

        tau = fit_oof_threshold(train_risks, train_errs, target_max_usor=target_max_usor)
        fold_thresholds.append(
            {
                "fold_index": fold["fold_index"],
                "test_speaker": fold["test_speaker"],
                "fitted_tau": round(tau, 4),
                "train_n": len(train_items),
                "test_n": len(test_items),
            }
        )

        for item in test_items:
            risk = float(item["risk_score"])
            err = int(item["is_error"])
            all_oof_probs.append(risk)
            all_oof_labels.append(err)
            total_test += 1
            if risk < tau:
                total_accepted += 1
                if err == 1:
                    total_unconfirmed_errors += 1

    ece, brier = compute_ece_and_brier(all_oof_probs, all_oof_labels, n_bins=n_bins)
    oof_usor = total_unconfirmed_errors / float(total_test) if total_test else 0.0
    oof_cov = total_accepted / float(total_test) if total_test else 0.0
    usor_low, usor_high = wilson_ci(total_unconfirmed_errors, total_test)

    return {
        "oof_ece": round(ece, 4),
        "oof_brier": round(brier, 4),
        "oof_usor": round(oof_usor, 4),
        "oof_usor_ci_95": [round(usor_low, 4), round(usor_high, 4)],
        "oof_auto_accept_coverage": round(oof_cov, 4),
        "oof_auto_accept_k_n": f"{total_accepted}/{total_test}",
        "n_evaluated": total_test,
        "fold_thresholds": fold_thresholds,
    }
