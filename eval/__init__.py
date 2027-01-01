"""Zero-leakage offline evaluation suite for Say It My Way."""

from eval.ag500_pos import extract_lip_kinematics_from_ema, parse_ag500_pos
from eval.anti_leakage import (
    TorgoUtteranceId,
    deduplicate_by_microphone,
    generate_loso_folds,
    mix_deterministic_noise,
    parse_torgo_filename,
    tag_kent_minimal_pair,
    tag_negation,
    tag_prompt_overlap,
)
from eval.metrics import (
    compute_ece_and_brier,
    compute_npr,
    compute_recall_at_3,
    compute_speaker_macro_wer,
    compute_usor,
    compute_wer,
    evaluate_oof_calibration,
    fit_oof_threshold,
    normalize_text,
    token_f1,
    wilson_ci,
    word_levenshtein,
)

__all__ = [
    "TorgoUtteranceId",
    "compute_ece_and_brier",
    "compute_npr",
    "compute_recall_at_3",
    "compute_speaker_macro_wer",
    "compute_usor",
    "compute_wer",
    "deduplicate_by_microphone",
    "evaluate_oof_calibration",
    "extract_lip_kinematics_from_ema",
    "fit_oof_threshold",
    "generate_loso_folds",
    "mix_deterministic_noise",
    "normalize_text",
    "parse_ag500_pos",
    "parse_torgo_filename",
    "tag_kent_minimal_pair",
    "tag_negation",
    "tag_prompt_overlap",
    "token_f1",
    "wilson_ci",
    "word_levenshtein",
]
