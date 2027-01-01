"""Anti-leakage splits, TORGO filename/mic deduplication, contrast taggers, and deterministic SNR mixer."""

from __future__ import annotations

import hashlib
import math
import os
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from eval.metrics import normalize_text

# Regex for TORGO schema: speaker_session_mic_utt.wav (e.g. F01_Session1_head_0001.wav)
_TORGO_NAME_RE = re.compile(
    r"^(?P<speaker>[A-Za-z0-9]+)_(?P<session>[A-Za-z0-9]+)_(?P<mic>[A-Za-z0-9-]+)_(?P<utt>[A-Za-z0-9-]+)\.(?P<ext>wav|pos|WAV|POS)$"
)

NEGATION_WORDS = (
    "no",
    "not",
    "don't",
    "dont",
    "never",
    "can't",
    "cant",
    "won't",
    "wont",
    "without",
    "stop",
    "didn't",
    "didnt",
    "doesn't",
    "doesnt",
    "isn't",
    "isnt",
    "aren't",
    "arent",
    "wouldn't",
    "wouldnt",
    "shouldn't",
    "shouldnt",
    "couldn't",
    "couldnt",
)

_NEGATION_RE = re.compile(
    r"\b(?:" + "|".join(re.escape(w) for w in NEGATION_WORDS) + r")\b",
    flags=re.IGNORECASE,
)

# Kent (1989) phonetic contrast groups:
# - Intra-viseme (/p/ vs /b/ vs /m/): identical bilabial closure at 30 FPS (honesty limit).
# - Inter-viseme (/p/ vs /t/ vs /f/, /b/ vs /d/ vs /v/, /m/ vs /n/): visually distinct lip shapes.
INTRA_VISEME_PBM_SETS: tuple[frozenset[str], ...] = (
    frozenset({"pat", "bat", "mat"}),
    frozenset({"pie", "buy", "my"}),
    frozenset({"pea", "bee", "me"}),
    frozenset({"pin", "bin", "min"}),
    frozenset({"pit", "bit", "mit"}),
    frozenset({"pack", "back", "mac"}),
    frozenset({"pet", "bet", "met"}),
    frozenset({"park", "bark", "mark"}),
    frozenset({"pear", "bear", "mare"}),
    frozenset({"pan", "ban", "man"}),
    frozenset({"mop", "bop", "pop"}),
    frozenset({"pill", "bill", "mill"}),
    frozenset({"pay", "bay", "may"}),
)

INTER_VISEME_PTF_SETS: tuple[frozenset[str], ...] = (
    frozenset({"pat", "tat", "fat"}),
    frozenset({"pie", "tie", "fie"}),
    frozenset({"pan", "tan", "fan"}),
    frozenset({"pit", "tit", "fit"}),
    frozenset({"pea", "tea", "fee"}),
    frozenset({"pair", "tear", "fair"}),
    frozenset({"pear", "tear", "fair"}),
    frozenset({"pour", "tour", "four"}),
    frozenset({"bear", "dare", "fair"}),
    frozenset({"buy", "tie", "vie"}),
    frozenset({"more", "door", "four"}),
    frozenset({"move", "to", "food"}),
    frozenset({"water", "coffee"}),
)

_INTRA_WORDS = frozenset().union(*INTRA_VISEME_PBM_SETS)
_INTER_WORDS = frozenset().union(*INTER_VISEME_PTF_SETS)


@dataclass(frozen=True)
class TorgoUtteranceId:
    """Parsed components of a TORGO filename (`speaker_session_mic_utt.wav`)."""

    speaker_id: str
    session_id: str
    mic_type: str
    utterance_id: str
    extension: str

    @property
    def group_key(self) -> tuple[str, str, str]:
        """Deduplication key invariant across microphones."""
        return (self.speaker_id, self.session_id, self.utterance_id)


@dataclass(frozen=True)
class LosoFold:
    """One Leave-One-Speaker-Out evaluation fold with verified zero speaker overlap."""

    fold_index: int
    test_speaker: str
    train_speakers: tuple[str, ...]
    train_records: list[dict[str, Any]]
    test_records: list[dict[str, Any]]


def parse_torgo_filename(filename_or_path: str | os.PathLike[str]) -> TorgoUtteranceId:
    """Parse `speaker_session_mic_utt.wav` into structured fields."""
    name = Path(filename_or_path).name
    match = _TORGO_NAME_RE.match(name)
    if not match:
        raise ValueError(
            f"Filename '{name}' does not match TORGO schema '<speaker>_<session>_<mic>_<utt>.<wav|pos>'."
        )
    return TorgoUtteranceId(
        speaker_id=match.group("speaker"),
        session_id=match.group("session"),
        mic_type=match.group("mic"),
        utterance_id=match.group("utt"),
        extension=match.group("ext").lower(),
    )


def _extract_group_and_mic(record: dict[str, Any]) -> tuple[tuple[str, str, str], str]:
    """Resolve `(speaker_id, session_id, utterance_id)` and `mic_type` from a record."""
    if "filename" in record and record["filename"]:
        parsed = parse_torgo_filename(str(record["filename"]))
        return parsed.group_key, parsed.mic_type
    speaker = str(record.get("speaker_id", "")).strip()
    session = str(record.get("session_id", "Session1")).strip()
    utt = str(record.get("utterance_id") or record.get("utt_id") or "").strip()
    mic = str(record.get("mic_type") or "head").strip()
    if not speaker or not utt:
        raise ValueError(f"Record missing speaker_id/utterance_id or filename: {record.keys()}")
    return (speaker, session, utt), mic


def deduplicate_by_microphone(
    records: Sequence[dict[str, Any]],
    primary_mic: str = "head",
) -> list[dict[str, Any]]:
    """Group by `(speaker_id, session_id, utterance_id)` and keep one mic recording per utterance.

    Prefers `primary_mic` (case-insensitive exact or prefix match, e.g. 'head' matches 'headMic'),
    falling back deterministically to the lexicographically first mic_type.
    """
    grouped: dict[tuple[str, str, str], list[tuple[str, dict[str, Any]]]] = defaultdict(list)
    for rec in records:
        gkey, mic = _extract_group_and_mic(rec)
        grouped[gkey].append((mic, rec))

    primary_lower = primary_mic.lower()
    deduped: list[dict[str, Any]] = []
    for gkey in sorted(grouped.keys()):
        candidates = grouped[gkey]
        exact = [rec for mic, rec in candidates if mic.lower() == primary_lower]
        if exact:
            deduped.append(exact[0])
            continue
        prefixed = [rec for mic, rec in candidates if mic.lower().startswith(primary_lower)]
        if prefixed:
            deduped.append(prefixed[0])
            continue
        candidates_sorted = sorted(candidates, key=lambda item: item[0].lower())
        deduped.append(candidates_sorted[0][1])
    return deduped


def generate_loso_folds(
    records: Sequence[dict[str, Any]],
    max_folds: int | None = None,
) -> list[LosoFold]:
    """Generate Leave-One-Speaker-Out (LOSO) folds with strict 0.0% speaker and utterance overlap."""
    speakers = sorted({str(r["speaker_id"]) for r in records})
    if len(speakers) < 2:
        raise ValueError(f"Need at least 2 distinct speakers for LOSO, got {len(speakers)}.")

    target_speakers = speakers[:max_folds] if max_folds is not None else speakers
    folds: list[LosoFold] = []

    for idx, test_spk in enumerate(target_speakers):
        train_recs = [r for r in records if str(r["speaker_id"]) != test_spk]
        test_recs = [r for r in records if str(r["speaker_id"]) == test_spk]

        train_spk_set = {str(r["speaker_id"]) for r in train_recs}
        test_spk_set = {str(r["speaker_id"]) for r in test_recs}
        overlap = train_spk_set & test_spk_set
        assert not overlap, f"Speaker leakage detected in fold {idx}: {overlap}"

        train_utts = {_extract_group_and_mic(r)[0] for r in train_recs if "utterance_id" in r or "filename" in r}
        test_utts = {_extract_group_and_mic(r)[0] for r in test_recs if "utterance_id" in r or "filename" in r}
        assert train_utts.isdisjoint(test_utts), "Utterance-group leakage detected across LOSO fold!"

        folds.append(
            LosoFold(
                fold_index=idx,
                test_speaker=test_spk,
                train_speakers=tuple(sorted(train_spk_set)),
                train_records=train_recs,
                test_records=test_recs,
            )
        )
    return folds


def tag_prompt_overlap(
    test_records: Sequence[dict[str, Any]],
    train_records: Sequence[dict[str, Any]],
    text_key: str = "reference",
) -> list[dict[str, Any]]:
    """Tag whether each test utterance's normalized prompt appeared in `train_records` (arXiv:2411.00980v2)."""
    train_prompts = {normalize_text(str(r.get(text_key, ""))) for r in train_records}
    train_prompts.discard("")
    tagged: list[dict[str, Any]] = []
    for rec in test_records:
        norm = normalize_text(str(rec.get(text_key, "")))
        copy = dict(rec)
        copy["prompt_overlap"] = norm in train_prompts
        tagged.append(copy)
    return tagged


def tag_negation(text: str) -> dict[str, Any]:
    """Detect explicit negation/refusal markers (`no, not, don't, never, can't, won't, without, stop`)."""
    matches = [m.group(0).lower() for m in _NEGATION_RE.finditer(text or "")]
    return {
        "has_negation": len(matches) > 0,
        "matched_terms": matches,
    }


def tag_kent_minimal_pair(text: str) -> dict[str, Any]:
    """Tag Kent (1989) minimal-pair phonetic contrasts, splitting inter-viseme vs intra-viseme /p,b,m/."""
    tokens = normalize_text(text).split()
    intra_hits = [w for w in tokens if w in _INTRA_WORDS]
    inter_hits = [w for w in tokens if w in _INTER_WORDS]

    # Classify leading consonant viseme family for single-word or onset checks.
    onset_viseme = "other"
    if tokens:
        lead = tokens[0]
        if lead.startswith(("p", "b", "m")):
            onset_viseme = "bilabial_pbm"
        elif lead.startswith(("f", "v")):
            onset_viseme = "labiodental_fv"
        elif lead.startswith(("t", "d", "n", "s", "z")):
            onset_viseme = "alveolar_tdn"
        elif lead.startswith(("w", "u", "o")):
            onset_viseme = "rounded_wuo"

    contrast_type = "none"
    if intra_hits and inter_hits:
        contrast_type = "both"
    elif intra_hits:
        contrast_type = "intra_viseme_pbm"
    elif inter_hits:
        contrast_type = "inter_viseme_ptf"

    return {
        "is_kent_minimal_pair": bool(intra_hits or inter_hits),
        "contrast_type": contrast_type,
        "is_intra_viseme_pbm_honesty_limit": bool(intra_hits),
        "is_inter_viseme_contrast": bool(inter_hits),
        "matched_words": sorted(set(intra_hits + inter_hits)),
        "onset_viseme": onset_viseme,
    }


def mix_deterministic_noise(
    waveform: np.ndarray,
    sample_rate_hz: int,
    utt_id: str,
    snr_db: float | None,
) -> np.ndarray:
    """Add deterministic seeded room + periodic alarm noise at exact `snr_db`.

    Seed is `sha256(f"{utt_id}:{snr_db}")` so every evaluation arm sees bit-identical waveforms.
    """
    signal = np.asarray(waveform, dtype=np.float64)
    if signal.ndim != 1:
        raise ValueError(f"Expected 1D mono waveform, got shape {signal.shape}.")
    if snr_db is None or math.isinf(snr_db):
        return signal.copy()

    n_samples = len(signal)
    if n_samples == 0:
        return signal.copy()

    digest = hashlib.sha256(f"{utt_id}:{snr_db}".encode("utf-8")).digest()
    seed = int.from_bytes(digest[:8], "big")
    rng = np.random.default_rng(seed)

    # Room floor (band-shaped white/brown blend) + subtle 2.4 kHz modulated alert tone.
    white = rng.standard_normal(n_samples)
    brown = np.cumsum(white)
    brown = brown - np.mean(brown)
    if np.std(brown) > 1e-12:
        brown = brown / np.std(brown)

    t = np.arange(n_samples, dtype=np.float64) / float(sample_rate_hz)
    # Periodic room beep envelope (on for 180 ms every 1.0 s).
    beep_gate = ((t % 1.0) < 0.18).astype(np.float64)
    alarm_tone = beep_gate * (0.65 * np.sin(2.0 * math.pi * 2400.0 * t) + 0.35 * np.sin(2.0 * math.pi * 3100.0 * t))

    noise = 0.65 * white + 0.25 * brown + 0.20 * alarm_tone

    signal_rms = float(np.sqrt(np.mean(signal ** 2)))
    if signal_rms < 1e-12:
        signal_rms = 1e-3
    noise_rms = float(np.sqrt(np.mean(noise ** 2)))
    target_noise_rms = signal_rms / (10.0 ** (float(snr_db) / 20.0))
    scaled_noise = noise * (target_noise_rms / max(noise_rms, 1e-12))

    mixed = signal + scaled_noise
    return np.clip(mixed, -1.0, 1.0)
