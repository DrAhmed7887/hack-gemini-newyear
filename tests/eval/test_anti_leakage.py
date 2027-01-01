"""Unit tests for TORGO deduplication, LOSO anti-leakage, taggers, and SNR noise mixing."""

from __future__ import annotations

import numpy as np
import pytest

from eval.anti_leakage import (
    deduplicate_by_microphone,
    generate_loso_folds,
    mix_deterministic_noise,
    parse_torgo_filename,
    tag_kent_minimal_pair,
    tag_negation,
    tag_prompt_overlap,
)


def test_parse_torgo_filename_valid_and_invalid() -> None:
    parsed = parse_torgo_filename("/some/dir/F01_Session1_head_0042.wav")
    assert parsed.speaker_id == "F01"
    assert parsed.session_id == "Session1"
    assert parsed.mic_type == "head"
    assert parsed.utterance_id == "0042"
    assert parsed.group_key == ("F01", "Session1", "0042")

    with pytest.raises(ValueError, match="does not match TORGO schema"):
        parse_torgo_filename("bad_file.wav")


def test_deduplicate_by_microphone_keeps_head_and_prevents_split() -> None:
    records = [
        {"filename": "F01_Session1_arrayMic_0001.wav", "speaker_id": "F01", "reference": "pat"},
        {"filename": "F01_Session1_head_0001.wav", "speaker_id": "F01", "reference": "pat"},
        {"filename": "F01_Session1_arrayMic_0002.wav", "speaker_id": "F01", "reference": "no"},
        {"filename": "M01_Session1_headMic_0001.wav", "speaker_id": "M01", "reference": "water"},
        {"filename": "M01_Session1_arrayMic_0001.wav", "speaker_id": "M01", "reference": "water"},
    ]
    deduped = deduplicate_by_microphone(records, primary_mic="head")
    assert len(deduped) == 3
    mics = [parse_torgo_filename(r["filename"]).mic_type for r in deduped]
    assert mics == ["head", "arrayMic", "headMic"]

    # Dict-record deduplication without explicit filename
    dict_recs = [
        {"speaker_id": "S1", "session_id": "1", "utterance_id": "u1", "mic_type": "array"},
        {"speaker_id": "S1", "session_id": "1", "utterance_id": "u1", "mic_type": "head"},
    ]
    dict_deduped = deduplicate_by_microphone(dict_recs, primary_mic="head")
    assert len(dict_deduped) == 1
    assert dict_deduped[0]["mic_type"] == "head"


def test_generate_loso_folds_zero_speaker_overlap() -> None:
    speakers = ["F01", "F03", "F04", "M01", "M02", "M03", "M04", "M05"]
    records = []
    for spk in speakers:
        for utt in ("0001", "0002"):
            records.append(
                {
                    "filename": f"{spk}_Session1_head_{utt}.wav",
                    "speaker_id": spk,
                    "session_id": "Session1",
                    "utterance_id": utt,
                    "reference": "don't move",
                }
            )

    folds = generate_loso_folds(records)
    assert len(folds) == 8
    for fold in folds:
        train_spks = {r["speaker_id"] for r in fold.train_records}
        test_spks = {r["speaker_id"] for r in fold.test_records}
        assert train_spks.isdisjoint(test_spks)
        assert test_spks == {fold.test_speaker}
        assert len(fold.train_records) == 14
        assert len(fold.test_records) == 2


def test_prompt_overlap_and_negation_taggers() -> None:
    train = [{"reference": "Don't move my chair."}]
    test = [
        {"reference": "don't move my chair"},
        {"reference": "Water, not coffee"},
        {"reference": "More pillows please"},
    ]
    tagged = tag_prompt_overlap(test, train)
    assert tagged[0]["prompt_overlap"] is True
    assert tagged[1]["prompt_overlap"] is False

    assert tag_negation("Don't move my chair")["has_negation"] is True
    assert tag_negation("Water, not coffee")["has_negation"] is True
    assert tag_negation("Without sugar, stop")["has_negation"] is True
    assert tag_negation("Can't breathe, never mind")["has_negation"] is True
    assert tag_negation("More pillows please")["has_negation"] is False


def test_kent_minimal_pair_splits_inter_and_intra_viseme() -> None:
    intra = tag_kent_minimal_pair("pat")
    assert intra["is_kent_minimal_pair"] is True
    assert intra["is_intra_viseme_pbm_honesty_limit"] is True
    assert intra["onset_viseme"] == "bilabial_pbm"

    inter = tag_kent_minimal_pair("fat")
    assert inter["is_kent_minimal_pair"] is True
    assert inter["is_inter_viseme_contrast"] is True
    assert inter["is_intra_viseme_pbm_honesty_limit"] is False
    assert inter["onset_viseme"] == "labiodental_fv"


def test_mix_deterministic_noise_reproducibility_and_snr() -> None:
    sr = 16000
    t = np.linspace(0.0, 1.0, sr, endpoint=False)
    clean = 0.25 * np.sin(2.0 * np.pi * 220.0 * t)

    noisy_a = mix_deterministic_noise(clean, sr, utt_id="utt_001", snr_db=5.0)
    noisy_b = mix_deterministic_noise(clean, sr, utt_id="utt_001", snr_db=5.0)
    noisy_other = mix_deterministic_noise(clean, sr, utt_id="utt_002", snr_db=5.0)
    clean_out = mix_deterministic_noise(clean, sr, utt_id="utt_001", snr_db=None)

    np.testing.assert_allclose(noisy_a, noisy_b)
    assert not np.allclose(noisy_a, noisy_other)
    np.testing.assert_allclose(clean_out, clean)
