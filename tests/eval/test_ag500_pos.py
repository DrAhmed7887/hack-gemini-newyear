"""Unit tests for the pure-Python Carstens AG500 .pos articulatory parser."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from eval.ag500_pos import extract_lip_kinematics_from_ema, parse_ag500_pos


def _make_synthetic_pos_bytes(
    n_frames: int = 200,
    sample_rate_hz: float = 200.0,
    closure_windows_s: tuple[tuple[float, float], ...] = ((0.20, 0.34), (0.65, 0.77)),
) -> bytes:
    """Create headerless little-endian float32 AG500 buffer (n_frames, 12, 7)."""
    arr = np.zeros((n_frames, 12, 7), dtype="<f4")
    # Upper lip (ch 0) stationary near y=10 mm, z=0; lower lip (ch 1) moves to create bilabial seals.
    arr[:, 0, 1] = 10.0
    t = np.arange(n_frames, dtype=np.float32) / float(sample_rate_hz)
    # Default open lip position (12 mm aperture: LL y = -2 mm).
    ll_y = np.full(n_frames, -2.0, dtype=np.float32)
    for start_s, end_s in closure_windows_s:
        mask = (t >= start_s) & (t <= end_s)
        ll_y[mask] = 9.8  # aperture drops to 0.2 mm -> bilabial seal
    arr[:, 1, 1] = ll_y
    return arr.tobytes()


def test_parse_ag500_pos_bytes_and_file(tmp_path: Path) -> None:
    raw = _make_synthetic_pos_bytes(n_frames=60)
    assert len(raw) == 60 * 336

    arr_from_bytes = parse_ag500_pos(raw)
    assert arr_from_bytes.shape == (60, 12, 7)
    assert arr_from_bytes.dtype == np.float32

    pos_file = tmp_path / "sample.pos"
    pos_file.write_bytes(raw)
    arr_from_path = parse_ag500_pos(pos_file)
    np.testing.assert_allclose(arr_from_path, arr_from_bytes)


def test_parse_ag500_pos_rejects_invalid_lengths() -> None:
    with pytest.raises(ValueError, match="empty"):
        parse_ag500_pos(b"")

    bad_bytes = b"\x00" * 337  # not divisible by 336
    with pytest.raises(ValueError, match="not divisible by 336"):
        parse_ag500_pos(bad_bytes)

    with pytest.raises(ValueError, match="positive"):
        parse_ag500_pos(b"\x00" * 336, num_channels=0)


def test_extract_lip_kinematics_detects_bilabial_closures_and_schema() -> None:
    # 1.0s at 200 Hz with a 140 ms closure (0.20..0.34) and a 120 ms closure (0.65..0.77)
    raw = _make_synthetic_pos_bytes(
        n_frames=200,
        sample_rate_hz=200.0,
        closure_windows_s=((0.20, 0.34), (0.65, 0.77)),
    )
    pos = parse_ag500_pos(raw)
    kin = extract_lip_kinematics_from_ema(pos, sample_rate_hz=200.0, ul_channel=0, ll_channel=1)

    assert kin["fps"] == 30
    assert kin["frame_count"] == 30
    assert kin["bilabial_closure_count"] == 2
    assert 130 <= kin["longest_bilabial_seal_ms"] <= 160
    assert 0.9 <= kin["mouth_close_peak"] <= 1.0
    assert 0.9 <= kin["jaw_open_peak"] <= 1.0
    assert len(kin["frames"]) == 30
    assert set(kin["frames"][0].keys()) == {"t_ms", "mouth_close", "jaw_open", "lip_aperture"}


def test_extract_lip_kinematics_validates_inputs() -> None:
    valid = np.zeros((10, 12, 7), dtype=np.float32)
    with pytest.raises(ValueError, match="out of bounds"):
        extract_lip_kinematics_from_ema(valid, ul_channel=0, ll_channel=15)
    with pytest.raises(ValueError, match="positive"):
        extract_lip_kinematics_from_ema(valid, sample_rate_hz=-10.0)


def test_extract_lip_kinematics_flat_signal_returns_zero_closures() -> None:
    arr = np.zeros((30, 12, 7), dtype=np.float32)
    arr[:, 0, 1] = 10.0
    arr[:, 1, 1] = 2.0  # constant 8 mm aperture
    kin = extract_lip_kinematics_from_ema(arr, sample_rate_hz=100.0)
    assert kin["bilabial_closure_count"] == 0
    assert kin["longest_bilabial_seal_ms"] == 0
    assert kin["mouth_close_peak"] == 0.0
