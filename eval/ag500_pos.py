"""Pure-Python Carstens AG500 V001 (.pos) articulatory parser and lip kinematics extractor."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np


def parse_ag500_pos(
    raw_bytes_or_path: bytes | bytearray | memoryview | str | os.PathLike[str],
    num_channels: int = 12,
    values_per_channel: int = 7,
) -> np.ndarray:
    """Parse headerless Carstens AG500 V001 EMA .pos binary -> (frames, channels, 7) float32.

    Each frame is `num_channels * values_per_channel * 4` bytes (336 bytes for 12x7).
    Raises ValueError if payload is empty or byte length is not divisible by frame size.
    """
    if num_channels <= 0 or values_per_channel <= 0:
        raise ValueError("num_channels and values_per_channel must be positive integers.")

    if isinstance(raw_bytes_or_path, (str, os.PathLike)):
        path = Path(raw_bytes_or_path)
        raw = path.read_bytes()
        label = str(path)
    elif isinstance(raw_bytes_or_path, (bytes, bytearray, memoryview)):
        raw = bytes(raw_bytes_or_path)
        label = "<bytes>"
    else:
        raise TypeError(f"Unsupported input type for AG500 .pos parser: {type(raw_bytes_or_path).__name__}")

    bytes_per_sample = num_channels * values_per_channel * 4  # 336 bytes default
    n_bytes = len(raw)
    if n_bytes == 0:
        raise ValueError(f"{label}: empty AG500 .pos payload (0 bytes).")
    if n_bytes % bytes_per_sample != 0:
        raise ValueError(
            f"{label}: {n_bytes} bytes not divisible by {bytes_per_sample} "
            f"({num_channels} channels x {values_per_channel} float32 values)."
        )

    n_frames = n_bytes // bytes_per_sample
    data = np.frombuffer(raw, dtype="<f4", count=n_frames * num_channels * values_per_channel)
    return data.reshape((n_frames, num_channels, values_per_channel)).copy()


def _detect_bilabial_closures(
    aperture: np.ndarray,
    closing_velocity: np.ndarray,
    sample_rate_hz: float,
) -> list[tuple[int, int]]:
    """Detect contiguous bilabial seal intervals (start_idx, end_idx inclusive)."""
    n_frames = len(aperture)
    if n_frames < 3:
        return []

    ap_min = float(np.min(aperture))
    ap_max = float(np.max(aperture))
    span = ap_max - ap_min
    if span < 1e-3:
        return []

    # Bottom 22% of the speaker's aperture range marks bilabial approximation/seal.
    close_thresh = ap_min + 0.22 * span
    below = aperture <= close_thresh

    raw_intervals: list[tuple[int, int]] = []
    in_run = False
    start_idx = 0
    for idx, flag in enumerate(below):
        if flag and not in_run:
            in_run = True
            start_idx = idx
        elif not flag and in_run:
            raw_intervals.append((start_idx, idx - 1))
            in_run = False
    if in_run:
        raw_intervals.append((start_idx, n_frames - 1))

    if not raw_intervals:
        return []

    # Merge micro-gaps shorter than 35 ms.
    max_gap_frames = max(1, int(round(0.035 * sample_rate_hz)))
    merged: list[tuple[int, int]] = [raw_intervals[0]]
    for s, e in raw_intervals[1:]:
        prev_s, prev_e = merged[-1]
        if s - prev_e - 1 <= max_gap_frames:
            merged[-1] = (prev_s, e)
        else:
            merged.append((s, e))

    # Filter out boundary-flat noise: require >= 20 ms seal OR local minimum with preceding closing velocity.
    min_seal_frames = max(1, int(round(0.020 * sample_rate_hz)))
    valid: list[tuple[int, int]] = []
    for s, e in merged:
        dur_frames = e - s + 1
        lookback_start = max(0, s - max(2, int(round(0.080 * sample_rate_hz))))
        preceding_vel = float(np.max(closing_velocity[lookback_start : e + 1]))
        if dur_frames >= min_seal_frames and preceding_vel > 0.0:
            valid.append((s, e))
    return valid


def extract_lip_kinematics_from_ema(
    pos_array: np.ndarray,
    sample_rate_hz: float = 200.0,
    ul_channel: int = 0,
    ll_channel: int = 1,
) -> dict[str, Any]:
    """Extract 3D Euclidean upper-lower lip aperture, bilabial seals, and 30-FPS summary features.

    Args:
        pos_array: Float array of shape (frames, channels, >=3) from `parse_ag500_pos`.
        sample_rate_hz: Sampling rate of the EMA stream (typically 200 Hz or 100 Hz).
        ul_channel: Channel index for Upper Lip (UL) coil.
        ll_channel: Channel index for Lower Lip (LL) coil.
    """
    if pos_array.ndim != 3 or pos_array.shape[2] < 3:
        raise ValueError(f"Expected pos_array shape (frames, channels, >=3), got {pos_array.shape}.")
    n_frames, n_channels, _ = pos_array.shape
    if n_frames == 0:
        raise ValueError("pos_array contains 0 frames.")
    if sample_rate_hz <= 0:
        raise ValueError("sample_rate_hz must be positive.")
    if not (0 <= ul_channel < n_channels and 0 <= ll_channel < n_channels):
        raise ValueError(f"Channel indices ({ul_channel}, {ll_channel}) out of bounds for {n_channels} channels.")

    ul_xyz = pos_array[:, ul_channel, :3].astype(np.float64)
    ll_xyz = pos_array[:, ll_channel, :3].astype(np.float64)
    aperture = np.linalg.norm(ul_xyz - ll_xyz, axis=1)

    # Closing velocity in coordinate-units/s (positive when lips move together).
    closing_velocity = -np.gradient(aperture) * float(sample_rate_hz)

    ap_min = float(np.min(aperture))
    ap_max = float(np.max(aperture))
    ap_mean = float(np.mean(aperture))
    span = ap_max - ap_min

    if span < 1e-3:
        mouth_close_series = np.zeros(n_frames, dtype=np.float64)
        jaw_open_series = np.zeros(n_frames, dtype=np.float64)
        intervals: list[tuple[int, int]] = []
    else:
        mouth_close_series = np.clip(1.0 - (aperture - ap_min) / span, 0.0, 1.0)
        jaw_open_series = np.clip((aperture - ap_min) / span, 0.0, 1.0)
        intervals = _detect_bilabial_closures(aperture, closing_velocity, float(sample_rate_hz))

    windows_ms: list[list[int]] = []
    longest_seal_ms = 0
    for s, e in intervals:
        t_start = int(round(s / sample_rate_hz * 1000.0))
        t_end = int(round((e + 1) / sample_rate_hz * 1000.0))
        dur = max(1, t_end - t_start)
        longest_seal_ms = max(longest_seal_ms, dur)
        windows_ms.append([t_start, t_end])

    # Resample trajectory to 30-FPS schema expected by Say It My Way.
    target_fps = 30
    duration_s = n_frames / float(sample_rate_hz)
    n_out = max(1, int(round(duration_s * target_fps)))
    src_t = np.linspace(0.0, duration_s, num=n_frames, endpoint=False)
    dst_t = np.linspace(0.0, duration_s, num=n_out, endpoint=False)

    mc_30 = np.interp(dst_t, src_t, mouth_close_series)
    jo_30 = np.interp(dst_t, src_t, jaw_open_series)
    ap_30 = np.interp(dst_t, src_t, aperture)

    frames_30fps = [
        {
            "t_ms": int(round(i * 1000.0 / target_fps)),
            "mouth_close": round(float(mc_30[i]), 4),
            "jaw_open": round(float(jo_30[i]), 4),
            "lip_aperture": round(float(ap_30[i]), 4),
        }
        for i in range(n_out)
    ]

    return {
        "fps": target_fps,
        "source_sample_rate_hz": float(sample_rate_hz),
        "frame_count": n_out,
        "duration_ms": int(round(duration_s * 1000.0)),
        "bilabial_closure_count": len(intervals),
        "longest_bilabial_seal_ms": longest_seal_ms,
        "mouth_close_peak": round(float(np.max(mouth_close_series)), 4),
        "jaw_open_peak": round(float(np.max(jaw_open_series)), 4),
        "aperture_min_mm": round(ap_min, 4),
        "aperture_max_mm": round(ap_max, 4),
        "aperture_mean_mm": round(ap_mean, 4),
        "peak_closing_velocity_mm_s": round(float(np.max(closing_velocity)), 4),
        "bilabial_windows_ms": windows_ms,
        "frames": frames_30fps,
    }
