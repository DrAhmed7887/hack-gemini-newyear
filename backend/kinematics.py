"""30-FPS MediaPipe lip & head kinematic analysis and prompt telemetry builder.

Detects bilabial seals (/p, b, m/), labial rounding (/w, u, o/), spread vowels (/i, e/),
and speaker head-shake/nod cues for everyday adult (18+) communication repair.
"""

from __future__ import annotations

import math
from typing import Any

from backend.schemas import KinematicFrame, KinematicsPayload

BILABIAL_CLOSE_THRESHOLD = 0.28
BILABIAL_APERTURE_THRESHOLD = 0.08
MIN_SEAL_FRAMES = 2
HEAD_SHAKE_YAW_RANGE_DEG = 12.0
HEAD_NOD_PITCH_RANGE_DEG = 10.0


def _count_sign_reversals(values: list[float], min_delta: float = 1.5) -> int:
    """Count meaningful directional velocity sign reversals across a 1D angle trace."""
    if len(values) < 3:
        return 0
    last_dir = 0
    reversals = 0
    for idx in range(1, len(values)):
        delta = values[idx] - values[idx - 1]
        if abs(delta) < min_delta:
            continue
        cur_dir = 1 if delta > 0 else -1
        if last_dir != 0 and cur_dir != last_dir:
            reversals += 1
        last_dir = cur_dir
    return reversals


def detect_bilabial_windows(
    frames: list[KinematicFrame],
    fps: float = 30.0,
) -> list[tuple[int, int]]:
    """Return list of (start_ms, end_ms) windows showing sustained bilabial closure."""
    if not frames:
        return []
    frame_step_ms = max(1, round(1000.0 / max(fps, 1.0)))
    windows: list[tuple[int, int]] = []
    run_start: int | None = None
    run_len = 0

    for idx, frame in enumerate(frames):
        is_sealed = (
            frame.mouth_close >= BILABIAL_CLOSE_THRESHOLD
            and frame.lip_aperture <= BILABIAL_APERTURE_THRESHOLD + 0.05
        ) or frame.mouth_close >= 0.55
        if is_sealed:
            if run_start is None:
                run_start = idx
            run_len += 1
        else:
            if run_start is not None and run_len >= MIN_SEAL_FRAMES:
                start_ms = frames[run_start].t_ms
                end_ms = frames[idx - 1].t_ms + frame_step_ms
                windows.append((start_ms, end_ms))
            run_start = None
            run_len = 0

    if run_start is not None and run_len >= MIN_SEAL_FRAMES:
        start_ms = frames[run_start].t_ms
        end_ms = frames[-1].t_ms + frame_step_ms
        windows.append((start_ms, end_ms))

    return windows


def summarize_frames(frames: list[KinematicFrame], fps: float = 30.0) -> KinematicsPayload:
    """Compute aggregate 30-FPS lip and head gesture metrics from per-frame landmarks."""
    if not frames:
        return KinematicsPayload(fps=fps, frame_count=0, frames=[])

    windows = detect_bilabial_windows(frames, fps=fps)
    longest_seal_ms = max((end - start for start, end in windows), default=0)

    mouth_close_peak = round(max(f.mouth_close for f in frames), 3)
    mouth_pucker_peak = round(max(f.mouth_pucker for f in frames), 3)
    jaw_open_peak = round(max(f.jaw_open for f in frames), 3)

    yaws = [f.head_yaw_deg for f in frames]
    pitches = [f.head_pitch_deg for f in frames]
    yaw_span = max(yaws) - min(yaws)
    pitch_span = max(pitches) - min(pitches)

    yaw_reversals = _count_sign_reversals(yaws, min_delta=1.5)
    pitch_reversals = _count_sign_reversals(pitches, min_delta=1.2)

    head_shake_detected = yaw_span >= HEAD_SHAKE_YAW_RANGE_DEG and yaw_reversals >= 2
    head_nod_detected = (
        not head_shake_detected
        and pitch_span >= HEAD_NOD_PITCH_RANGE_DEG
        and pitch_reversals >= 2
    )

    return KinematicsPayload(
        fps=fps,
        frame_count=len(frames),
        bilabial_closure_count=len(windows),
        longest_bilabial_seal_ms=longest_seal_ms,
        mouth_close_peak=mouth_close_peak,
        mouth_pucker_peak=mouth_pucker_peak,
        jaw_open_peak=jaw_open_peak,
        head_shake_detected=head_shake_detected,
        head_nod_detected=head_nod_detected,
        frames=frames,
    )


def enrich_kinematics(kinematics: KinematicsPayload) -> KinematicsPayload:
    """If raw frames were sent without pre-aggregated stats, derive them deterministically."""
    if kinematics.frames and kinematics.frame_count == 0:
        return summarize_frames(kinematics.frames, fps=kinematics.fps)
    return kinematics


def build_kinematic_prompt_summary(
    kinematics: KinematicsPayload,
    audio_only_hint: str | None = None,
    scenario_id: str | None = None,
) -> dict[str, Any]:
    """Produce a structured JSON summary of 30-FPS lip & head cues for Gemini models."""
    kin = enrich_kinematics(kinematics)
    cues: list[str] = []
    if kin.bilabial_closure_count > 0 or kin.longest_bilabial_seal_ms >= 60:
        cues.append(
            f"bilabial_closure_detected (count={kin.bilabial_closure_count}, "
            f"longest_seal_ms={kin.longest_bilabial_seal_ms}; supports /p, b, m/)"
        )
    if kin.mouth_pucker_peak >= 0.30:
        cues.append(
            f"lip_rounding_detected (mouth_pucker_peak={kin.mouth_pucker_peak:.2f}; supports /w, u, o/)"
        )
    if kin.jaw_open_peak >= 0.35:
        cues.append(f"open_jaw_vowel_detected (jaw_open_peak={kin.jaw_open_peak:.2f})")
    if kin.head_shake_detected:
        cues.append("head_shake_detected (explicit speaker negation/refusal cue)")
    if kin.head_nod_detected:
        cues.append("head_nod_detected (affirmative gesture cue)")

    windows = detect_bilabial_windows(kin.frames, fps=kin.fps) if kin.frames else []
    payload: dict[str, Any] = {
        "fps": kin.fps,
        "frame_count": kin.frame_count,
        "bilabial_closure_count": kin.bilabial_closure_count,
        "longest_bilabial_seal_ms": kin.longest_bilabial_seal_ms,
        "bilabial_windows_ms": [[int(s), int(e)] for s, e in windows[:6]],
        "mouth_close_peak": round(kin.mouth_close_peak, 3),
        "mouth_pucker_peak": round(kin.mouth_pucker_peak, 3),
        "jaw_open_peak": round(kin.jaw_open_peak, 3),
        "head_shake_detected": kin.head_shake_detected,
        "head_nod_detected": kin.head_nod_detected,
        "articulatory_cues": cues,
    }
    if audio_only_hint:
        payload["audio_only_hint"] = audio_only_hint
    if scenario_id:
        payload["scenario_id"] = scenario_id
    return payload


def synthesize_scenario_kinematics(
    *,
    duration_ms: int,
    fps: int = 30,
    bilabial_windows_ms: list[tuple[int, int]],
    mouth_close_peak: float,
    mouth_pucker_peak: float,
    jaw_open_peak: float,
    pucker_window_ms: tuple[int, int] | None = None,
    head_shake: bool = False,
    head_nod: bool = False,
    spread_bias: float = 0.44,
) -> KinematicsPayload:
    """Synthesize smooth deterministic 30-FPS lip & head traces for Click-1 starter scenarios."""
    frame_step_ms = 1000.0 / fps
    frame_count = max(1, round(duration_ms / frame_step_ms))
    frames: list[KinematicFrame] = []

    for idx in range(frame_count):
        t_ms = round(idx * frame_step_ms)
        t_norm = t_ms / max(duration_ms, 1)

        # Base rhythmic speech articulation envelope
        syllable_wave = 0.5 * (1.0 + math.sin(2.0 * math.pi * 3.2 * t_norm))
        mouth_close = 0.10 + 0.08 * (1.0 - syllable_wave)
        jaw_open = 0.14 + (jaw_open_peak - 0.14) * 0.72 * syllable_wave
        mouth_pucker = 0.08 + 0.08 * max(0.0, math.sin(2.0 * math.pi * 1.8 * t_norm))
        lip_spread = max(0.15, min(0.85, spread_bias + 0.10 * math.cos(2.0 * math.pi * 2.1 * t_norm)))

        # Apply bilabial closure windows (/p, b, m/ seal)
        in_seal = False
        for start_ms, end_ms in bilabial_windows_ms:
            if start_ms <= t_ms <= end_ms:
                span = max(end_ms - start_ms, 1)
                phase = math.sin(math.pi * (t_ms - start_ms) / span)
                mouth_close = max(mouth_close, 0.35 + (mouth_close_peak - 0.35) * phase)
                jaw_open = min(jaw_open, 0.06 + 0.06 * (1.0 - phase))
                in_seal = True

        # Apply optional lip rounding window (/w, u, o/)
        if pucker_window_ms is not None:
            p_start, p_end = pucker_window_ms
            if p_start <= t_ms <= p_end:
                span = max(p_end - p_start, 1)
                phase = math.sin(math.pi * (t_ms - p_start) / span)
                mouth_pucker = max(mouth_pucker, 0.25 + (mouth_pucker_peak - 0.25) * phase)
                lip_spread = max(0.12, lip_spread - 0.18 * phase)

        lip_aperture = max(0.01, min(0.95, 0.03 if in_seal else jaw_open * (1.0 - 0.65 * mouth_close)))

        # Head shake (lateral yaw oscillation >= 12 deg peak-to-peak) or nod (pitch)
        if head_shake and 0.12 <= t_norm <= 0.78:
            shake_env = math.sin(math.pi * (t_norm - 0.12) / 0.66)
            head_yaw_deg = round(11.5 * shake_env * math.sin(2.0 * math.pi * 2.5 * (t_norm - 0.12) / 0.66), 2)
        else:
            head_yaw_deg = round(-1.5 * math.sin(2.0 * math.pi * t_norm), 2)

        if head_nod and 0.15 <= t_norm <= 0.75:
            nod_env = math.sin(math.pi * (t_norm - 0.15) / 0.60)
            head_pitch_deg = round(9.0 * nod_env * math.sin(2.0 * math.pi * 2.2 * (t_norm - 0.15) / 0.60), 2)
        else:
            head_pitch_deg = round(0.8 * math.cos(2.0 * math.pi * t_norm), 2)

        frames.append(
            KinematicFrame(
                t_ms=t_ms,
                mouth_close=round(max(0.0, min(1.0, mouth_close)), 3),
                mouth_pucker=round(max(0.0, min(1.0, mouth_pucker)), 3),
                jaw_open=round(max(0.0, min(1.0, jaw_open)), 3),
                lip_aperture=round(max(0.0, min(1.0, lip_aperture)), 3),
                lip_spread=round(max(0.0, min(1.0, lip_spread)), 3),
                head_yaw_deg=head_yaw_deg,
                head_pitch_deg=head_pitch_deg,
            )
        )

    longest_seal_ms = max((end - start for start, end in bilabial_windows_ms), default=0)
    return KinematicsPayload(
        fps=float(fps),
        frame_count=len(frames),
        bilabial_closure_count=len(bilabial_windows_ms),
        longest_bilabial_seal_ms=longest_seal_ms,
        mouth_close_peak=round(max(f.mouth_close for f in frames), 3),
        mouth_pucker_peak=round(max(f.mouth_pucker for f in frames), 3),
        jaw_open_peak=round(max(f.jaw_open for f in frames), 3),
        head_shake_detected=head_shake,
        head_nod_detected=head_nod,
        frames=frames,
    )
