"""Tests for backend/kinematics.py (30-FPS bilabial seals, head shake/nod, telemetry summary)."""

from __future__ import annotations

from backend.kinematics import (
    build_kinematic_prompt_summary,
    detect_bilabial_windows,
    enrich_kinematics,
    summarize_frames,
    synthesize_scenario_kinematics,
)
from backend.schemas import KinematicFrame, KinematicsPayload


def test_summarize_frames_empty() -> None:
    summary = summarize_frames([], fps=30.0)
    assert summary.frame_count == 0
    assert summary.bilabial_closure_count == 0
    assert summary.longest_bilabial_seal_ms == 0
    assert summary.head_shake_detected is False
    assert summary.head_nod_detected is False


def test_detect_bilabial_windows_and_head_shake_from_synthesized_trace() -> None:
    kin = synthesize_scenario_kinematics(
        duration_ms=2000,
        fps=30,
        bilabial_windows_ms=[(300, 450), (1100, 1220)],
        mouth_close_peak=0.82,
        mouth_pucker_peak=0.55,
        jaw_open_peak=0.48,
        pucker_window_ms=(600, 850),
        head_shake=True,
        head_nod=False,
    )
    windows = detect_bilabial_windows(kin.frames, fps=30.0)
    assert len(windows) >= 2
    derived = summarize_frames(kin.frames, fps=30.0)
    assert derived.bilabial_closure_count >= 2
    assert derived.longest_bilabial_seal_ms >= 90
    assert derived.head_shake_detected is True
    assert derived.head_nod_detected is False
    assert derived.mouth_pucker_peak >= 0.45


def test_head_nod_detected_when_pitch_oscillates_without_yaw_shake() -> None:
    kin = synthesize_scenario_kinematics(
        duration_ms=1800,
        fps=30,
        bilabial_windows_ms=[],
        mouth_close_peak=0.20,
        mouth_pucker_peak=0.20,
        jaw_open_peak=0.40,
        head_shake=False,
        head_nod=True,
    )
    derived = summarize_frames(kin.frames, fps=30.0)
    assert derived.head_nod_detected is True
    assert derived.head_shake_detected is False


def test_enrich_kinematics_and_prompt_summary_cues() -> None:
    frames = [
        KinematicFrame(
            t_ms=i * 33,
            mouth_close=0.75 if 2 <= i <= 5 else 0.1,
            mouth_pucker=0.45 if i == 7 else 0.1,
            jaw_open=0.42 if i == 8 else 0.1,
            lip_aperture=0.02 if 2 <= i <= 5 else 0.25,
            lip_spread=0.45,
            head_yaw_deg=0.0,
            head_pitch_deg=0.0,
        )
        for i in range(10)
    ]
    raw = KinematicsPayload(fps=30.0, frame_count=0, frames=frames)
    enriched = enrich_kinematics(raw)
    assert enriched.frame_count == 10
    assert enriched.bilabial_closure_count == 1
    assert enriched.longest_bilabial_seal_ms >= 100

    prompt_summary = build_kinematic_prompt_summary(
        enriched,
        audio_only_hint="Move my chair.",
        scenario_id="chair_heel_negation",
    )
    cues_joined = " ".join(prompt_summary["articulatory_cues"])
    assert "bilabial_closure_detected" in cues_joined
    assert "lip_rounding_detected" in cues_joined
    assert "open_jaw_vowel_detected" in cues_joined
    assert prompt_summary["audio_only_hint"] == "Move my chair."
