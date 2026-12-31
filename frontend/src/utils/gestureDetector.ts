import type { KinematicsFrame, KinematicsSummary } from "../types/api";

/**
 * Pure kinematic and head-gesture detection math per research blueprint (doc 12):
 * - Head Shake ("None of these"): >= 2 yaw sign reversals with > 12 deg peak-to-peak in <= 900 ms
 * - Head Nod ("Confirm focused candidate"): >= 2 pitch oscillations > 10 deg in <= 900 ms without yaw shake
 * - Bilabial seal (/p, b, m/): mouthClose >= 0.28 for 60-220 ms
 */

export interface PoseSample {
  tMs: number;
  yawDeg: number;
  pitchDeg: number;
}

export interface HeadGestureResult {
  headShakeDetected: boolean;
  headNodDetected: boolean;
  yawSpanDeg: number;
  pitchSpanDeg: number;
  yawReversals: number;
  pitchReversals: number;
}

export const GESTURE_WINDOW_MS = 900;
export const SHAKE_YAW_THRESHOLD_DEG = 12;
export const NOD_PITCH_THRESHOLD_DEG = 10;
export const BILABIAL_MOUTH_CLOSE_THRESHOLD = 0.28;

export function countAxisReversals(values: number[], minDeltaDeg: number): number {
  if (values.length < 3) return 0;
  let lastDir = 0;
  let anchor = values[0];
  let reversals = 0;

  for (let i = 1; i < values.length; i++) {
    const diff = values[i] - anchor;
    if (Math.abs(diff) >= minDeltaDeg) {
      const dir = diff > 0 ? 1 : -1;
      if (lastDir !== 0 && dir !== lastDir) {
        reversals += 1;
      }
      lastDir = dir;
      anchor = values[i];
    }
  }
  return reversals;
}

export function detectHeadGestures(samples: PoseSample[]): HeadGestureResult {
  if (samples.length < 4) {
    return {
      headShakeDetected: false,
      headNodDetected: false,
      yawSpanDeg: 0,
      pitchSpanDeg: 0,
      yawReversals: 0,
      pitchReversals: 0,
    };
  }

  const latestT = samples[samples.length - 1].tMs;
  const recent = samples.filter((s) => latestT - s.tMs <= GESTURE_WINDOW_MS);
  if (recent.length < 4) {
    return {
      headShakeDetected: false,
      headNodDetected: false,
      yawSpanDeg: 0,
      pitchSpanDeg: 0,
      yawReversals: 0,
      pitchReversals: 0,
    };
  }

  const yaws = recent.map((s) => s.yawDeg);
  const pitches = recent.map((s) => s.pitchDeg);

  const yawSpanDeg = Math.max(...yaws) - Math.min(...yaws);
  const pitchSpanDeg = Math.max(...pitches) - Math.min(...pitches);

  // Require clear reversals exceeding half the peak-to-peak excursion threshold
  const yawReversals = countAxisReversals(yaws, 5.5);
  const pitchReversals = countAxisReversals(pitches, 4.5);

  const headShakeDetected =
    yawSpanDeg > SHAKE_YAW_THRESHOLD_DEG && yawReversals >= 2;

  const headNodDetected =
    !headShakeDetected &&
    pitchSpanDeg > NOD_PITCH_THRESHOLD_DEG &&
    pitchReversals >= 2;

  return {
    headShakeDetected,
    headNodDetected,
    yawSpanDeg: Number(yawSpanDeg.toFixed(1)),
    pitchSpanDeg: Number(pitchSpanDeg.toFixed(1)),
    yawReversals,
    pitchReversals,
  };
}

/**
 * Extracts yaw and pitch (in degrees) from a 4x4 column-major or row-major
 * MediaPipe facialTransformationMatrix.
 */
export function extractHeadPoseFromMatrix(matrix: Float32Array | number[]): {
  yawDeg: number;
  pitchDeg: number;
} {
  if (matrix.length < 16) {
    return { yawDeg: 0, pitchDeg: 0 };
  }
  // Row-major rotation submatrix from MediaPipe FaceLandmarker
  const r02 = matrix[2];
  const r12 = matrix[6];
  const r22 = matrix[10];

  const yawRad = Math.atan2(r02, r22);
  const pitchRad = Math.atan2(-r12, Math.sqrt(r02 * r02 + r22 * r22));

  return {
    yawDeg: (yawRad * 180) / Math.PI,
    pitchDeg: (pitchRad * 180) / Math.PI,
  };
}

/**
 * Summarizes a sequence of 30-FPS lip and head frames into the backend API contract.
 */
export function summarizeKinematics(
  frames: KinematicsFrame[],
  fps: number = 30
): KinematicsSummary {
  if (frames.length === 0) {
    return {
      fps,
      frame_count: 0,
      bilabial_closure_count: 0,
      longest_bilabial_seal_ms: 0,
      mouth_close_peak: 0,
      mouth_pucker_peak: 0,
      jaw_open_peak: 0,
      head_shake_detected: false,
      head_nod_detected: false,
      frames: [],
    };
  }

  let bilabialClosureCount = 0;
  let longestSealMs = 0;
  let currentSealStartMs: number | null = null;
  let mouthClosePeak = 0;
  let mouthPuckerPeak = 0;
  let jawOpenPeak = 0;

  const frameStepMs = Math.round(1000 / Math.max(1, fps));

  for (let i = 0; i < frames.length; i++) {
    const f = frames[i];
    if (f.mouth_close > mouthClosePeak) mouthClosePeak = f.mouth_close;
    if (f.mouth_pucker > mouthPuckerPeak) mouthPuckerPeak = f.mouth_pucker;
    if (f.jaw_open > jawOpenPeak) jawOpenPeak = f.jaw_open;

    const isSealed =
      f.mouth_close >= BILABIAL_MOUTH_CLOSE_THRESHOLD && f.lip_aperture <= 0.14;

    if (isSealed && currentSealStartMs === null) {
      currentSealStartMs = f.t_ms;
    } else if (!isSealed && currentSealStartMs !== null) {
      const duration = Math.max(frameStepMs, f.t_ms - currentSealStartMs);
      if (duration >= 60) {
        bilabialClosureCount += 1;
        if (duration > longestSealMs) longestSealMs = duration;
      }
      currentSealStartMs = null;
    }
  }

  if (currentSealStartMs !== null) {
    const lastT = frames[frames.length - 1].t_ms;
    const duration = Math.max(frameStepMs, lastT - currentSealStartMs + frameStepMs);
    if (duration >= 60) {
      bilabialClosureCount += 1;
      if (duration > longestSealMs) longestSealMs = duration;
    }
  }

  const poseSamples: PoseSample[] = frames.map((f) => ({
    tMs: f.t_ms,
    yawDeg: f.head_yaw_deg,
    pitchDeg: f.head_pitch_deg,
  }));

  // Slide window over full clip to detect if shake or nod occurred during capture
  let headShakeDetected = false;
  let headNodDetected = false;
  for (let end = 4; end <= poseSamples.length; end++) {
    const res = detectHeadGestures(poseSamples.slice(0, end));
    if (res.headShakeDetected) headShakeDetected = true;
    if (res.headNodDetected) headNodDetected = true;
  }

  return {
    fps,
    frame_count: frames.length,
    bilabial_closure_count: bilabialClosureCount,
    longest_bilabial_seal_ms: longestSealMs,
    mouth_close_peak: Number(mouthClosePeak.toFixed(3)),
    mouth_pucker_peak: Number(mouthPuckerPeak.toFixed(3)),
    jaw_open_peak: Number(jawOpenPeak.toFixed(3)),
    head_shake_detected: headShakeDetected,
    head_nod_detected: headNodDetected,
    frames: frames.slice(0, 120),
  };
}
