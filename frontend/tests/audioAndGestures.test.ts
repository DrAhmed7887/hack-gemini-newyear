import { describe, expect, it, vi } from "vitest";
import { createAudioOnlyStream, stopAndRemoveAllTracks } from "../src/services/liveWebRtc";
import {
  detectHeadGestures,
  summarizeKinematics,
  type PoseSample,
} from "../src/utils/gestureDetector";
import {
  encodePcm16Wav,
  MIN_RECORDING_SAMPLES,
  resampleLinear,
  TARGET_SAMPLE_RATE,
} from "../src/utils/wavEncoder";

describe("16 kHz PCM WAV encoder", () => {
  it("writes a valid 16 kHz mono 16-bit RIFF/WAVE header and payload", () => {
    const pcm = new Float32Array(1600);
    for (let i = 0; i < pcm.length; i++) {
      pcm[i] = Math.sin((2 * Math.PI * 440 * i) / TARGET_SAMPLE_RATE) * 0.5;
    }

    const bytes = encodePcm16Wav(pcm, TARGET_SAMPLE_RATE);
    const view = new DataView(bytes.buffer);
    const ascii = (start: number, len: number) =>
      String.fromCharCode(...bytes.slice(start, start + len));

    expect(bytes.length).toBe(44 + pcm.length * 2);
    expect(ascii(0, 4)).toBe("RIFF");
    expect(view.getUint32(4, true)).toBe(36 + pcm.length * 2);
    expect(ascii(8, 4)).toBe("WAVE");
    expect(ascii(12, 4)).toBe("fmt ");
    expect(view.getUint16(20, true)).toBe(1); // PCM
    expect(view.getUint16(22, true)).toBe(1); // mono
    expect(view.getUint32(24, true)).toBe(16000); // sampleRate
    expect(view.getUint32(28, true)).toBe(32000); // byteRate = 16000 * 2
    expect(view.getUint16(32, true)).toBe(2); // blockAlign
    expect(view.getUint16(34, true)).toBe(16); // bitsPerSample
    expect(ascii(36, 4)).toBe("data");
    expect(view.getUint32(40, true)).toBe(pcm.length * 2);
  });

  it("resamples 48 kHz audio down to 16 kHz with boxcar anti-alias averaging", () => {
    const dcSrc = new Float32Array(4800).fill(0.25);
    const dcDst = resampleLinear(dcSrc, 48000, 16000);
    expect(dcDst.length).toBe(1600);
    expect(dcDst[0]).toBeCloseTo(0.25, 4);
    expect(dcDst[dcDst.length - 1]).toBeCloseTo(0.25, 4);

    // High-frequency Nyquist tone (+1, -1, +1, -1...) at 48 kHz should attenuate strongly via boxcar average
    const hfSrc = new Float32Array(480);
    for (let i = 0; i < hfSrc.length; i++) {
      hfSrc[i] = i % 2 === 0 ? 1 : -1;
    }
    const hfDst = resampleLinear(hfSrc, 48000, 16000);
    expect(Math.abs(hfDst[0])).toBeLessThan(0.4);
  });

  it("rejects empty or < 25 ms recordings when enforceMinLength is true", () => {
    const tooShort = new Float32Array(MIN_RECORDING_SAMPLES - 1);
    expect(() =>
      encodePcm16Wav(tooShort, TARGET_SAMPLE_RATE, { enforceMinLength: true })
    ).toThrow(/Recording too short/i);

    const exactMin = new Float32Array(MIN_RECORDING_SAMPLES);
    expect(() =>
      encodePcm16Wav(exactMin, TARGET_SAMPLE_RATE, { enforceMinLength: true })
    ).not.toThrow();
  });
});

describe("Head gesture and bilabial kinematics math", () => {
  it("detects head shake when >= 2 yaw reversals exceed 12 deg within 900 ms", () => {
    const shakeSamples: PoseSample[] = [
      { tMs: 0, yawDeg: 0, pitchDeg: 0 },
      { tMs: 180, yawDeg: 10, pitchDeg: 1 },
      { tMs: 360, yawDeg: -9, pitchDeg: 0 },
      { tMs: 540, yawDeg: 11, pitchDeg: -1 },
      { tMs: 720, yawDeg: -8, pitchDeg: 0 },
    ];
    const result = detectHeadGestures(shakeSamples);
    expect(result.headShakeDetected).toBe(true);
    expect(result.headNodDetected).toBe(false);
    expect(result.yawSpanDeg).toBeGreaterThan(12);
    expect(result.yawReversals).toBeGreaterThanOrEqual(2);
  });

  it("detects head nod when >= 2 pitch oscillations exceed 10 deg without yaw shake", () => {
    const nodSamples: PoseSample[] = [
      { tMs: 0, yawDeg: 0.5, pitchDeg: 0 },
      { tMs: 180, yawDeg: 0.8, pitchDeg: 8 },
      { tMs: 360, yawDeg: -0.4, pitchDeg: -7 },
      { tMs: 540, yawDeg: 0.2, pitchDeg: 9 },
      { tMs: 720, yawDeg: 0.0, pitchDeg: -6 },
    ];
    const result = detectHeadGestures(nodSamples);
    expect(result.headNodDetected).toBe(true);
    expect(result.headShakeDetected).toBe(false);
    expect(result.pitchSpanDeg).toBeGreaterThan(10);
    expect(result.pitchReversals).toBeGreaterThanOrEqual(2);
  });

  it("ignores small sub-threshold posture drift", () => {
    const quietSamples: PoseSample[] = [
      { tMs: 0, yawDeg: 0, pitchDeg: 0 },
      { tMs: 200, yawDeg: 2.1, pitchDeg: 1.5 },
      { tMs: 400, yawDeg: -1.8, pitchDeg: -1.2 },
      { tMs: 600, yawDeg: 1.4, pitchDeg: 1.1 },
    ];
    const result = detectHeadGestures(quietSamples);
    expect(result.headShakeDetected).toBe(false);
    expect(result.headNodDetected).toBe(false);
  });

  it("summarizes bilabial seal duration and peaks from 30-FPS frames", () => {
    const frames = Array.from({ length: 15 }, (_, i) => {
      const tMs = Math.round((i * 1000) / 30);
      const sealed = i >= 4 && i <= 8; // ~133 ms seal
      return {
        t_ms: tMs,
        mouth_close: sealed ? 0.82 : 0.1,
        mouth_pucker: 0.25,
        jaw_open: sealed ? 0.04 : 0.45,
        lip_aperture: sealed ? 0.04 : 0.32,
        lip_spread: 0.5,
        head_yaw_deg: 0,
        head_pitch_deg: 0,
      };
    });
    const summary = summarizeKinematics(frames, 30);
    expect(summary.bilabial_closure_count).toBe(1);
    expect(summary.longest_bilabial_seal_ms).toBeGreaterThanOrEqual(120);
    expect(summary.mouth_close_peak).toBeCloseTo(0.82, 2);
  });
});

describe("Privacy-safe media track cleanup", () => {
  it("calls track.stop() and stream.removeTrack(track) on every track", () => {
    const videoTrack = { stop: vi.fn(), kind: "video" } as unknown as MediaStreamTrack;
    const audioTrack = { stop: vi.fn(), kind: "audio" } as unknown as MediaStreamTrack;
    const removeTrack = vi.fn();
    const fakeStream = {
      getTracks: () => [videoTrack, audioTrack],
      removeTrack,
    } as unknown as MediaStream;

    const count = stopAndRemoveAllTracks(fakeStream);
    expect(count).toBe(2);
    expect(videoTrack.stop).toHaveBeenCalledTimes(1);
    expect(audioTrack.stop).toHaveBeenCalledTimes(1);
    expect(removeTrack).toHaveBeenCalledWith(videoTrack);
    expect(removeTrack).toHaveBeenCalledWith(audioTrack);
  });

  it("strips video tracks when creating an audio-only MediaStream", () => {
    const videoTrack = { stop: vi.fn(), kind: "video" } as unknown as MediaStreamTrack;
    const audioTrack = { stop: vi.fn(), kind: "audio" } as unknown as MediaStreamTrack;
    const origMediaStream = globalThis.MediaStream;

    class FakeMediaStream {
      tracks: MediaStreamTrack[];
      constructor(tracks: MediaStreamTrack[] = []) {
        this.tracks = tracks;
      }
      getTracks() {
        return this.tracks;
      }
      getAudioTracks() {
        return this.tracks.filter((t) => t.kind === "audio");
      }
      getVideoTracks() {
        return this.tracks.filter((t) => t.kind === "video");
      }
    }
    vi.stubGlobal("MediaStream", FakeMediaStream);

    const mixed = new FakeMediaStream([videoTrack, audioTrack]) as unknown as MediaStream;
    const audioOnly = createAudioOnlyStream(mixed);
    expect(audioOnly.getAudioTracks()).toHaveLength(1);
    expect(audioOnly.getVideoTracks()).toHaveLength(0);

    vi.stubGlobal("MediaStream", origMediaStream);
  });
});
