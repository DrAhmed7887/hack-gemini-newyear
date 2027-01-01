/**
 * Deterministic 16 kHz mono 16-bit PCM WAV encoder for browser WebAudio capture
 * and offline Click-1 fallback playback.
 */

export const TARGET_SAMPLE_RATE = 16000;
export const MIN_RECORDING_SAMPLES = 400; // 25 ms at 16 kHz

/**
 * Downsamples or resamples audio to targetRate.
 * When downsampling (sourceRate > targetRate), applies boxcar anti-alias averaging
 * over each source sample span before emitting each target sample.
 */
export function resampleLinear(
  samples: Float32Array,
  sourceRate: number,
  targetRate: number = TARGET_SAMPLE_RATE
): Float32Array {
  if (sourceRate === targetRate || samples.length === 0) {
    return samples;
  }
  const ratio = sourceRate / targetRate;
  const targetLength = Math.max(1, Math.round(samples.length / ratio));
  const out = new Float32Array(targetLength);

  if (ratio > 1) {
    // Boxcar anti-alias filter when downsampling
    for (let i = 0; i < targetLength; i++) {
      const start = Math.floor(i * ratio);
      const end = Math.min(samples.length, Math.max(start + 1, Math.ceil((i + 1) * ratio)));
      let sum = 0;
      for (let j = start; j < end; j++) {
        sum += samples[j];
      }
      out[i] = sum / Math.max(1, end - start);
    }
    return out;
  }

  for (let i = 0; i < targetLength; i++) {
    const pos = i * ratio;
    const idx = Math.floor(pos);
    const frac = pos - idx;
    const s0 = samples[Math.min(idx, samples.length - 1)];
    const s1 = samples[Math.min(idx + 1, samples.length - 1)];
    out[i] = s0 + (s1 - s0) * frac;
  }
  return out;
}

export function encodePcm16Wav(
  samples: Float32Array,
  sampleRate: number = TARGET_SAMPLE_RATE,
  options?: { enforceMinLength?: boolean }
): Uint8Array {
  if (options?.enforceMinLength && samples.length < MIN_RECORDING_SAMPLES) {
    throw new Error(
      `Recording too short (${samples.length} samples, under 25 ms). Speak for at least 1 second before stopping.`
    );
  }

  const numChannels = 1;
  const bitsPerSample = 16;
  const blockAlign = (numChannels * bitsPerSample) / 8;
  const byteRate = sampleRate * blockAlign;
  const dataSize = samples.length * 2;
  const buffer = new ArrayBuffer(44 + dataSize);
  const view = new DataView(buffer);

  writeAscii(view, 0, "RIFF");
  view.setUint32(4, 36 + dataSize, true);
  writeAscii(view, 8, "WAVE");

  writeAscii(view, 12, "fmt ");
  view.setUint32(16, 16, true); // PCM chunk size
  view.setUint16(20, 1, true); // PCM format
  view.setUint16(22, numChannels, true);
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, byteRate, true);
  view.setUint16(32, blockAlign, true);
  view.setUint16(34, bitsPerSample, true);

  writeAscii(view, 36, "data");
  view.setUint32(40, dataSize, true);

  let offset = 44;
  for (let i = 0; i < samples.length; i++) {
    const clamped = Math.max(-1, Math.min(1, samples[i]));
    const int16 = clamped < 0 ? Math.round(clamped * 0x8000) : Math.round(clamped * 0x7fff);
    view.setInt16(offset, int16, true);
    offset += 2;
  }

  return new Uint8Array(buffer);
}

function writeAscii(view: DataView, offset: number, text: string): void {
  for (let i = 0; i < text.length; i++) {
    view.setUint8(offset + i, text.charCodeAt(i));
  }
}

export function uint8ArrayToBase64(bytes: Uint8Array): string {
  let binary = "";
  const chunkSize = 0x8000;
  for (let i = 0; i < bytes.length; i += chunkSize) {
    const chunk = bytes.subarray(i, i + chunkSize);
    binary += String.fromCharCode(...chunk);
  }
  return btoa(binary);
}

export function base64ToUint8Array(b64: string): Uint8Array {
  const binary = atob(b64);
  const out = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i++) {
    out[i] = binary.charCodeAt(i);
  }
  return out;
}

/**
 * Extracts normalized waveform amplitude buckets from a 16-bit PCM WAV base64 payload.
 */
export function extractWaveformEnvelope(wavB64: string, bucketCount: number = 96): number[] {
  try {
    const bytes = base64ToUint8Array(wavB64);
    if (bytes.length <= 44) return defaultEnvelope(bucketCount);
    const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    const sampleCount = Math.floor((bytes.length - 44) / 2);
    if (sampleCount <= 0) return defaultEnvelope(bucketCount);

    const step = Math.max(1, Math.floor(sampleCount / bucketCount));
    const buckets: number[] = [];
    for (let b = 0; b < bucketCount; b++) {
      let peak = 0;
      const start = b * step;
      const end = Math.min(sampleCount, start + step);
      for (let i = start; i < end; i++) {
        const val = Math.abs(view.getInt16(44 + i * 2, true)) / 32768;
        if (val > peak) peak = val;
      }
      buckets.push(peak);
    }
    return buckets;
  } catch {
    return defaultEnvelope(bucketCount);
  }
}

function defaultEnvelope(count: number): number[] {
  return Array.from({ length: count }, (_, i) => {
    const t = i / count;
    return 0.14 + 0.48 * Math.abs(Math.sin(t * Math.PI * 5));
  });
}

/**
 * Synthesizes a short deterministic speech-like 16 kHz PCM WAV clip for offline
 * sandbox fallback scenarios (gentle multi-formant envelope, zero external assets).
 */
export function synthesizeDeterministicSpeechWavBase64(
  durationMs: number,
  seed: number
): string {
  const sampleCount = Math.max(1600, Math.round((durationMs / 1000) * TARGET_SAMPLE_RATE));
  const pcm = new Float32Array(sampleCount);
  const f0 = 138 + (seed % 5) * 14;

  for (let i = 0; i < sampleCount; i++) {
    const t = i / TARGET_SAMPLE_RATE;
    const progress = i / sampleCount;
    const syllable = Math.max(
      0,
      Math.sin(progress * Math.PI * (4 + (seed % 3))) * Math.sin(progress * Math.PI)
    );
    const fundamental = Math.sin(2 * Math.PI * f0 * t);
    const formant1 = 0.45 * Math.sin(2 * Math.PI * (f0 * 3.1) * t);
    const formant2 = 0.2 * Math.sin(2 * Math.PI * (f0 * 6.4) * t);
    const pseudoNoise = ((Math.sin(i * 12.9898 + seed) * 43758.5453) % 1) * 0.04;
    pcm[i] = Math.max(
      -0.95,
      Math.min(0.95, (fundamental + formant1 + formant2) * 0.22 * syllable + pseudoNoise)
    );
  }

  return uint8ArrayToBase64(encodePcm16Wav(pcm, TARGET_SAMPLE_RATE));
}
