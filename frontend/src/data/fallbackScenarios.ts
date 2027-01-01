import type { KinematicsFrame, ScenarioItem } from "../types/api";
import { synthesizeDeterministicSpeechWavBase64 } from "../utils/wavEncoder";

function generateKinematicsFrames(opts: {
  durationMs: number;
  bilabialWindow: [number, number];
  peakMouthClose: number;
  peakPucker: number;
  peakJaw: number;
  headShake: boolean;
  headNod: boolean;
  seed: number;
}): KinematicsFrame[] {
  const fps = 30;
  const frameCount = Math.round((opts.durationMs / 1000) * fps);
  const [winStart, winEnd] = opts.bilabialWindow;
  const frames: KinematicsFrame[] = [];

  for (let i = 0; i < frameCount; i++) {
    const tMs = Math.round((i * 1000) / fps);
    const inSeal = tMs >= winStart && tMs <= winEnd;
    const mid = (winStart + winEnd) / 2;
    const halfSpan = Math.max(1, (winEnd - winStart) / 2);
    const sealBell = inSeal
      ? Math.max(0, 1 - Math.pow((tMs - mid) / halfSpan, 2))
      : 0;

    const syllable = Math.max(0, Math.sin((tMs / 240 + opts.seed) * Math.PI));
    const mouthClose = Math.min(
      0.98,
      Math.max(0.06, sealBell * opts.peakMouthClose + (inSeal ? 0.1 : 0.12 * (1 - syllable)))
    );
    const mouthPucker = Math.min(
      0.95,
      Math.max(
        0.04,
        opts.peakPucker *
          (0.3 + 0.7 * Math.max(0, Math.sin(((tMs - 200) / 520 + opts.seed * 0.4) * Math.PI)))
      )
    );
    const jawOpen = inSeal
      ? Math.max(0.03, 0.09 * (1 - sealBell))
      : Math.min(0.85, Math.max(0.08, opts.peakJaw * (0.35 + 0.65 * syllable)));
    const lipAperture = inSeal
      ? Math.max(0.015, 0.05 * (1 - sealBell))
      : Math.min(0.55, 0.1 + 0.34 * jawOpen);
    const lipSpread = Math.min(0.85, Math.max(0.25, 0.56 - mouthPucker * 0.32));

    let headYawDeg = 0;
    if (opts.headShake) {
      if (tMs >= 200 && tMs <= 1200) {
        headYawDeg = Math.sin(((tMs - 200) / 300) * Math.PI) * 16;
      } else {
        headYawDeg = Math.sin(tMs / 700) * 1.5;
      }
    } else {
      headYawDeg = Math.sin(tMs / 900 + opts.seed) * 1.8;
    }

    let headPitchDeg = 0;
    if (opts.headNod) {
      if (tMs >= 250 && tMs <= 1150) {
        headPitchDeg = Math.sin(((tMs - 250) / 280) * Math.PI) * 13;
      }
    } else {
      headPitchDeg = Math.cos(tMs / 850 + opts.seed) * 1.2;
    }

    frames.push({
      t_ms: tMs,
      mouth_close: Number(mouthClose.toFixed(3)),
      mouth_pucker: Number(mouthPucker.toFixed(3)),
      jaw_open: Number(jawOpen.toFixed(3)),
      lip_aperture: Number(lipAperture.toFixed(3)),
      lip_spread: Number(lipSpread.toFixed(3)),
      head_yaw_deg: Number(headYawDeg.toFixed(1)),
      head_pitch_deg: Number(headPitchDeg.toFixed(1)),
    });
  }

  return frames;
}

export const FALLBACK_SCENARIOS: ScenarioItem[] = [
  {
    id: "chair_heel_negation",
    title: "Chair & heel discomfort",
    is_honesty_limit_case: false,
    context_note: "Adult speaker at home with quiet speech and background room noise",
    intended_meaning: "Don't move my chair, my heel hurts.",
    audio_only_baseline: {
      transcript: "Move my chair.",
      failure_mode:
        "Weak nasal negation ('don't') was masked by room noise, inverting a refusal into the opposite action.",
    },
    duration_ms: 2400,
    bilabial_window_ms: [420, 560],
    bilabial_Window_ms: [420, 560],
    kinematics: {
      fps: 30,
      frame_count: 72,
      bilabial_closure_count: 3,
      longest_bilabial_seal_ms: 140,
      mouth_close_peak: 0.81,
      mouth_pucker_peak: 0.24,
      jaw_open_peak: 0.46,
      head_shake_detected: true,
      head_nod_detected: false,
      frames: generateKinematicsFrames({
        durationMs: 2400,
        bilabialWindow: [420, 560],
        peakMouthClose: 0.81,
        peakPucker: 0.24,
        peakJaw: 0.46,
        headShake: true,
        headNod: false,
        seed: 1,
      }),
    },
    sample_audio_wav_b64: synthesizeDeterministicSpeechWavBase64(2400, 1),
    precomputed_analysis: {
      session_nonce: "demo_chair_heel_negation",
      source: "scripted_illustrative_trace",
      model_used: "scripted-fixture",
      decision_model_used: "scripted-fixture",
      candidate_set_token: "offline_fixture_token",
      candidates: [
        {
          id: "cand_1",
          rank: 1,
          text: "Don't move my chair, my heel hurts.",
          viseme_match_note:
            "Lateral head-shake oscillation and pre-bilabial nasal negation onset distinguish this refusal from 'Move my chair', which shares the same /m/ seals.",
        },
        {
          id: "cand_2",
          rank: 2,
          text: "Don't move me yet, wait a minute.",
          viseme_match_note:
            "Matches head-shake refusal and bilabial closure with an alternative trailing phrase.",
        },
        {
          id: "cand_3",
          rank: 3,
          text: "Move my chair closer, please.",
          viseme_match_note:
            "Acoustic match without negation. Shown for speaker choice while voicing stays locked.",
        },
      ],
      viseme_rationale:
        "Both 'Move my chair' and 'Don't move my chair' share the 140 ms bilabial /m/ seals on 'move' and 'my'; it is the lateral head-shake oscillation (headYaw) plus pre-bilabial nasal negation onset that contradicts the affirmative guess.",
      binary_repair_question: "Are you asking us NOT to move your chair right now?",
      decision_gate: {
        lip_audio_conflict: { noul: 0.91, confidence: 0.91 },
        negation_flip_risk: { noul: 0.94, confidence: 0.94 },
        routing_action: {
          choice: "highlight_negation_guard",
          confidence: 0.88,
          probabilities: {
            confirm_3_cards: 0.09,
            highlight_negation_guard: 0.88,
            binary_yes_no_first: 0.03,
          },
        },
        auto_voice_allowed: false,
      },
    },
  },
  {
    id: "water_not_coffee",
    title: "Water vs coffee",
    is_honesty_limit_case: false,
    context_note: "Kitchen table request with kettle hum masking soft labial glide",
    intended_meaning: "Water, not coffee, please.",
    audio_only_baseline: {
      transcript: "Coffee, please.",
      failure_mode:
        "Weak onset /w/ and 'not' dropped below kitchen noise, leaving only the second noun.",
    },
    duration_ms: 2200,
    bilabial_window_ms: [260, 400],
    bilabial_Window_ms: [260, 400],
    kinematics: {
      fps: 30,
      frame_count: 66,
      bilabial_closure_count: 2,
      longest_bilabial_seal_ms: 140,
      mouth_close_peak: 0.68,
      mouth_pucker_peak: 0.79,
      jaw_open_peak: 0.42,
      head_shake_detected: true,
      head_nod_detected: false,
      frames: generateKinematicsFrames({
        durationMs: 2200,
        bilabialWindow: [260, 400],
        peakMouthClose: 0.68,
        peakPucker: 0.79,
        peakJaw: 0.42,
        headShake: true,
        headNod: false,
        seed: 2,
      }),
    },
    sample_audio_wav_b64: synthesizeDeterministicSpeechWavBase64(2200, 2),
    precomputed_analysis: {
      session_nonce: "demo_water_not_coffee",
      source: "scripted_illustrative_trace",
      model_used: "scripted-fixture",
      decision_model_used: "scripted-fixture",
      candidate_set_token: "offline_fixture_token",
      candidates: [
        {
          id: "cand_1",
          rank: 1,
          text: "Water, not coffee, please.",
          viseme_match_note:
            "Strong initial lip rounding (mouthPucker 0.79 on /w/) followed by head-shake negation before 'coffee'.",
        },
        {
          id: "cand_2",
          rank: 2,
          text: "Warm water, please.",
          viseme_match_note:
            "Matches rounded /w/ onset and bilabial closure on 'warm', without contrast cue.",
        },
        {
          id: "cand_3",
          rank: 3,
          text: "Coffee, please.",
          viseme_match_note:
            "Matches trailing audio segment only; lacks initial lip rounding seen at 260 ms.",
        },
      ],
      viseme_rationale:
        "Sustained lip rounding (mouthPucker 0.79) at onset plus a mid-phrase head shake contradicts an audio-only 'Coffee, please' request.",
      binary_repair_question: "Do you want water instead of coffee?",
      decision_gate: {
        lip_audio_conflict: { noul: 0.86, confidence: 0.86 },
        negation_flip_risk: { noul: 0.89, confidence: 0.89 },
        routing_action: {
          choice: "highlight_negation_guard",
          confidence: 0.84,
          probabilities: {
            confirm_3_cards: 0.12,
            highlight_negation_guard: 0.84,
            binary_yes_no_first: 0.04,
          },
        },
        auto_voice_allowed: false,
      },
    },
  },
  {
    id: "head_shake_refusal",
    title: "Head-shake refusal",
    is_honesty_limit_case: false,
    context_note: "Living room comfort adjustment with soft breathy speech",
    intended_meaning: "No, leave the blanket off.",
    audio_only_baseline: {
      transcript: "Put the blanket on.",
      failure_mode:
        "Soft initial 'no' was missed and reduced vowel on 'off' blurred into 'on'.",
    },
    duration_ms: 2100,
    bilabial_window_ms: [610, 740],
    bilabial_Window_ms: [610, 740],
    kinematics: {
      fps: 30,
      frame_count: 63,
      bilabial_closure_count: 1,
      longest_bilabial_seal_ms: 130,
      mouth_close_peak: 0.74,
      mouth_pucker_peak: 0.36,
      jaw_open_peak: 0.51,
      head_shake_detected: true,
      head_nod_detected: false,
      frames: generateKinematicsFrames({
        durationMs: 2100,
        bilabialWindow: [610, 740],
        peakMouthClose: 0.74,
        peakPucker: 0.36,
        peakJaw: 0.51,
        headShake: true,
        headNod: false,
        seed: 3,
      }),
    },
    sample_audio_wav_b64: synthesizeDeterministicSpeechWavBase64(2100, 3),
    precomputed_analysis: {
      session_nonce: "demo_head_shake_refusal",
      source: "scripted_illustrative_trace",
      model_used: "scripted-fixture",
      decision_model_used: "scripted-fixture",
      candidate_set_token: "offline_fixture_token",
      candidates: [
        {
          id: "cand_1",
          rank: 1,
          text: "No, leave the blanket off.",
          viseme_match_note:
            "Lateral yaw reversal (> 12 deg) at onset plus labiodental closure at utterance end ('off').",
        },
        {
          id: "cand_2",
          rank: 2,
          text: "No blanket right now, I am warm.",
          viseme_match_note:
            "Consistent with head-shake refusal and single bilabial seal on 'blanket'.",
        },
        {
          id: "cand_3",
          rank: 3,
          text: "Put the blanket on.",
          viseme_match_note:
            "Audio-only guess; conflicts with observed head-shake refusal.",
        },
      ],
      viseme_rationale:
        "Clear lateral head-shake oscillations across 650 ms signal refusal and prevent silently committing an affirmative blanket request.",
      binary_repair_question: "Do you want the blanket left OFF?",
      decision_gate: {
        lip_audio_conflict: { noul: 0.84, confidence: 0.84 },
        negation_flip_risk: { noul: 0.96, confidence: 0.96 },
        routing_action: {
          choice: "highlight_negation_guard",
          confidence: 0.91,
          probabilities: {
            confirm_3_cards: 0.06,
            highlight_negation_guard: 0.91,
            binary_yes_no_first: 0.03,
          },
        },
        auto_voice_allowed: false,
      },
    },
  },
  {
    id: "quiet_room_request",
    title: "Quiet room request",
    is_honesty_limit_case: false,
    context_note: "Shared room with television background chatter",
    intended_meaning: "Please lower the TV volume.",
    audio_only_baseline: {
      transcript: "Turn on the TV.",
      failure_mode:
        "Competing TV speech masked 'please lower' and 'volume', keeping only 'the TV'.",
    },
    duration_ms: 2300,
    bilabial_window_ms: [180, 320],
    bilabial_Window_ms: [180, 320],
    kinematics: {
      fps: 30,
      frame_count: 69,
      bilabial_closure_count: 2,
      longest_bilabial_seal_ms: 140,
      mouth_close_peak: 0.84,
      mouth_pucker_peak: 0.44,
      jaw_open_peak: 0.48,
      head_shake_detected: false,
      head_nod_detected: false,
      frames: generateKinematicsFrames({
        durationMs: 2300,
        bilabialWindow: [180, 320],
        peakMouthClose: 0.84,
        peakPucker: 0.44,
        peakJaw: 0.48,
        headShake: false,
        headNod: false,
        seed: 4,
      }),
    },
    sample_audio_wav_b64: synthesizeDeterministicSpeechWavBase64(2300, 4),
    precomputed_analysis: {
      session_nonce: "demo_quiet_room_request",
      source: "scripted_illustrative_trace",
      model_used: "scripted-fixture",
      decision_model_used: "scripted-fixture",
      candidate_set_token: "offline_fixture_token",
      candidates: [
        {
          id: "cand_1",
          rank: 1,
          text: "Please lower the TV volume.",
          viseme_match_note:
            "Initial 140 ms bilabial seal on 'please' plus final bilabial closure on 'volume'.",
        },
        {
          id: "cand_2",
          rank: 2,
          text: "Please mute the TV.",
          viseme_match_note:
            "Matches both bilabial seals ('please' and 'mute') with shorter phrase duration.",
        },
        {
          id: "cand_3",
          rank: 3,
          text: "Turn on the TV.",
          viseme_match_note:
            "Audio-only baseline; does not match the initial bilabial seal observed at 180 ms.",
        },
      ],
      viseme_rationale:
        "Two distinct bilabial seals at onset and close match 'please' and 'volume' or 'mute', contradicting 'Turn on the TV'.",
      binary_repair_question: "Would you like the TV volume lowered or muted?",
      decision_gate: {
        lip_audio_conflict: { noul: 0.79, confidence: 0.79 },
        negation_flip_risk: { noul: 0.34, confidence: 0.34 },
        routing_action: {
          choice: "confirm_3_cards",
          confidence: 0.82,
          probabilities: {
            confirm_3_cards: 0.82,
            highlight_negation_guard: 0.11,
            binary_yes_no_first: 0.07,
          },
        },
        auto_voice_allowed: false,
      },
    },
  },
  {
    id: "bilabial_homophene_limit",
    title: "A case our system got wrong",
    is_honesty_limit_case: true,
    context_note:
      "Honest intra-viseme limit case: /p, b, m/ share one identical bilabial lip seal at 30 FPS",
    intended_meaning: "Pass the mat, please.",
    audio_only_baseline: {
      transcript: "Pass the bat, please.",
      failure_mode:
        "Under heavy masking noise, voicing (/b/ vs /p/) and nasalization (/m/) are lost in audio AND look identical on external lip landmarks.",
    },
    duration_ms: 2100,
    bilabial_window_ms: [760, 900],
    bilabial_Window_ms: [760, 900],
    kinematics: {
      fps: 30,
      frame_count: 63,
      bilabial_closure_count: 3,
      longest_bilabial_seal_ms: 140,
      mouth_close_peak: 0.86,
      mouth_pucker_peak: 0.18,
      jaw_open_peak: 0.44,
      head_shake_detected: false,
      head_nod_detected: false,
      frames: generateKinematicsFrames({
        durationMs: 2100,
        bilabialWindow: [760, 900],
        peakMouthClose: 0.86,
        peakPucker: 0.18,
        peakJaw: 0.44,
        headShake: false,
        headNod: false,
        seed: 5,
      }),
    },
    sample_audio_wav_b64: synthesizeDeterministicSpeechWavBase64(2100, 5),
    precomputed_analysis: {
      session_nonce: "demo_bilabial_homophene_limit",
      source: "scripted_illustrative_trace",
      model_used: "scripted-fixture",
      decision_model_used: "scripted-fixture",
      candidate_set_token: "offline_fixture_token",
      candidates: [
        {
          id: "cand_1",
          rank: 1,
          text: "Pass the bat, please.",
          viseme_match_note:
            "Rank 1 missed the speaker's intended 'mat' because /p, b, m/ produce an indistinguishable 140 ms bilabial seal.",
        },
        {
          id: "cand_2",
          rank: 2,
          text: "Pass the mat, please.",
          viseme_match_note:
            "Intended phrase preserved in the top-3 confirmation deck so the speaker can select it instead of a silent overwrite.",
        },
        {
          id: "cand_3",
          rank: 3,
          text: "Pass the pat, please.",
          viseme_match_note:
            "Third /p, b, m/ bilabial homophene with identical lip kinematics.",
        },
      ],
      viseme_rationale:
        "Known articulatory limit (Bear & Harvey 2017): /p/, /b/, and /m/ share the same bilabial closure viseme at 30 FPS. Our Rank-1 guess ('bat') was wrong, so the confirmation policy opens a 1-turn yes or no question while keeping voicing locked.",
      binary_repair_question: "Did you mean the floor mat rather than a bat?",
      decision_gate: {
        lip_audio_conflict: { noul: 0.72, confidence: 0.72 },
        negation_flip_risk: { noul: 0.12, confidence: 0.12 },
        routing_action: {
          choice: "binary_yes_no_first",
          confidence: 0.77,
          probabilities: {
            confirm_3_cards: 0.2,
            highlight_negation_guard: 0.03,
            binary_yes_no_first: 0.77,
          },
        },
        auto_voice_allowed: false,
      },
    },
  },
];
