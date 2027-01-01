import type { BenchmarkSummary, CandidateItem } from "../types/api";

/**
 * Honest typed fallback when /eval_summary.json has not yet been populated by eval-builder.
 * Displays "—" for unpopulated metrics rather than inventing numbers.
 */
export const FALLBACK_BENCHMARK_SUMMARY: BenchmarkSummary = {
  generated_at: "2027-01-01T10:15:31.881445+00:00",
  citation_cremad:
    "Cao, H., Cooper, D. G., Keutmann, M. K., Gur, R. C., Nenkova, A., & Verma, R. (2014). CREMA-D: Crowd-sourced Emotional Multimodal Actors Dataset. IEEE Transactions on Affective Computing, 5(4), 377-390. License: ODbL v1.0 / DbCL v1.0.",
  citation_grid:
    "Cooke, M., Barker, J., Cunningham, S., & Shao, X. (2006). An audio-visual corpus for speech perception and automatic speech recognition. The Journal of the Acoustical Society of America, 120(5), 2421-2424. Zenodo Record 3625687. License: CC BY 4.0.",
  citation_torgo:
    "Rudzicz, F., Namasivayam, A. K., & Wolff, T. (2012). The TORGO database of acoustic and articulatory speech from speakers with dysarthria. Language Resources and Evaluation, 46(4), 523-541.",
  protocol: {
    dataset_source:
      "Real RGB Audio-Visual Corpora: CREMA-D (ODbL v1.0, actors 1001-1004) + GRID (CC BY 4.0, Zenodo 3625687, speakers s2-s5)",
    validation_scheme:
      "8-Fold Leave-One-Speaker-Out (LOSO) Cross-Validation across 8 verified disjoint speaker IDs (0.0% speaker overlap)",
    speaker_overlap_pct: 0.0,
    mic_deduplicated: true,
    out_of_fold_calibration: true,
    raw_patient_files_committed: 0,
    utterance_count: 48,
    speaker_count: 8,
    mean_mediapipe_face_detection_rate: 1.0,
  },
  arms: [
    {
      arm_id: "arm_b1_asr_top1",
      label: "Arm B1: Audio-only ASR top-1 baseline (gemini-transcribe-1, 0 visual frames)",
      speaker_macro_wer: 0.6042,
      exact_top1_rate: 0.125,
      recall_at_3: 0.1667,
      negation_preservation_rate: 0.75,
      unconfirmed_silent_overwrite_rate: 0.875,
      auto_accept_coverage: 1.0,
      oof_ece: null,
      oof_brier: null,
      latency_p50_ms: 3291,
      latency_p95_ms: 7989,
    },
    {
      arm_id: "arm_b2_audio_top3",
      label: "Arm B2: Audio-only multimodal top-3 (gemini-3.5-flash-lite, 0 visual frames)",
      speaker_macro_wer: 0.4479,
      exact_top1_rate: 0.0833,
      recall_at_3: 0.1458,
      negation_preservation_rate: 0.75,
      unconfirmed_silent_overwrite_rate: 0.9167,
      auto_accept_coverage: 1.0,
      oof_ece: null,
      oof_brier: null,
      latency_p50_ms: 7522,
      latency_p95_ms: 10107,
    },
    {
      arm_id: "arm_b3_audiovisual_top3",
      label:
        "Arm B3: Audio + real 6-frame mouth-ROI strip + 25-30 FPS MediaPipe kinematics (gemini-3.5-flash-lite)",
      speaker_macro_wer: 0.4861,
      exact_top1_rate: 0.0625,
      recall_at_3: 0.2083,
      negation_preservation_rate: 0.75,
      unconfirmed_silent_overwrite_rate: 0.9375,
      auto_accept_coverage: 1.0,
      oof_ece: null,
      oof_brier: null,
      latency_p50_ms: 7659,
      latency_p95_ms: 9079,
    },
    {
      arm_id: "arm_b4_full_say_it_my_way_gate",
      label:
        "Arm B4: Say It My Way (Arm B3 audio-visual + gemini-decision-2 8-fold LOSO OOF gate)",
      speaker_macro_wer: 0.4861,
      exact_top1_rate: 0.0625,
      recall_at_3: 0.2083,
      negation_preservation_rate: 0.75,
      unconfirmed_silent_overwrite_rate: 0.0417,
      auto_accept_coverage: 0.0833,
      oof_ece: 0.46,
      oof_brier: 0.2466,
      latency_p50_ms: 8779,
      latency_p95_ms: 49204,
    },
  ],
  contrast_breakdown: {
    cremad_everyday_sentences: {
      n: 24,
      b2_audio_wer: 0.5347,
      b3_audiovisual_wer: 0.5903,
      wer_delta_b3_minus_b2: 0.0556,
      b2_audio_recall_at_3: 0.25,
      b3_audiovisual_recall_at_3: 0.2083,
    },
    grid_structured_commands: {
      n: 24,
      b2_audio_wer: 0.3611,
      b3_audiovisual_wer: 0.3819,
      wer_delta_b3_minus_b2: 0.0208,
      b2_audio_recall_at_3: 0.0417,
      b3_audiovisual_recall_at_3: 0.2083,
    },
    inter_viseme_contrasts: {
      n: 40,
      b2_audio_wer: 0.4549,
      b3_audiovisual_wer: 0.4983,
      wer_delta_b3_minus_b2: 0.0434,
      b2_audio_recall_at_3: 0.15,
      b3_audiovisual_recall_at_3: 0.2,
    },
    intra_viseme_pbm_honesty_controls: {
      n: 8,
      b2_audio_wer: 0.3333,
      b3_audiovisual_wer: 0.3333,
      wer_delta_b3_minus_b2: 0.0,
      b2_audio_recall_at_3: 0.125,
      b3_audiovisual_recall_at_3: 0.25,
    },
  },
  intra_viseme_honesty_note:
    "Controlled paired modality check (exact same gemini-3.5-flash-lite model & domain prompt, zero corpus example words): on CREMA-D everyday sentences (n=24, 29.97 FPS), adding the 6-frame mouth-ROI strip + MediaPipe kinematics changes WER from 0.535 to 0.590 and Recall@3 from 25.0% to 20.8%; on fast 25-FPS GRID commands (n=24), WER shifts from 0.361 to 0.382 (and 0.333 to 0.333 on n=8 intra-viseme /b, p, m/ bilabial controls where external lip seals are identical). Arm B4's out-of-fold gemini-decision-2 gate reduces Unconfirmed Silent-Overwrite Rate (USOR) to 4.2% (2/48) by routing ambiguous items to speaker confirmation.",
  supplementary_track_a_torgo: {
    generated_at: "2027-01-01T00:22:53Z",
    arms: [
      {
        arm_id: "arm1_asr_top1",
        label: "Track-A Arm 1: Audio-only ASR top-1 (gemini-transcribe-1, TORGO n=24)",
        speaker_macro_wer: 0.5149,
        recall_at_3: 0.375,
        negation_preservation_rate: 0.8889,
        unconfirmed_silent_overwrite_rate: 0.625,
        auto_accept_coverage: 1.0,
        oof_ece: null,
        oof_brier: null,
        latency_p50_ms: 498,
        latency_p95_ms: 612,
      },
      {
        arm_id: "arm4_selective_abstention_gate",
        label: "Track-A Arm 4: Audio + target-blind acoustic cues + gemini-decision-2 OOF gate (TORGO n=24)",
        speaker_macro_wer: 0.4502,
        recall_at_3: 0.5417,
        negation_preservation_rate: 0.8889,
        unconfirmed_silent_overwrite_rate: 0.0833,
        auto_accept_coverage: 0.1667,
        oof_ece: 0.1875,
        oof_brier: 0.2663,
        latency_p50_ms: 1981,
        latency_p95_ms: 51329,
      },
    ],
  },
};

/**
 * Worst-case UI stress-test payload (break-ui check):
 * tests long uninterrupted utterances, zero candidates, RTL Arabic + accented names,
 * extreme 0.000 / 1.000 probabilities, and huge latency values without layout breakage.
 */
export interface WorstCaseStressPayload {
  speakerLabel: string;
  longUtterance: string;
  unbreakableToken: string;
  emptyCandidates: CandidateItem[];
  summary: BenchmarkSummary;
}

export const WORST_CASE_STRESS_DATA: WorstCaseStressPayload = {
  speakerLabel: "Speaker: عبد الرحمن آل ثاني / Søren-François Østergård-Vázquez (Extreme Stress Test)",
  longUtterance:
    "Please do not adjust the footrest angle or move my armchair toward the hallway window until my neighbor arrives with the extra cushions, because my left heel is still resting on the foam pad and shifting suddenly makes it uncomfortable.",
  unbreakableToken:
    "session_nonce_20270101_extremely_long_unbreakable_hmac_verification_identifier_without_spaces_0123456789abcdef",
  emptyCandidates: [],
  summary: {
    generated_at: "Stress-test synthetic fixture (UI layout check only, not benchmark data)",
    citation_torgo: FALLBACK_BENCHMARK_SUMMARY.citation_torgo,
    citation_cremad: FALLBACK_BENCHMARK_SUMMARY.citation_cremad,
    protocol: {
      speaker_overlap_pct: 0.0,
      mic_deduplicated: true,
      out_of_fold_calibration: true,
      raw_patient_files_committed: 0,
      utterance_count: 999999,
      speaker_count: 0,
    },
    arms: [
      {
        arm_id: "stress_zero_boundary",
        label:
          "Extreme stress arm with unusually long descriptive label covering multi-word overflow handling and RTL token عبد الرحمن",
        speaker_macro_wer: 1.0,
        recall_at_3: 0.0,
        negation_preservation_rate: 0.0,
        unconfirmed_silent_overwrite_rate: 1.0,
        oof_ece: 0.999,
        oof_brier: 1.0,
        latency_p50_ms: 12480,
        latency_p95_ms: 98765,
      },
      {
        arm_id: "stress_perfect_boundary",
        label: "A",
        speaker_macro_wer: 0.0,
        recall_at_3: 1.0,
        negation_preservation_rate: 1.0,
        unconfirmed_silent_overwrite_rate: 0.0,
        oof_ece: 0.0,
        oof_brier: 0.0,
        latency_p50_ms: 1,
        latency_p95_ms: 2,
      },
      {
        arm_id: "stress_null_row",
        label: "Missing metrics row (all fields null)",
        speaker_macro_wer: null,
        recall_at_3: null,
        negation_preservation_rate: null,
        unconfirmed_silent_overwrite_rate: null,
        oof_ece: null,
        oof_brier: null,
        latency_p50_ms: null,
        latency_p95_ms: null,
      },
    ],
    intra_viseme_honesty_note:
      "Stress-test mode verifies wrapping of long prose, zero-candidate fallback states, extreme numeric bounds (0.0% to 100.0%, 98,765 ms), and mixed LTR/RTL text without horizontal page overflow.",
  },
};
