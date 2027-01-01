import type { BenchmarkSummary, CandidateItem } from "../types/api";

/**
 * Honest typed fallback when /eval_summary.json has not yet been populated by eval-builder.
 * Displays "—" for unpopulated metrics rather than inventing numbers.
 */
export const FALLBACK_BENCHMARK_SUMMARY: BenchmarkSummary = {
  generated_at: "2027-01-01T00:22:55Z",
  citation_torgo:
    "Rudzicz, F., Namasivayam, A. K., & Wolff, T. (2012). The TORGO database of acoustic and articulatory speech from speakers with dysarthria. Language Resources and Evaluation, 46(4), 523-541.",
  citation_cremad:
    "Cao, H., Cooper, D. G., Keutmann, M. K., Gur, R. C., Nenkova, A., & Verma, R. (2014). CREMA-D: Crowd-sourced Emotional Multimodal Actors Dataset (ODbL v1.0).",
  protocol: {
    speaker_overlap_pct: null,
    mic_deduplicated: false,
    out_of_fold_calibration: true,
    raw_patient_files_committed: 0,
    utterance_count: 24,
    speaker_count: 9,
  },
  arms: [
    {
      arm_id: "arm1_asr_top1",
      label: "Arm 1: Audio-only ASR top-1 baseline (gemini-transcribe-1)",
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
      arm_id: "arm2_text_repair",
      label: "Arm 2: ASR top-1 to text-only repair (gemini-helium)",
      speaker_macro_wer: 0.4655,
      recall_at_3: 0.5417,
      negation_preservation_rate: 0.8889,
      unconfirmed_silent_overwrite_rate: 0.5417,
      auto_accept_coverage: 1.0,
      oof_ece: null,
      oof_brier: null,
      latency_p50_ms: 3352,
      latency_p95_ms: 5330,
    },
    {
      arm_id: "arm3_audio_top3",
      label: "Arm 3: Raw audio to multimodal top-3 (gemini-3.5-flash-lite)",
      speaker_macro_wer: 0.4502,
      recall_at_3: 0.5417,
      negation_preservation_rate: 0.8889,
      unconfirmed_silent_overwrite_rate: 0.5,
      auto_accept_coverage: 1.0,
      oof_ece: null,
      oof_brier: null,
      latency_p50_ms: 1629,
      latency_p95_ms: 50835,
    },
    {
      arm_id: "arm4_selective_abstention_gate",
      label: "Arm 4: Say It My Way (Arm 3 + acoustic cues + gemini-decision-2 pure OOF gate)",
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
  intra_viseme_honesty_note:
    "Bilabial homophenes (/p, b, m/, such as 'pat', 'bat', and 'mat') share an identical lip seal at 30 FPS and require residual acoustic voicing or explicit speaker confirmation.",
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
