export type WorkspaceTab = "sandbox" | "live" | "benchmark";
export type ThemeMode = "daylight" | "ink";

export type AnalysisSource =
  | "recorded_real_capture"
  | "scripted_illustrative_trace"
  | "live_gemini_api"
  | "deterministic_fallback";

export type VoiceSource = "live_gemini_tts" | "deterministic_fallback";

export interface HealthResponse {
  status: string;
  api_version: string;
  gemini_key_configured: boolean;
  models: {
    multimodal_candidates: string;
    decision_gate: string;
    live_repair: string;
    confirmed_tts: string;
  };
  store_policy: boolean;
  live_quota_remaining_today: number;
}

export interface KinematicsFrame {
  t_ms: number;
  mouth_close: number;
  mouth_pucker: number;
  jaw_open: number;
  lip_aperture: number;
  lip_spread: number;
  head_yaw_deg: number;
  head_pitch_deg: number;
}

export interface KinematicsSummary {
  fps: number;
  frame_count: number;
  bilabial_closure_count: number;
  longest_bilabial_seal_ms: number;
  mouth_close_peak: number;
  mouth_pucker_peak: number;
  jaw_open_peak: number;
  head_shake_detected: boolean;
  head_nod_detected: boolean;
  frames?: KinematicsFrame[];
}

export interface CandidateItem {
  id: string;
  rank: number;
  text: string;
  viseme_match_note: string;
}

export interface DecisionNoulMetric {
  noul: number;
  confidence: number;
}

export interface DecisionRoutingAction {
  choice: "confirm_3_cards" | "highlight_negation_guard" | "binary_yes_no_first" | string;
  confidence: number;
  probabilities: Record<string, number>;
}

export interface DecisionGate {
  lip_audio_conflict: DecisionNoulMetric;
  negation_flip_risk: DecisionNoulMetric;
  routing_action: DecisionRoutingAction;
  auto_voice_allowed: boolean;
}

export interface AnalysisPayload {
  session_nonce: string;
  source: AnalysisSource;
  model_used: string;
  decision_model_used: string;
  candidate_set_token?: string;
  candidates: CandidateItem[];
  viseme_rationale: string;
  binary_repair_question: string;
  decision_gate: DecisionGate;
  latency_ms?: number;
  live_audio_baseline_transcript?: string | null;
}

export interface AudioOnlyBaseline {
  transcript: string;
  failure_mode: string;
}

export interface ScenarioItem {
  id: string;
  title: string;
  is_honesty_limit_case: boolean;
  context_note: string;
  intended_meaning: string;
  audio_only_baseline: AudioOnlyBaseline;
  duration_ms: number;
  bilabial_Window_ms?: [number, number];
  bilabial_window_ms?: [number, number];
  kinematics: KinematicsSummary;
  sample_audio_wav_b64: string;
  mouth_strip_jpeg_b64?: string | null;
  media_attribution?: string;
  precomputed_analysis: AnalysisPayload;
}

export interface ScenariosResponse {
  scenarios: ScenarioItem[];
}

export interface AnalyzeRequest {
  audio_wav_b64: string;
  audio_mime_type: string;
  mouth_strip_jpeg_b64: string | null;
  kinematics: KinematicsSummary;
  audio_only_hint: string | null;
  scenario_id: string | null;
  include_audio_baseline?: boolean;
}

export type ConfirmationMethod =
  | "tap"
  | "keyboard"
  | "head_nod"
  | "binary_repair_confirm";

export interface ConfirmRequest {
  session_nonce: string;
  candidate_id: string;
  confirmed_text: string;
  confirmation_method: ConfirmationMethod;
  candidate_set_token: string;
}

export interface ConfirmResponse {
  confirmation_token: string;
  confirmed_text: string;
  issued_at: number;
  expires_in_seconds: number;
}

export interface VoiceConfirmedRequest {
  session_nonce: string;
  confirmed_text: string;
  confirmation_token: string;
  voice?: string;
}

export interface VoiceConfirmedResponse {
  source?: VoiceSource;
  audio_wav_b64: string;
  mime_type: string;
  model_used: string;
  provenance_label: string;
  confirmed_text: string;
  latency_ms: number;
}

export interface LiveSessionRequest {
  session_nonce: string;
  binary_repair_question: string;
  prior_candidates: string[];
  candidate_set_token: string;
}

export interface LiveSessionResponse {
  live_available: boolean;
  interaction_id?: string;
  auth_token?: string;
  model_used?: string;
  api_version?: string;
  reason?: string;
  live_quota_remaining_today: number;
  fallback_endpoint: string;
}

export interface RepairTurnRequest {
  session_nonce: string;
  binary_repair_question: string;
  yes_no_answer: "yes" | "no";
  prior_candidates: string[];
  extra_hint: string | null;
  candidate_set_token?: string;
}

export interface RepairTurnResponse {
  session_nonce: string;
  candidate_set_token?: string;
  candidates: CandidateItem[];
  followup_yes_no_question: string;
  model_used: string;
}

export interface BenchmarkArm {
  arm_id: string;
  label: string;
  speaker_macro_wer: number | null;
  exact_top1_rate?: number | null;
  recall_at_3: number | null;
  negation_preservation_rate: number | null;
  unconfirmed_silent_overwrite_rate: number | null;
  auto_accept_coverage?: number | null;
  oof_ece: number | null;
  oof_brier: number | null;
  latency_p50_ms: number | null;
  latency_p95_ms: number | null;
}

export interface ContrastStratumMetrics {
  n: number;
  b2_audio_wer: number;
  b3_audiovisual_wer: number;
  wer_delta_b3_minus_b2: number;
  b2_audio_recall_at_3: number;
  b3_audiovisual_recall_at_3: number;
}

export interface BenchmarkSummary {
  generated_at: string;
  citation_torgo: string;
  citation_cremad: string;
  citation_grid?: string;
  protocol: {
    dataset_source?: string;
    validation_scheme?: string;
    speaker_overlap_pct: number | null;
    mic_deduplicated: boolean;
    out_of_fold_calibration: boolean;
    raw_patient_files_committed: number;
    utterance_count: number | null;
    speaker_count: number | null;
    mean_mediapipe_face_detection_rate?: number | null;
  };
  arms: BenchmarkArm[];
  contrast_breakdown?: Record<string, ContrastStratumMetrics>;
  intra_viseme_honesty_note: string;
  supplementary_track_a_torgo?: {
    generated_at?: string;
    protocol?: Record<string, unknown>;
    arms?: BenchmarkArm[];
  } | null;
}

export function getBilabialWindow(scenario: ScenarioItem): [number, number] {
  return scenario.bilabial_window_ms ?? scenario.bilabial_Window_ms ?? [420, 560];
}

export function formatAnalysisSourceLabel(
  source: AnalysisSource | string,
  modelUsed: string
): string {
  if (source === "live_gemini_api") {
    return `Live Gemini API (${modelUsed})`;
  }
  if (source === "recorded_real_capture") {
    return `Track-B benchmark capture (${modelUsed} candidates + editorial notes)`;
  }
  if (source === "deterministic_fallback") {
    return "Offline deterministic fallback (no server key)";
  }
  return "Scripted illustrative trace";
}
