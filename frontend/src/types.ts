export interface CandidateOption {
  id: string;
  text: string;
  confidence: number;
  viseme_match_note: string;
  confirmation_token: string;
}

export interface DecisionGates {
  lip_audio_conflict: number;
  negation_flip_risk: number;
  overwrite_blocked: boolean;
  gate_model: string;
}

export interface DemoTrace {
  id: string;
  session_id: string;
  title: string;
  setting: string;
  audio_only_guess: string;
  decision_gates: DecisionGates;
  bilabial_highlight_ms: number;
  viseme_event: string;
  candidates: CandidateOption[];
  yes_no_question: string;
}

export interface LipFrameCue {
  t_ms: number;
  mouth_close: number;
  mouth_pucker: number;
  jaw_open: number;
  head_yaw: number;
  head_pitch: number;
}

export interface VoiceConfirmedResponse {
  mode: "live" | "mock";
  tts_model: string;
  confirmed_text: string;
  audio_b64: string;
  mime_type: string;
  ai_voiced_label: string;
  synthid_preserved: boolean;
}
