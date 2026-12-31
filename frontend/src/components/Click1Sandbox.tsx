import { useEffect, useRef, useState } from "react";
import {
  AlertTriangle,
  CheckCircle2,
  HelpCircle,
  Play,
  ShieldCheck,
  Volume2,
  Waves,
} from "lucide-react";
import type { CandidateOption, DemoTrace, VoiceConfirmedResponse } from "../types";

interface Click1SandboxProps {
  onRequestLiveRepair: (question: string, candidates: string[]) => void;
}

export function Click1Sandbox({ onRequestLiveRepair }: Click1SandboxProps) {
  const [demos, setDemos] = useState<DemoTrace[]>([]);
  const [activeIdx, setActiveIdx] = useState(0);
  const [phase, setPhase] = useState<"idle" | "analyzing" | "blocked" | "confirmed">("blocked");
  const [confirmedCand, setConfirmedCand] = useState<CandidateOption | null>(null);
  const [voiceResult, setVoiceResult] = useState<VoiceConfirmedResponse | null>(null);
  const [loadingVoice, setLoadingVoice] = useState(false);
  const [showYesNo, setShowYesNo] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [lipTick, setLipTick] = useState(0);
  const audioRef = useRef<HTMLAudioElement | null>(null);

  useEffect(() => {
    fetch("/api/demos")
      .then((r) => r.json())
      .then((data) => {
        if (Array.isArray(data.demos) && data.demos.length > 0) {
          setDemos(data.demos);
        }
      })
      .catch(() => {
        setErrorMsg("Backend offline — start FastAPI on :8000 for live confirmation tokens.");
      });
  }, []);

  useEffect(() => {
    const id = window.setInterval(() => {
      setLipTick((t) => (t + 1) % 60);
    }, 65);
    return () => window.clearInterval(id);
  }, []);

  const demo = demos[activeIdx];

  const handleSelectDemo = (idx: number) => {
    setActiveIdx(idx);
    setConfirmedCand(null);
    setVoiceResult(null);
    setShowYesNo(false);
    setErrorMsg(null);
    setPhase("analyzing");
    window.setTimeout(() => setPhase("blocked"), 420);
  };

  const handleConfirmCandidate = async (cand: CandidateOption) => {
    if (!demo) return;
    setLoadingVoice(true);
    setErrorMsg(null);
    try {
      const resp = await fetch("/api/voice-confirmed", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          session_id: demo.session_id,
          candidate_id: cand.id,
          text: cand.text,
          confirmation_token: cand.confirmation_token,
        }),
      });
      if (!resp.ok) {
        const err = await resp.json().catch(() => ({}));
        throw new Error(err.detail || "Confirmation token rejected");
      }
      const data: VoiceConfirmedResponse = await resp.json();
      setConfirmedCand(cand);
      setVoiceResult(data);
      setPhase("confirmed");
      setShowYesNo(false);

      if (data.audio_b64 && audioRef.current) {
        audioRef.current.src = `data:${data.mime_type};base64,${data.audio_b64}`;
        audioRef.current.play().catch(() => {});
      }
    } catch (e) {
      setErrorMsg(e instanceof Error ? e.message : "Failed to voice confirmed phrase");
    } finally {
      setLoadingVoice(false);
    }
  };

  const handlePlayOriginalPreview = () => {
    if (!demo || typeof window === "undefined") return;
    if ("speechSynthesis" in window) {
      window.speechSynthesis.cancel();
      const utter = new SpeechSynthesisUtterance(demo.audio_only_guess);
      utter.rate = 0.85;
      utter.volume = 0.45;
      window.speechSynthesis.speak(utter);
    }
  };

  if (!demo) {
    return (
      <div className="rounded-2xl border border-slate-200 bg-white p-8 text-center text-slate-600 shadow-sm">
        {errorMsg || "Loading 15-second judge sandbox..."}
      </div>
    );
  }

  // Simulated 30-FPS bilabial closure pulse around tick 22-28
  const isBilabialSeal = lipTick >= 20 && lipTick <= 28;
  const mouthOpenPx = isBilabialSeal ? 2 : 8 + Math.round(Math.sin(lipTick * 0.35) * 6 + 6);

  return (
    <section aria-label="15-Second Judge Sandbox" className="space-y-5">
      <audio ref={audioRef} className="hidden" />

      {/* Scenario Selector Pills */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex flex-wrap items-center gap-2">
          <span className="text-sm font-semibold text-slate-600 mr-1">
            Click-1 Starter Clips (Mute-Safe):
          </span>
          {demos.map((d, idx) => (
            <button
              key={d.id}
              type="button"
              onClick={() => handleSelectDemo(idx)}
              className={`rounded-full px-4 py-2 text-sm font-semibold transition cursor-pointer ${
                idx === activeIdx
                  ? "bg-teal-700 text-white shadow-sm"
                  : "bg-white text-slate-700 border border-slate-200 hover:border-teal-600"
              }`}
            >
              {d.title}
            </button>
          ))}
        </div>

        <button
          type="button"
          onClick={handlePlayOriginalPreview}
          className="inline-flex items-center gap-2 rounded-lg border border-slate-300 bg-white px-3.5 py-2 text-sm font-medium text-slate-700 hover:bg-slate-50 cursor-pointer"
        >
          <Play className="h-4 w-4 text-teal-700" />
          Play Noisy Audio Preview
        </button>
      </div>

      {/* Side-by-Side Silent Overwrite Caught Card */}
      <div className="grid gap-4 md:grid-cols-2">
        {/* Left: Audio-Only Baseline */}
        <div className="rounded-2xl border-2 border-red-200 bg-red-50/60 p-5 flex flex-col justify-between">
          <div>
            <div className="flex items-center justify-between gap-2 mb-3">
              <span className="inline-flex items-center gap-1.5 rounded-full bg-red-100 px-3 py-1 text-xs font-bold text-red-800">
                <AlertTriangle className="h-3.5 w-3.5" />
                Audio-Only Baseline
              </span>
              <span className="text-xs font-medium text-red-700">{demo.setting}</span>
            </div>

            <div className="rounded-xl bg-white border border-red-200 p-4 my-3">
              <p className="text-xs font-semibold text-slate-500 mb-1">
                Silently locked in wrong guess:
              </p>
              <p className="text-2xl font-bold text-red-700 tracking-tight">
                “{demo.audio_only_guess}”
              </p>
            </div>
          </div>

          <div className="flex items-center gap-2 text-xs text-red-800 font-medium">
            <Waves className="h-4 w-4 shrink-0" />
            <span>Weak airflow + background noise dropped negation &amp; bilabial onset.</span>
          </div>
        </div>

        {/* Right: Say It My Way (Audio + 30-FPS Lip) */}
        <div className="rounded-2xl border-2 border-teal-600/30 bg-white p-5 shadow-sm flex flex-col justify-between">
          <div>
            <div className="flex flex-wrap items-center justify-between gap-2 mb-3">
              <span className="inline-flex items-center gap-1.5 rounded-full bg-teal-50 border border-teal-200 px-3 py-1 text-xs font-bold text-teal-800">
                <ShieldCheck className="h-3.5 w-3.5" />
                Say It My Way · Audio + 30-FPS Lip
              </span>
              <span
                className={`rounded-full px-2.5 py-0.5 text-xs font-bold ${
                  isBilabialSeal
                    ? "bg-amber-100 text-amber-900 ring-2 ring-amber-400"
                    : "bg-slate-100 text-slate-700"
                }`}
              >
                {isBilabialSeal ? `BILABIAL SEAL (${demo.bilabial_highlight_ms}ms)` : "30 FPS Tracking"}
              </span>
            </div>

            {/* Animated 30-FPS Lip Mesh & Aperture Visualizer */}
            <div className="grid grid-cols-[120px_1fr] items-center gap-4 rounded-xl bg-slate-900 p-3.5 text-white my-3">
              <svg
                viewBox="0 0 120 70"
                className="w-full h-16"
                aria-label="30-FPS lip contour animation"
              >
                <path
                  d={`M 18 35 Q 40 ${35 - mouthOpenPx * 0.9} 60 ${35 - mouthOpenPx * 0.7} Q 80 ${
                    35 - mouthOpenPx * 0.9
                  } 102 35`}
                  fill="none"
                  stroke={isBilabialSeal ? "#FBBF24" : "#2DD4BF"}
                  strokeWidth="3.5"
                  strokeLinecap="round"
                />
                <path
                  d={`M 18 35 Q 40 ${35 + mouthOpenPx} 60 ${35 + mouthOpenPx * 1.1} Q 80 ${
                    35 + mouthOpenPx
                  } 102 35`}
                  fill="none"
                  stroke={isBilabialSeal ? "#FBBF24" : "#2DD4BF"}
                  strokeWidth="3.5"
                  strokeLinecap="round"
                />
                {[18, 40, 60, 80, 102].map((x) => (
                  <circle
                    key={x}
                    cx={x}
                    cy={35}
                    r="2.4"
                    fill={isBilabialSeal ? "#FEF08A" : "#99F6E4"}
                  />
                ))}
              </svg>

              <div className="space-y-1.5">
                <p className="text-xs font-semibold text-teal-300">{demo.viseme_event}</p>
                <div className="flex flex-wrap gap-2 text-xs">
                  <span className="rounded bg-slate-800 px-2 py-0.5 text-amber-300 font-semibold">
                    lip_audio_conflict: {(demo.decision_gates.lip_audio_conflict * 100).toFixed(0)}%
                  </span>
                  <span className="rounded bg-slate-800 px-2 py-0.5 text-rose-300 font-semibold">
                    negation_flip_risk: {(demo.decision_gates.negation_flip_risk * 100).toFixed(0)}%
                  </span>
                </div>
              </div>
            </div>
          </div>

          <div className="flex items-center justify-between text-xs font-semibold text-teal-800">
            <span>Gate ({demo.decision_gates.gate_model.replace("models/", "")}): Silent overwrite BLOCKED</span>
            <span>{phase === "confirmed" ? "Confirmed by speaker" : "Awaiting speaker tap"}</span>
          </div>
        </div>
      </div>

      {/* 3 Giant High-Contrast Confirmation Cards + None of these */}
      <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <h2 className="text-lg font-bold text-slate-900">
            Tap what you meant — AI voices ONLY your confirmed words
          </h2>
          <span className="text-xs font-medium text-slate-500">
            Cryptographically gated via HMAC confirmation token
          </span>
        </div>

        <div className="grid gap-3 md:grid-cols-3">
          {demo.candidates.map((cand, idx) => {
            const isConfirmed = confirmedCand?.id === cand.id;
            return (
              <button
                key={cand.id}
                type="button"
                disabled={loadingVoice}
                onClick={() => handleConfirmCandidate(cand)}
                className={`text-left rounded-xl border-2 p-4 transition cursor-pointer flex flex-col justify-between min-h-[124px] ${
                  isConfirmed
                    ? "border-emerald-600 bg-emerald-50 ring-2 ring-emerald-500/30"
                    : "border-slate-200 bg-slate-50/70 hover:border-teal-600 hover:bg-teal-50/40"
                }`}
              >
                <div>
                  <div className="flex items-center justify-between gap-2 mb-2">
                    <span className="text-xs font-bold text-slate-500">Option {idx + 1}</span>
                    <span className="rounded-full bg-white px-2 py-0.5 text-xs font-bold text-teal-800 border border-slate-200">
                      {(cand.confidence * 100).toFixed(0)}% match
                    </span>
                  </div>
                  <p className="text-lg font-bold text-slate-900 leading-snug">“{cand.text}”</p>
                </div>
                <p className="text-xs text-slate-600 mt-3">{cand.viseme_match_note}</p>
              </button>
            );
          })}
        </div>

        <div className="flex flex-wrap items-center justify-between gap-3 pt-1">
          <button
            type="button"
            onClick={() => setShowYesNo((s) => !s)}
            className="inline-flex items-center gap-2 rounded-xl border-2 border-slate-300 bg-white px-4 py-2.5 text-sm font-bold text-slate-800 hover:border-slate-500 cursor-pointer"
          >
            <HelpCircle className="h-4 w-4 text-amber-600" />
            None of these — ask 1 yes/no
          </button>

          {voiceResult && (
            <div className="inline-flex items-center gap-2.5 rounded-xl bg-emerald-700 px-4 py-2.5 text-sm font-bold text-white shadow-sm">
              <CheckCircle2 className="h-4 w-4 shrink-0" />
              <span>Confirmed: “{voiceResult.confirmed_text}”</span>
              <span className="rounded bg-emerald-900/60 px-2 py-0.5 text-xs font-semibold inline-flex items-center gap-1">
                <Volume2 className="h-3.5 w-3.5" />
                {voiceResult.ai_voiced_label} · SynthID
              </span>
            </div>
          )}
        </div>

        {showYesNo && (
          <div className="rounded-xl border border-amber-300 bg-amber-50 p-4 flex flex-wrap items-center justify-between gap-3">
            <div>
              <p className="text-xs font-bold text-amber-900">1-Turn Binary Repair Question</p>
              <p className="text-base font-bold text-slate-900">{demo.yes_no_question}</p>
            </div>
            <div className="flex items-center gap-2">
              <button
                type="button"
                onClick={() => handleConfirmCandidate(demo.candidates[0])}
                className="rounded-lg bg-emerald-700 px-4 py-2 text-sm font-bold text-white hover:bg-emerald-800 cursor-pointer"
              >
                Yes (Confirm #1)
              </button>
              <button
                type="button"
                onClick={() =>
                  onRequestLiveRepair(
                    demo.yes_no_question,
                    demo.candidates.map((c) => c.text)
                  )
                }
                className="rounded-lg bg-slate-900 px-4 py-2 text-sm font-bold text-white hover:bg-slate-800 cursor-pointer"
              >
                No — Open Live Repair
              </button>
            </div>
          </div>
        )}

        {errorMsg && (
          <p className="text-sm font-medium text-red-700 bg-red-50 border border-red-200 rounded-lg px-3 py-2">
            {errorMsg}
          </p>
        )}
      </div>
    </section>
  );
}
