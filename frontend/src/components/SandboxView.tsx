import { useCallback, useEffect, useRef, useState } from "react";
import { AlertTriangle, Sparkles } from "lucide-react";
import {
  analyzeUtterance,
  confirmCandidate,
  submitRepairTurn,
  voiceConfirmed,
} from "../services/api";
import {
  getBilabialWindow,
  type AnalysisPayload,
  type CandidateItem,
  type ConfirmationMethod,
  type ScenarioItem,
  type VoiceConfirmedResponse,
} from "../types/api";
import { ConfirmationDeck } from "./ConfirmationDeck";
import { DecisionGateMeters } from "./DecisionGateMeters";
import { LipKinematicsCanvas } from "./LipKinematicsCanvas";
import { VoicingBar } from "./VoicingBar";
import { WaveformCanvas } from "./WaveformCanvas";

interface SandboxViewProps {
  scenarios: ScenarioItem[];
  fromBackend: boolean;
  onRequestLiveRepair: (payload: {
    sessionNonce: string;
    question: string;
    candidates: string[];
  }) => void;
}

export function SandboxView({
  scenarios,
  fromBackend,
  onRequestLiveRepair,
}: SandboxViewProps) {
  const [selectedId, setSelectedId] = useState<string>(scenarios[0]?.id ?? "");
  const [activeAnalysis, setActiveAnalysis] = useState<AnalysisPayload | null>(
    scenarios[0]?.precomputed_analysis ?? null
  );
  const [confirmedCandidateId, setConfirmedCandidateId] = useState<string | null>(null);
  const [confirmedText, setConfirmedText] = useState<string | null>(null);
  const [voiceRes, setVoiceRes] = useState<VoiceConfirmedResponse | null>(null);
  const [isConfirming, setIsConfirming] = useState(false);
  const [isLiveChecking, setIsLiveChecking] = useState(false);
  const [liveCheckStatus, setLiveCheckStatus] = useState<string | null>(null);
  const [isRepairLoading, setIsRepairLoading] = useState(false);
  const [repairNote, setRepairNote] = useState<string | null>(null);
  const [voiceError, setVoiceError] = useState<string | null>(null);
  const [playheadMs, setPlayheadMs] = useState(0);
  const [isPlaying, setIsPlaying] = useState(true);
  const [reducedMotion, setReducedMotion] = useState(false);

  const audioRef = useRef<HTMLAudioElement | null>(null);
  const originalAudioRef = useRef<HTMLAudioElement | null>(null);

  const scenario =
    scenarios.find((s) => s.id === selectedId) ?? scenarios[0] ?? null;
  const scenarioId = scenario?.id ?? "";

  // Detect prefers-reduced-motion
  useEffect(() => {
    if (typeof window === "undefined" || typeof window.matchMedia !== "function") {
      return;
    }
    const mq = window.matchMedia("(prefers-reduced-motion: reduce)");
    setReducedMotion(mq.matches);
    const handler = (e: MediaQueryListEvent) => setReducedMotion(e.matches);
    mq.addEventListener?.("change", handler);
    return () => mq.removeEventListener?.("change", handler);
  }, []);

  // Reset stage state only when switching to a different scenario ID
  useEffect(() => {
    const current = scenarios.find((s) => s.id === scenarioId) ?? scenarios[0] ?? null;
    if (!current) return;
    setActiveAnalysis(current.precomputed_analysis);
    setConfirmedCandidateId(null);
    setConfirmedText(null);
    setVoiceRes(null);
    setLiveCheckStatus(null);
    setRepairNote(null);
    setVoiceError(null);
    const win = getBilabialWindow(current);
    setPlayheadMs(Math.round((win[0] + win[1]) / 2));
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [scenarioId]);

  // Smooth 30-FPS requestAnimationFrame timeline loop (honors reduced motion)
  useEffect(() => {
    if (!scenario || !isPlaying || reducedMotion) return;
    let rafId = 0;
    let lastTs = performance.now();
    const duration = Math.max(800, scenario.duration_ms);

    const step = (now: number) => {
      const dt = now - lastTs;
      lastTs = now;
      setPlayheadMs((prev) => (prev + dt) % duration);
      rafId = requestAnimationFrame(step);
    };
    rafId = requestAnimationFrame(step);
    return () => cancelAnimationFrame(rafId);
  }, [scenario, isPlaying, reducedMotion]);

  const handleSelectScenario = (id: string) => {
    setSelectedId(id);
  };

  const handleRunLiveGeminiCheck = async () => {
    if (!scenario) return;
    setIsLiveChecking(true);
    setLiveCheckStatus("Sending 16 kHz WAV and 30-FPS kinematics to POST /api/analyze...");
    setVoiceError(null);
    try {
      const liveResult = await analyzeUtterance({
        audio_wav_b64: scenario.sample_audio_wav_b64,
        audio_mime_type: "audio/wav",
        mouth_strip_jpeg_b64: null,
        kinematics: scenario.kinematics,
        audio_only_hint: scenario.audio_only_baseline.transcript,
        scenario_id: scenario.id,
      });
      setActiveAnalysis(liveResult);
      setConfirmedCandidateId(null);
      setConfirmedText(null);
      setVoiceRes(null);
      setRepairNote(null);
      setLiveCheckStatus(
        `Live check completed via ${liveResult.model_used} + ${liveResult.decision_model_used}` +
          (typeof liveResult.latency_ms === "number" ? ` (${liveResult.latency_ms} ms)` : "")
      );
    } catch (err) {
      setLiveCheckStatus(
        err instanceof Error
          ? `Live API unavailable: ${err.message}. Showing verified cached trace.`
          : "Live API unavailable. Showing verified cached trace."
      );
    } finally {
      setIsLiveChecking(false);
    }
  };

  const playBase64Wav = useCallback((wavB64: string, mime: string, element: HTMLAudioElement | null) => {
    if (!wavB64 || !element) return;
    element.src = `data:${mime};base64,${wavB64}`;
    element.currentTime = 0;
    element.play().catch(() => {
      // Muted/autoplay policies in headless browsers are safe to ignore
    });
  }, []);

  const handleConfirm = useCallback(
    async (candidate: CandidateItem, method: ConfirmationMethod) => {
      if (!activeAnalysis) return;
      setIsConfirming(true);
      setVoiceError(null);
      setConfirmedCandidateId(candidate.id);
      setConfirmedText(candidate.text);
      setVoiceRes(null);

      try {
        const confirmData = await confirmCandidate({
          session_nonce: activeAnalysis.session_nonce,
          candidate_id: candidate.id,
          confirmed_text: candidate.text,
          confirmation_method: method,
        });

        const voiced = await voiceConfirmed({
          session_nonce: activeAnalysis.session_nonce,
          confirmed_text: confirmData.confirmed_text,
          confirmation_token: confirmData.confirmation_token,
          voice: "Kore",
        });

        setVoiceRes(voiced);
        playBase64Wav(voiced.audio_wav_b64, voiced.mime_type || "audio/wav", audioRef.current);
      } catch (err) {
        setVoiceError(
          err instanceof Error
            ? `Speaker confirmed locally; live TTS endpoint returned: ${err.message}`
            : "Speaker confirmed locally; start backend on :8000 for live Gemini TTS audio."
        );
      } finally {
        setIsConfirming(false);
      }
    },
    [activeAnalysis, playBase64Wav]
  );

  const handleRepairAnswer = useCallback(
    async (answer: "yes" | "no") => {
      if (!activeAnalysis) return;
      setIsRepairLoading(true);
      setRepairNote(null);
      setConfirmedCandidateId(null);
      setConfirmedText(null);
      setVoiceRes(null);

      try {
        const refined = await submitRepairTurn({
          session_nonce: activeAnalysis.session_nonce,
          binary_repair_question: activeAnalysis.binary_repair_question,
          yes_no_answer: answer,
          prior_candidates: activeAnalysis.candidates.map((c) => c.text),
          extra_hint: null,
        });
        setActiveAnalysis((prev) =>
          prev
            ? {
                ...prev,
                candidates: refined.candidates,
                binary_repair_question: refined.followup_yes_no_question,
              }
            : prev
        );
        setRepairNote(
          `Updated 3 candidates after "${answer}" response via ${refined.model_used}. Select a card to confirm.`
        );
      } catch {
        // Offline client fallback: reorder candidates deterministically while keeping voicing locked
        setActiveAnalysis((prev) => {
          if (!prev) return prev;
          const nextCandidates =
            answer === "yes"
              ? prev.candidates
              : [...prev.candidates.slice(1), prev.candidates[0]].filter(Boolean);
          return {
            ...prev,
            candidates: nextCandidates.map((c, idx) => ({
              ...c,
              id: `rep_${idx + 1}`,
              rank: idx + 1,
            })),
          };
        });
        setRepairNote(
          `Refined locally after "${answer}" response (offline preview). Select a card to confirm before voicing.`
        );
      } finally {
        setIsRepairLoading(false);
      }
    },
    [activeAnalysis]
  );

  if (!scenario || !activeAnalysis) {
    return null;
  }

  const bilabialWindow = getBilabialWindow(scenario);

  return (
    <div id="panel-sandbox" role="tabpanel" aria-labelledby="tab-sandbox" className="space-y-8">
      <audio ref={audioRef} className="hidden" />
      <audio ref={originalAudioRef} className="hidden" />

      {/* Opening Headline (Razor-sharp, full-width, zero eyebrows/pills/disclaimers) */}
      <div className="space-y-3 pt-2">
        <h1 className="hero-headline">AI should never put wrong words in your mouth.</h1>
        <p className="type-body prose-measure m-0" style={{ color: "var(--text-muted)" }}>
          For adults (18+) with quiet or slurred speech, fusing voice and 30-FPS lip movement
          confirms your exact words before speaking.
        </p>
      </div>

      {/* Connected Segmented Scenario Radio Bar */}
      <div className="space-y-2">
        <div
          className="segmented-track flex flex-wrap max-w-full"
          role="radiogroup"
          aria-label="Choose a replay scenario"
        >
          {scenarios.map((item) => (
            <button
              key={item.id}
              type="button"
              role="radio"
              aria-checked={item.id === scenario.id}
              data-honesty={item.is_honesty_limit_case ? "true" : "false"}
              onClick={() => handleSelectScenario(item.id)}
              className="segmented-option"
            >
              {item.title}
            </button>
          ))}
        </div>
        <p className="type-sm m-0" style={{ color: "var(--text-muted)" }}>
          {scenario.context_note}
          {!fromBackend ? " (Running with built-in offline fixtures)" : ""}
        </p>
      </div>

      {/* Honesty Limit Case Banner when 5th scenario is selected */}
      {scenario.is_honesty_limit_case && (
        <div
          role="note"
          className="rounded-xl p-4 space-y-1.5"
          style={{
            backgroundColor: "var(--state-gate-bg)",
            borderLeft: "4px solid var(--state-gate-border)",
            borderTop: "1px solid var(--state-gate-border)",
            borderRight: "1px solid var(--state-gate-border)",
            borderBottom: "1px solid var(--state-gate-border)",
          }}
        >
          <p className="type-body font-semibold m-0" style={{ color: "var(--state-gate-text)" }}>
            Honest articulatory limit: /p, b, m/ bilabial homophenes
          </p>
          <p className="type-sm prose-measure m-0" style={{ color: "var(--text-primary)" }}>
            External 30-FPS lip landmarks see the exact same lip closure for &ldquo;pat&rdquo;,
            &ldquo;bat&rdquo;, and &ldquo;mat&rdquo;. Our Rank-1 guess was wrong, so
            gemini-decision-2 blocked auto-voicing and kept the speaker&apos;s intended phrase in
            the confirmation deck.
          </p>
        </div>
      )}

      {/* Side-by-Side Comparison Stage */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-stretch">
        {/* Left Column (5 cols): Audio-Only Baseline */}
        <section
          aria-label="Audio-only baseline"
          className="lg:col-span-5 min-w-0 rounded-xl p-6 flex flex-col justify-between gap-5"
          style={{
            backgroundColor: "var(--bg-surface)",
            border: "1px solid var(--border-hairline)",
          }}
        >
          <div className="space-y-4 min-w-0">
            <div className="space-y-1">
              <h2 className="type-heading m-0" style={{ color: "var(--text-primary)" }}>
                Audio-only baseline
              </h2>
              <p className="type-sm m-0" style={{ color: "var(--text-muted)" }}>
                Top-1 acoustic recognition commits a guess without asking.
              </p>
            </div>

            <WaveformCanvas
              wavB64={scenario.sample_audio_wav_b64}
              durationMs={scenario.duration_ms}
              highlightWindowMs={bilabialWindow}
              playheadMs={playheadMs}
            />

            {/* Intercepted Red Overwrite Box */}
            <div
              className="rounded-lg p-4 space-y-2"
              style={{
                backgroundColor: "var(--state-overwrite-bg)",
                borderLeft: "4px solid var(--state-overwrite-border)",
                borderTop: "1px solid var(--state-overwrite-border)",
                borderRight: "1px solid var(--state-overwrite-border)",
                borderBottom: "1px solid var(--state-overwrite-border)",
              }}
            >
              <div
                className="flex items-center gap-2 type-sm font-semibold"
                style={{ color: "var(--state-overwrite-text)" }}
              >
                <AlertTriangle size={16} aria-hidden="true" />
                <span>Silent overwrite intercepted</span>
              </div>
              <p
                className="type-heading m-0 break-words"
                style={{ color: "var(--state-overwrite-text)" }}
              >
                “{scenario.audio_only_baseline.transcript}”
              </p>
              <p className="type-sm m-0" style={{ color: "var(--text-primary)" }}>
                Speaker meant: “{scenario.intended_meaning}”
              </p>
            </div>
          </div>

          <div
            className="pt-4 space-y-3"
            style={{ borderTop: "1px solid var(--border-hairline)" }}
          >
            <p className="type-body m-0" style={{ color: "var(--text-primary)" }}>
              {scenario.audio_only_baseline.failure_mode}
            </p>
            <div
              className="grid grid-cols-2 gap-3 pt-3 type-sm tabular-nums"
              style={{ borderTop: "1px solid var(--border-hairline)" }}
            >
              <div>
                <div style={{ color: "var(--text-muted)" }}>Visual lip cues used</div>
                <div className="font-semibold" style={{ color: "var(--state-overwrite-text)" }}>
                  0 frames (audio only)
                </div>
              </div>
              <div>
                <div style={{ color: "var(--text-muted)" }}>Confirmation step</div>
                <div className="font-semibold" style={{ color: "var(--state-overwrite-text)" }}>
                  Skipped (silent commit)
                </div>
              </div>
            </div>
          </div>
        </section>

        {/* Right Column (7 cols): Say It My Way (Audio + 30-FPS Lip Movement) */}
        <section
          aria-label="Say It My Way audio and 30-FPS lip movement"
          className="lg:col-span-7 min-w-0 rounded-xl p-6 flex flex-col justify-between gap-5"
          style={{
            backgroundColor: "var(--bg-surface)",
            border: "1px solid var(--border-hairline)",
          }}
        >
          <div className="space-y-4 min-w-0">
            <div className="flex flex-wrap xl:flex-nowrap items-start justify-between gap-3">
              <div className="space-y-1 min-w-0">
                <h2 className="type-heading m-0" style={{ color: "var(--text-primary)" }}>
                  Say It My Way: audio + 30-FPS lip movement
                </h2>
                <p className="type-sm m-0" style={{ color: "var(--text-muted)" }}>
                  Lip closures and head motion catch conflicts before any word is spoken.
                </p>
              </div>

              <button
                type="button"
                disabled={isLiveChecking}
                onClick={() => void handleRunLiveGeminiCheck()}
                className="ui-control inline-flex items-center gap-2 rounded-lg px-3.5 py-2 type-sm font-semibold cursor-pointer shrink-0 disabled:opacity-60"
                style={{
                  backgroundColor: "var(--accent-primary)",
                  color: "#FFFFFF",
                  border: "1px solid transparent",
                }}
              >
                <Sparkles size={15} aria-hidden="true" />
                <span>{isLiveChecking ? "Running Gemini API..." : "Run live Gemini API check"}</span>
              </button>
            </div>

            {liveCheckStatus && (
              <p
                role="status"
                className="type-sm m-0"
                style={{ color: "var(--accent-primary)", fontWeight: 600 }}
              >
                {liveCheckStatus}
              </p>
            )}

            <LipKinematicsCanvas
              kinematics={scenario.kinematics}
              durationMs={scenario.duration_ms}
              bilabialWindowMs={bilabialWindow}
              playheadMs={playheadMs}
              isPlaying={isPlaying}
              onTogglePlay={() => setIsPlaying((p) => !p)}
              reducedMotion={reducedMotion}
            />

            <p className="type-body m-0" style={{ color: "var(--text-primary)" }}>
              {activeAnalysis.viseme_rationale}
            </p>
          </div>

          <DecisionGateMeters
            gate={activeAnalysis.decision_gate}
            decisionModel={activeAnalysis.decision_model_used}
            sourceLabel={
              activeAnalysis.source === "live_gemini_api"
                ? `Live Gemini API (${activeAnalysis.model_used})`
                : `Cached verified trace (${activeAnalysis.model_used})`
            }
            latencyMs={activeAnalysis.latency_ms}
          />
        </section>
      </div>

      {/* Motor-Accessible Confirmation Deck */}
      <ConfirmationDeck
        candidates={activeAnalysis.candidates}
        binaryRepairQuestion={activeAnalysis.binary_repair_question}
        confirmedCandidateId={confirmedCandidateId}
        isSubmitting={isConfirming}
        onConfirm={(cand, method) => void handleConfirm(cand, method)}
        onRepairAnswer={handleRepairAnswer}
        isRepairLoading={isRepairLoading}
        repairStatusNote={repairNote}
        showSandboxGestureControls={true}
        onStartLiveVoiceRepair={() =>
          onRequestLiveRepair({
            sessionNonce: activeAnalysis.session_nonce,
            question: activeAnalysis.binary_repair_question,
            candidates: activeAnalysis.candidates.map((c) => c.text),
          })
        }
      />

      {/* Cryptographically Locked Voicing Bar */}
      <VoicingBar
        confirmedText={confirmedText}
        voiceResponse={voiceRes}
        isLoadingVoice={isConfirming}
        onReplayConfirmedVoice={() => {
          if (voiceRes?.audio_wav_b64) {
            playBase64Wav(
              voiceRes.audio_wav_b64,
              voiceRes.mime_type || "audio/wav",
              audioRef.current
            );
          }
        }}
        onPlayOriginalAudio={() =>
          playBase64Wav(scenario.sample_audio_wav_b64, "audio/wav", originalAudioRef.current)
        }
        hasOriginalAudio={Boolean(scenario.sample_audio_wav_b64)}
        errorMessage={voiceError}
      />
    </div>
  );
}
