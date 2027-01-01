import { useCallback, useEffect, useMemo, useRef, useState, type KeyboardEvent } from "react";
import { AlertTriangle, ShieldAlert, Sparkles } from "lucide-react";
import {
  analyzeUtterance,
  confirmCandidate,
  fetchScenarios,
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
import { createTimelineBus } from "../utils/timelineBus";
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
    candidateSetToken: string;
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
  const [reducedMotion, setReducedMotion] = useState(false);

  const audioRef = useRef<HTMLAudioElement | null>(null);
  const originalAudioRef = useRef<HTMLAudioElement | null>(null);
  const scenarioRadioRefs = useRef<(HTMLButtonElement | null)[]>([]);
  const timelineBus = useMemo(() => createTimelineBus(490), []);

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

  // Refresh candidate_set_token when backend scenarios arrive without resetting user interaction
  useEffect(() => {
    const current = scenarios.find((s) => s.id === scenarioId);
    if (!current || !fromBackend) return;
    setActiveAnalysis((prev) => {
      if (!prev || prev.session_nonce !== current.precomputed_analysis.session_nonce) {
        return prev;
      }
      if (
        current.precomputed_analysis.candidate_set_token &&
        prev.candidate_set_token !== current.precomputed_analysis.candidate_set_token
      ) {
        return {
          ...prev,
          candidate_set_token: current.precomputed_analysis.candidate_set_token,
        };
      }
      return prev;
    });
  }, [fromBackend, scenarioId, scenarios]);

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
    timelineBus.setTimeMs(Math.round((win[0] + win[1]) / 2));
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [scenarioId]);

  const handleSelectScenario = (id: string) => {
    setSelectedId(id);
  };

  const handleScenarioRadioKeyDown = (
    event: KeyboardEvent<HTMLButtonElement>,
    idx: number
  ) => {
    let nextIdx: number | null = null;
    if (event.key === "ArrowRight" || event.key === "ArrowDown") {
      nextIdx = (idx + 1) % scenarios.length;
    } else if (event.key === "ArrowLeft" || event.key === "ArrowUp") {
      nextIdx = (idx - 1 + scenarios.length) % scenarios.length;
    } else if (event.key === "Home") {
      nextIdx = 0;
    } else if (event.key === "End") {
      nextIdx = scenarios.length - 1;
    }
    if (nextIdx !== null) {
      event.preventDefault();
      handleSelectScenario(scenarios[nextIdx].id);
      scenarioRadioRefs.current[nextIdx]?.focus();
    }
  };

  const handleRunLiveGeminiCheck = async () => {
    if (!scenario) return;
    setIsLiveChecking(true);
    setLiveCheckStatus(
      "Sending real 16 kHz speech WAV, 6-frame mouth-ROI strip, and 25-to-30-FPS kinematics (zero hints) to POST /api/analyze..."
    );
    setVoiceError(null);
    try {
      const liveResult = await analyzeUtterance({
        audio_wav_b64: scenario.sample_audio_wav_b64,
        audio_mime_type: "audio/wav",
        mouth_strip_jpeg_b64: scenario.mouth_strip_jpeg_b64 ?? null,
        kinematics: scenario.kinematics,
        audio_only_hint: null,
        scenario_id: null,
        include_audio_baseline: true,
      });
      setActiveAnalysis(liveResult);
      setConfirmedCandidateId(null);
      setConfirmedText(null);
      setVoiceRes(null);
      setRepairNote(null);

      const latencySuffix =
        typeof liveResult.latency_ms === "number" ? ` (${liveResult.latency_ms} ms)` : "";
      if (liveResult.source === "live_gemini_api") {
        setLiveCheckStatus(
          `Live Gemini API check completed via ${liveResult.model_used} + ${liveResult.decision_model_used}${latencySuffix}`
        );
      } else if (liveResult.source === "deterministic_fallback") {
        setLiveCheckStatus(
          `Offline deterministic fallback returned (no server Gemini API key configured)${latencySuffix}`
        );
      } else if (liveResult.source === "recorded_real_capture") {
        setLiveCheckStatus(`Recorded real capture loaded${latencySuffix}`);
      } else {
        setLiveCheckStatus(`Scripted illustrative trace loaded${latencySuffix}`);
      }
    } catch (err) {
      setLiveCheckStatus(
        err instanceof Error
          ? `Live API unavailable: ${err.message}. Showing preloaded capture.`
          : "Live API unavailable. Showing preloaded capture."
      );
    } finally {
      setIsLiveChecking(false);
    }
  };

  const playBase64Wav = useCallback(
    (wavB64: string, mime: string, element: HTMLAudioElement | null) => {
      if (!wavB64 || !element) return;
      element.src = `data:${mime};base64,${wavB64}`;
      element.currentTime = 0;
      element.play().catch(() => {
        // Muted/autoplay policies in headless browsers are safe to ignore
      });
    },
    []
  );

  const handleConfirm = useCallback(
    async (candidate: CandidateItem, method: ConfirmationMethod) => {
      if (!activeAnalysis) return;
      setIsConfirming(true);
      setVoiceError(null);
      setConfirmedCandidateId(candidate.id);
      setConfirmedText(candidate.text);
      setVoiceRes(null);

      try {
        let tokenToUse = activeAnalysis.candidate_set_token ?? "";
        let confirmData;
        try {
          confirmData = await confirmCandidate({
            session_nonce: activeAnalysis.session_nonce,
            candidate_id: candidate.id,
            confirmed_text: candidate.text,
            confirmation_method: method,
            candidate_set_token: tokenToUse,
          });
        } catch (firstErr) {
          if (
            (activeAnalysis.source === "scripted_illustrative_trace" ||
              activeAnalysis.source === "recorded_real_capture") &&
            firstErr instanceof Error &&
            /expired/i.test(firstErr.message)
          ) {
            const refreshed = await fetchScenarios();
            const match = refreshed.scenarios.find((s) => s.id === scenarioId);
            const freshToken = match?.precomputed_analysis.candidate_set_token ?? tokenToUse;
            tokenToUse = freshToken;
            setActiveAnalysis((prev) =>
              prev ? { ...prev, candidate_set_token: freshToken } : prev
            );
            confirmData = await confirmCandidate({
              session_nonce: activeAnalysis.session_nonce,
              candidate_id: candidate.id,
              confirmed_text: candidate.text,
              confirmation_method: method,
              candidate_set_token: freshToken,
            });
          } else {
            throw firstErr;
          }
        }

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
    [activeAnalysis, scenarioId, playBase64Wav]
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
          candidate_set_token: activeAnalysis.candidate_set_token ?? "",
        });
        setActiveAnalysis((prev) =>
          prev
            ? {
                ...prev,
                candidate_set_token: refined.candidate_set_token ?? prev.candidate_set_token,
                candidates: refined.candidates,
                binary_repair_question: refined.followup_yes_no_question,
              }
            : prev
        );
        setRepairNote(
          `Updated 3 candidates after "${answer}" response via ${refined.model_used}. Select a card to confirm.`
        );
      } catch {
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
  const routingChoice = activeAnalysis.decision_gate.routing_action.choice;

  return (
    <div id="panel-sandbox" role="tabpanel" aria-labelledby="tab-sandbox" className="space-y-8">
      <audio ref={audioRef} className="hidden" />
      <audio ref={originalAudioRef} className="hidden" />

      {/* Opening Headline */}
      <div className="space-y-3 pt-2">
        <h1 className="hero-headline">AI should never put wrong words in your mouth.</h1>
        <p className="type-body prose-measure m-0" style={{ color: "var(--text-muted)" }}>
          For adults (18+) with quiet or slurred speech, fusing voice and 25-to-30-FPS lip movement
          confirms your exact words before speaking.
        </p>
      </div>

      {/* Connected Segmented Scenario Radio Bar with Roving Tabindex */}
      <div className="space-y-2">
        <div
          className="segmented-track flex flex-wrap max-w-full"
          role="radiogroup"
          aria-label="Choose a replay scenario"
        >
          {scenarios.map((item, idx) => {
            const isSelected = item.id === scenario.id;
            return (
              <button
                key={item.id}
                ref={(el) => {
                  scenarioRadioRefs.current[idx] = el;
                }}
                type="button"
                role="radio"
                tabIndex={isSelected ? 0 : -1}
                aria-checked={isSelected}
                data-honesty={item.is_honesty_limit_case ? "true" : "false"}
                onClick={() => handleSelectScenario(item.id)}
                onKeyDown={(e) => handleScenarioRadioKeyDown(e, idx)}
                className="segmented-option"
              >
                {item.title}
              </button>
            );
          })}
        </div>
        <p className="type-sm m-0" style={{ color: "var(--text-muted)" }}>
          {scenario.context_note}
          {scenario.media_attribution ? ` · ${scenario.media_attribution}` : ""}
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
            External 25-to-30-FPS lip landmarks see the exact same lip closure for /p/, /b/, and /m/
            (for example &ldquo;pin&rdquo;, &ldquo;bin&rdquo;, and &ldquo;min&rdquo;, or
            &ldquo;pat&rdquo;, &ldquo;bat&rdquo;, and &ldquo;mat&rdquo;). When our Rank-1 guess is
            ambiguous or wrong, the confirmation policy locks auto-voicing, opens the 1-turn yes or
            no repair prompt, and keeps the speaker&apos;s intended phrase in the deck.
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
              timelineBus={timelineBus}
            />

            {/* Intercepted Red Overwrite Box (or Amber Unconfirmed Commit when live top-1 matches words) */}
            {(() => {
              const displayedTranscript =
                activeAnalysis.live_audio_baseline_transcript ||
                scenario.audio_only_baseline.transcript;
              const norm = (text: string) =>
                text
                  .toLowerCase()
                  .replace(/[^a-z0-9']+/g, " ")
                  .trim();
              const isExactWordMatch = norm(displayedTranscript) === norm(scenario.intended_meaning);
              const borderVar = isExactWordMatch
                ? "var(--state-gate-border)"
                : "var(--state-overwrite-border)";
              const bgVar = isExactWordMatch
                ? "var(--state-gate-bg)"
                : "var(--state-overwrite-bg)";
              const textVar = isExactWordMatch
                ? "var(--state-gate-text)"
                : "var(--state-overwrite-text)";
              const badgeText = isExactWordMatch
                ? "Unconfirmed top-1 commit (no speaker check)"
                : "Silent overwrite intercepted";

              return (
                <div
                  className="rounded-lg p-4 space-y-2"
                  style={{
                    backgroundColor: bgVar,
                    borderLeft: `4px solid ${borderVar}`,
                    borderTop: `1px solid ${borderVar}`,
                    borderRight: `1px solid ${borderVar}`,
                    borderBottom: `1px solid ${borderVar}`,
                  }}
                >
                  <div
                    className="flex items-center gap-2 type-sm font-semibold"
                    style={{ color: textVar }}
                  >
                    <AlertTriangle size={16} aria-hidden="true" />
                    <span>{badgeText}</span>
                  </div>
                  <p className="type-heading m-0 break-words" style={{ color: textVar }}>
                    “{displayedTranscript}”
                  </p>
                  <p className="type-sm m-0" style={{ color: "var(--text-primary)" }}>
                    Speaker meant: “{scenario.intended_meaning}”
                  </p>
                  {activeAnalysis.live_audio_baseline_transcript && (
                    <p className="type-sm m-0" style={{ color: "var(--text-muted)" }}>
                      Live audio-only transcript returned by gemini-transcribe-1 (0 visual frames)
                    </p>
                  )}
                </div>
              );
            })()}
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

        {/* Right Column (7 cols): Say It My Way (Audio + Lip Movement) */}
        <section
          aria-label="Say It My Way audio and lip movement"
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
                  Say It My Way: audio + lip movement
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

            {scenario.mouth_strip_jpeg_b64 && (
              <figure className="m-0 space-y-1.5">
                <img
                  src={`data:image/jpeg;base64,${scenario.mouth_strip_jpeg_b64}`}
                  alt={`Chronological 6-frame lower-face mouth ROI strip for ${scenario.title}`}
                  className="w-full rounded-lg block"
                  style={{
                    border: "1px solid var(--border-hairline)",
                    backgroundColor: "var(--bg-subtle)",
                  }}
                />
                <figcaption className="type-sm" style={{ color: "var(--text-muted)" }}>
                  Real 6-frame lower-face mouth strip (privacy-cropped below nose tip, active
                  speech window)
                </figcaption>
              </figure>
            )}

            <LipKinematicsCanvas
              kinematics={scenario.kinematics}
              durationMs={scenario.duration_ms}
              bilabialWindowMs={bilabialWindow}
              timelineBus={timelineBus}
              reducedMotion={reducedMotion}
            />

            <p className="type-body m-0" style={{ color: "var(--text-primary)" }}>
              {activeAnalysis.viseme_rationale}
            </p>
          </div>

          <DecisionGateMeters
            gate={activeAnalysis.decision_gate}
            decisionModel={activeAnalysis.decision_model_used}
            source={activeAnalysis.source}
            modelUsed={activeAnalysis.model_used}
            latencyMs={activeAnalysis.latency_ms}
          />
        </section>
      </div>

      {/* Actionable Routing Banner when highlight_negation_guard or high negation_flip_risk triggers */}
      {(routingChoice === "highlight_negation_guard" ||
        activeAnalysis.decision_gate.negation_flip_risk.noul >= 0.70) && (
        <div
          role="region"
          aria-label="Negation polarity guard"
          className="rounded-xl p-4 flex items-start gap-3"
          style={{
            backgroundColor: "var(--state-overwrite-bg)",
            borderLeft: "4px solid var(--state-overwrite-border)",
            borderTop: "1px solid var(--state-overwrite-border)",
            borderRight: "1px solid var(--state-overwrite-border)",
            borderBottom: "1px solid var(--state-overwrite-border)",
          }}
        >
          <ShieldAlert
            size={20}
            className="shrink-0 mt-0.5"
            style={{ color: "var(--state-overwrite-text)" }}
            aria-hidden="true"
          />
          <div className="space-y-0.5">
            <p
              className="type-body font-semibold m-0"
              style={{ color: "var(--state-overwrite-text)" }}
            >
              Negation polarity guard active
            </p>
            <p className="type-sm m-0" style={{ color: "var(--text-primary)" }}>
              Opposite yes/no meanings were detected between audio and head movement. Check whether
              your intended phrase includes &ldquo;no&rdquo;, &ldquo;not&rdquo;, or
              &ldquo;don&apos;t&rdquo; before confirming.
            </p>
          </div>
        </div>
      )}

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
        autoOpenBinaryRepair={
          routingChoice === "binary_yes_no_first" || scenario.is_honesty_limit_case
        }
        onStartLiveVoiceRepair={() =>
          onRequestLiveRepair({
            sessionNonce: activeAnalysis.session_nonce,
            question: activeAnalysis.binary_repair_question,
            candidates: activeAnalysis.candidates.map((c) => c.text),
            candidateSetToken: activeAnalysis.candidate_set_token ?? "",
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
