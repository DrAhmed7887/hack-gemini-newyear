import { useCallback, useEffect, useRef, useState } from "react";
import { Check, HelpCircle, Radio } from "lucide-react";
import type { CandidateItem, ConfirmationMethod } from "../types/api";

interface ConfirmationDeckProps {
  candidates: CandidateItem[];
  binaryRepairQuestion: string;
  confirmedCandidateId: string | null;
  isSubmitting: boolean;
  onConfirm: (candidate: CandidateItem, method: ConfirmationMethod) => void;
  onRepairAnswer: (answer: "yes" | "no") => Promise<void>;
  isRepairLoading: boolean;
  repairStatusNote: string | null;
  onStartLiveVoiceRepair?: () => void;
  showSandboxGestureControls?: boolean;
  autoOpenBinaryRepair?: boolean;
  externalGestureEvent?: "nod" | "shake" | null;
  onExternalGestureConsumed?: () => void;
  cancelDwellTick?: number;
  enableKeyboardShortcuts?: boolean;
}

const DWELL_DURATION_MS = 600;

export function ConfirmationDeck({
  candidates,
  binaryRepairQuestion,
  confirmedCandidateId,
  isSubmitting,
  onConfirm,
  onRepairAnswer,
  isRepairLoading,
  repairStatusNote,
  onStartLiveVoiceRepair,
  showSandboxGestureControls = false,
  autoOpenBinaryRepair = false,
  externalGestureEvent = null,
  onExternalGestureConsumed,
  cancelDwellTick = 0,
  enableKeyboardShortcuts = true,
}: ConfirmationDeckProps) {
  const [focusedIndex, setFocusedIndex] = useState<number | null>(null);
  const [showBinaryRepair, setShowBinaryRepair] = useState(autoOpenBinaryRepair);
  const [dwellTarget, setDwellTarget] = useState<"candidate" | "none" | null>(null);
  const [dwellProgress, setDwellProgress] = useState(0);
  const [dwellNotice, setDwellNotice] = useState<string | null>(null);
  const dwellTimerRef = useRef<number | null>(null);
  const deckRef = useRef<HTMLElement | null>(null);

  const cancelDwell = useCallback((reason?: string) => {
    if (dwellTimerRef.current !== null) {
      window.clearInterval(dwellTimerRef.current);
      dwellTimerRef.current = null;
    }
    setDwellTarget(null);
    setDwellProgress(0);
    if (reason) {
      setDwellNotice(reason);
    }
  }, []);

  useEffect(() => {
    setFocusedIndex(null);
    setShowBinaryRepair(autoOpenBinaryRepair);
    setDwellNotice(null);
    cancelDwell();
  }, [candidates, binaryRepairQuestion, autoOpenBinaryRepair, cancelDwell]);

  useEffect(() => {
    if (cancelDwellTick > 0 && dwellTarget === "candidate") {
      cancelDwell("Head-nod dwell canceled due to head movement.");
    }
  }, [cancelDwellTick, dwellTarget, cancelDwell]);

  useEffect(() => {
    return () => cancelDwell();
  }, [cancelDwell]);

  const startDwell = useCallback(
    (target: "candidate" | "none") => {
      cancelDwell();
      setDwellNotice(null);

      if (target === "candidate") {
        if (candidates.length === 0) return;
        if (focusedIndex === null || focusedIndex < 0 || focusedIndex >= candidates.length) {
          setDwellNotice(
            "Focus a candidate card first before confirming with a head nod."
          );
          return;
        }
      }

      const targetIndex = focusedIndex;
      setDwellTarget(target);
      const startedAt = Date.now();
      dwellTimerRef.current = window.setInterval(() => {
        const elapsed = Date.now() - startedAt;
        const pct = Math.min(100, Math.round((elapsed / DWELL_DURATION_MS) * 100));
        setDwellProgress(pct);

        if (elapsed >= DWELL_DURATION_MS) {
          cancelDwell();
          if (target === "candidate" && targetIndex !== null) {
            const chosen = candidates[targetIndex];
            if (chosen) {
              onConfirm(chosen, "head_nod");
            }
          } else if (target === "none") {
            setShowBinaryRepair(true);
          }
        }
      }, 30);
    },
    [cancelDwell, candidates, focusedIndex, onConfirm]
  );

  // Trigger dwell from live MediaPipe head-nod / head-shake detection
  useEffect(() => {
    if (!externalGestureEvent) return;
    if (externalGestureEvent === "shake") {
      if (dwellTarget === "candidate") {
        cancelDwell("Head-nod dwell canceled by head shake.");
      } else {
        startDwell("none");
      }
    } else if (externalGestureEvent === "nod") {
      startDwell("candidate");
    }
    onExternalGestureConsumed?.();
  }, [cancelDwell, dwellTarget, externalGestureEvent, onExternalGestureConsumed, startDwell]);

  // Scoped keyboard shortcuts: ONLY when focus is on document.body or inside the confirmation deck
  useEffect(() => {
    if (!enableKeyboardShortcuts) return;
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.metaKey || event.ctrlKey || event.altKey) return;

      const active = document.activeElement as HTMLElement | null;
      const isBodyFocus =
        !active || active === document.body || active === document.documentElement;
      const isInsideDeck = Boolean(active && deckRef.current?.contains(active));

      if (!isBodyFocus && !isInsideDeck) {
        return;
      }

      if (
        active &&
        (active.tagName === "INPUT" ||
          active.tagName === "TEXTAREA" ||
          active.tagName === "SELECT" ||
          active.isContentEditable ||
          active.getAttribute("role") === "tab" ||
          active.getAttribute("role") === "radio")
      ) {
        return;
      }

      if (event.key === "1" || event.key === "2" || event.key === "3") {
        const idx = Number(event.key) - 1;
        const cand = candidates[idx];
        if (cand && !isSubmitting) {
          event.preventDefault();
          setFocusedIndex(idx);
          setShowBinaryRepair(false);
          onConfirm(cand, "keyboard");
        }
      } else if (event.key === "0" || event.key === "Escape") {
        event.preventDefault();
        cancelDwell();
        setShowBinaryRepair(true);
      }
    };

    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [cancelDwell, candidates, enableKeyboardShortcuts, isSubmitting, onConfirm]);

  return (
    <section
      ref={deckRef}
      aria-label="Speaker confirmation deck"
      className="space-y-4"
      onBlur={(e) => {
        const nextFocus = e.relatedTarget as Node | null;
        if (dwellTarget === "candidate" && (!nextFocus || !deckRef.current?.contains(nextFocus))) {
          cancelDwell("Head-nod dwell canceled because focus left the confirmation deck.");
        }
      }}
    >
      <div className="flex flex-wrap items-baseline justify-between gap-3">
        <div>
          <h2 className="type-heading m-0" style={{ color: "var(--text-primary)" }}>
            Confirm your exact words before voicing
          </h2>
          <p className="type-sm m-0 mt-1" style={{ color: "var(--text-muted)" }}>
            Tap a card, or focus inside this deck and press keys 1 to 3. For hands-free head-nod
            confirmation, focus a card first, then complete a 600 ms dwell (canceled by head shake
            or leaving focus).
          </p>
        </div>

        {showSandboxGestureControls && (
          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              disabled={candidates.length === 0 || isSubmitting}
              onClick={() => startDwell("candidate")}
              className="ui-control rounded-lg px-3.5 py-2 type-sm font-semibold cursor-pointer disabled:opacity-50"
              style={{
                backgroundColor: "var(--bg-surface)",
                color: "var(--text-primary)",
                border: "1px solid var(--border-strong)",
              }}
            >
              Simulate head nod (600 ms)
            </button>
            <button
              type="button"
              disabled={isSubmitting}
              onClick={() => startDwell("none")}
              className="ui-control rounded-lg px-3.5 py-2 type-sm font-semibold cursor-pointer disabled:opacity-50"
              style={{
                backgroundColor: "var(--bg-surface)",
                color: "var(--text-primary)",
                border: "1px solid var(--border-strong)",
              }}
            >
              Simulate head shake (600 ms)
            </button>
          </div>
        )}
      </div>

      {dwellNotice && !dwellTarget && (
        <p
          role="status"
          className="type-sm font-semibold m-0"
          style={{ color: "var(--state-gate-text)" }}
        >
          {dwellNotice}
        </p>
      )}

      {/* 600 ms Head-Nod / Head-Shake Dwell Progress Bar */}
      {dwellTarget && (
        <div
          className="rounded-xl p-3.5 space-y-2"
          style={{
            backgroundColor: "var(--accent-primary-soft)",
            border: "1px solid var(--accent-primary)",
          }}
        >
          <div className="flex items-center justify-between gap-2 type-sm tabular-nums">
            <span style={{ color: "var(--text-primary)", fontWeight: 600 }}>
              {dwellTarget === "candidate" && focusedIndex !== null
                ? `Head nod detected: confirming focused option ${focusedIndex + 1} in 600 ms`
                : "Head shake detected: opening yes or no repair in 600 ms"}
            </span>
            <button
              type="button"
              onClick={() => cancelDwell("Dwell canceled by speaker.")}
              className="type-sm font-semibold underline cursor-pointer bg-transparent border-0"
              style={{ color: "var(--accent-primary)" }}
            >
              Cancel dwell ({dwellProgress}%)
            </button>
          </div>
          <div
            className="h-2.5 w-full rounded-full overflow-hidden"
            style={{ backgroundColor: "var(--bg-subtle)" }}
            role="progressbar"
            aria-label="Head gesture dwell confirmation progress"
            aria-valuemin={0}
            aria-valuemax={100}
            aria-valuenow={dwellProgress}
          >
            <div
              className="h-full rounded-full"
              style={{
                width: `${dwellProgress}%`,
                backgroundColor: "var(--accent-primary)",
              }}
            />
          </div>
        </div>
      )}

      {/* 3 Candidate Cards */}
      {candidates.length === 0 ? (
        <div
          className="rounded-xl p-5 space-y-2"
          style={{
            backgroundColor: "var(--state-gate-bg)",
            border: "1px solid var(--state-gate-border)",
          }}
        >
          <p className="type-body font-semibold m-0" style={{ color: "var(--state-gate-text)" }}>
            No speech candidates returned for this clip.
          </p>
          <p className="type-sm m-0" style={{ color: "var(--text-primary)" }}>
            Voicing stays locked. Use the yes or no repair card below or speak again.
          </p>
        </div>
      ) : (
        <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
          {candidates.slice(0, 3).map((cand, index) => {
            const isConfirmed = confirmedCandidateId === cand.id;
            const isFocused = focusedIndex === index;
            return (
              <button
                key={cand.id}
                type="button"
                disabled={isSubmitting}
                data-focused={isFocused ? "true" : "false"}
                data-confirmed={isConfirmed ? "true" : "false"}
                onFocus={() => {
                  setFocusedIndex(index);
                  setDwellNotice(null);
                }}
                onClick={() => {
                  setFocusedIndex(index);
                  setShowBinaryRepair(false);
                  onConfirm(cand, "tap");
                }}
                className="candidate-card flex flex-col justify-between gap-3"
              >
                <div className="space-y-2 min-w-0">
                  <div
                    className="flex items-center justify-between gap-2 type-sm tabular-nums"
                    style={{
                      color: isConfirmed ? "var(--state-confirmed-text)" : "var(--text-muted)",
                    }}
                  >
                    <span>
                      Option {index + 1} (Key {index + 1})
                    </span>
                    {isConfirmed && (
                      <span className="inline-flex items-center gap-1 font-semibold">
                        <Check size={15} aria-hidden="true" />
                        Confirmed
                      </span>
                    )}
                  </div>
                  <p
                    className="type-heading m-0 break-words"
                    style={{ color: "var(--text-primary)" }}
                  >
                    “{cand.text}”
                  </p>
                </div>

                <p
                  className="type-sm m-0 pt-2.5 break-words"
                  style={{
                    color: "var(--text-muted)",
                    borderTop: "1px solid var(--border-hairline)",
                  }}
                >
                  {cand.viseme_match_note}
                </p>
              </button>
            );
          })}
        </div>
      )}

      {/* Prominent 4th Card: None of these */}
      <button
        type="button"
        disabled={isSubmitting}
        data-none="true"
        data-focused={showBinaryRepair ? "true" : "false"}
        aria-expanded={showBinaryRepair}
        onClick={() => setShowBinaryRepair((open) => !open)}
        className="candidate-card w-full flex flex-wrap items-center justify-between gap-3"
      >
        <div className="flex items-center gap-3 min-w-0">
          <HelpCircle
            size={22}
            className="shrink-0"
            style={{ color: "var(--state-gate-text)" }}
            aria-hidden="true"
          />
          <div className="min-w-0">
            <p className="type-heading m-0" style={{ color: "var(--text-primary)" }}>
              None of these: ask one yes or no question
            </p>
            <p className="type-sm m-0 mt-0.5" style={{ color: "var(--text-muted)" }}>
              Rejects all three guesses without voicing and opens 1-turn binary repair (Key 0 or
              Escape).
            </p>
          </div>
        </div>
        <span
          className="type-sm font-semibold tabular-nums"
          style={{ color: "var(--state-gate-text)" }}
        >
          {showBinaryRepair ? "Hide repair" : "Open repair"}
        </span>
      </button>

      {/* 1-Turn Binary Yes/No Repair Panel */}
      {showBinaryRepair && (
        <div
          role="region"
          aria-label="1-turn binary yes or no repair"
          className="rounded-xl p-5 space-y-4"
          style={{
            backgroundColor: "var(--state-gate-bg)",
            border: "2px solid var(--state-gate-border)",
          }}
        >
          <div className="space-y-1">
            <p className="type-sm m-0 font-semibold" style={{ color: "var(--state-gate-text)" }}>
              One-turn binary repair question
            </p>
            <p className="type-heading m-0 break-words" style={{ color: "var(--text-primary)" }}>
              {binaryRepairQuestion}
            </p>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
            <button
              type="button"
              disabled={isRepairLoading}
              onClick={() => void onRepairAnswer("yes")}
              className="candidate-card flex items-center justify-center gap-2 font-semibold type-heading"
              style={{
                borderColor: "var(--state-confirmed-border)",
                backgroundColor: "var(--bg-surface)",
              }}
            >
              <span>{isRepairLoading ? "Updating..." : "Yes"}</span>
            </button>
            <button
              type="button"
              disabled={isRepairLoading}
              onClick={() => void onRepairAnswer("no")}
              className="candidate-card flex items-center justify-center gap-2 font-semibold type-heading"
              style={{
                borderColor: "var(--state-overwrite-border)",
                backgroundColor: "var(--bg-surface)",
              }}
            >
              <span>{isRepairLoading ? "Updating..." : "No"}</span>
            </button>
          </div>

          <div
            className="flex flex-wrap items-center justify-between gap-3 pt-3"
            style={{ borderTop: "1px solid var(--border-hairline)" }}
          >
            <p className="type-sm m-0" style={{ color: "var(--text-primary)" }}>
              {repairStatusNote ??
                "Refined candidates still require explicit speaker confirmation before voicing."}
            </p>

            {onStartLiveVoiceRepair && (
              <button
                type="button"
                onClick={onStartLiveVoiceRepair}
                className="ui-control inline-flex items-center gap-2 rounded-lg px-4 py-2.5 type-sm font-semibold cursor-pointer"
                style={{
                  backgroundColor: "var(--accent-primary)",
                  color: "#FFFFFF",
                  border: "1px solid transparent",
                }}
              >
                <Radio size={16} aria-hidden="true" />
                <span>Try live voice repair</span>
              </button>
            )}
          </div>
        </div>
      )}
    </section>
  );
}
