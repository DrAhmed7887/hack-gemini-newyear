import { CheckCircle2, Lock, Play, Volume2 } from "lucide-react";
import type { VoiceConfirmedResponse } from "../types/api";

interface VoicingBarProps {
  confirmedText: string | null;
  voiceResponse: VoiceConfirmedResponse | null;
  isLoadingVoice: boolean;
  onReplayConfirmedVoice: () => void;
  onPlayOriginalAudio: () => void;
  hasOriginalAudio: boolean;
  errorMessage: string | null;
}

export function VoicingBar({
  confirmedText,
  voiceResponse,
  isLoadingVoice,
  onReplayConfirmedVoice,
  onPlayOriginalAudio,
  hasOriginalAudio,
  errorMessage,
}: VoicingBarProps) {
  const isConfirmed = Boolean(confirmedText);
  const isDeterministicFallback = voiceResponse?.source === "deterministic_fallback";

  const provenanceLine = isLoadingVoice
    ? "Synthesizing speaker-confirmed audio via gemini-3.8-flash-lite-tts..."
    : voiceResponse
      ? isDeterministicFallback
        ? "Offline synthetic tone preview (no Gemini TTS called)"
        : "AI-voiced via Gemini (SynthID watermark preserved)"
      : "Confirmed by speaker (backend offline for live TTS audio)";

  return (
    <section
      aria-label="Speaker-confirmed voicing status"
      className="rounded-xl p-5 space-y-3"
      style={{
        backgroundColor: isConfirmed
          ? "var(--state-confirmed-bg)"
          : "var(--bg-surface)",
        border: isConfirmed
          ? "2px solid var(--state-confirmed-border)"
          : "1px solid var(--border-hairline)",
      }}
    >
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div className="flex items-start gap-3 min-w-0 flex-1">
          {isConfirmed ? (
            <CheckCircle2
              size={22}
              className="shrink-0 mt-0.5"
              style={{ color: "var(--state-confirmed-text)" }}
              aria-hidden="true"
            />
          ) : (
            <Lock
              size={22}
              className="shrink-0 mt-0.5"
              style={{ color: "var(--text-muted)" }}
              aria-hidden="true"
            />
          )}

          <div className="min-w-0 space-y-1">
            {isConfirmed ? (
              <>
                <p
                  className="type-heading m-0 break-words"
                  style={{ color: "var(--state-confirmed-text)" }}
                >
                  “{confirmedText}”
                </p>
                <p
                  className="type-sm m-0 tabular-nums"
                  style={{ color: "var(--state-confirmed-text)" }}
                >
                  {provenanceLine}
                  {voiceResponse?.latency_ms ? ` · ${voiceResponse.latency_ms} ms` : ""}
                </p>
              </>
            ) : (
              <>
                <p
                  className="type-body font-semibold m-0"
                  style={{ color: "var(--text-primary)" }}
                >
                  Voicing locked until speaker confirms
                </p>
                <p className="type-sm m-0" style={{ color: "var(--text-muted)" }}>
                  Tap a candidate card, or focus inside the confirmation deck and press keys 1 to
                  3 to mint a single-use confirmation token.
                </p>
              </>
            )}
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-2.5 shrink-0">
          {isConfirmed && (
            <button
              type="button"
              disabled={!voiceResponse?.audio_wav_b64 || isLoadingVoice}
              onClick={onReplayConfirmedVoice}
              className="ui-control inline-flex items-center gap-2 rounded-lg px-4 py-2.5 type-sm font-semibold cursor-pointer disabled:opacity-50 disabled:cursor-not-allowed"
              style={{
                backgroundColor: "var(--state-confirmed-text)",
                color: "#FFFFFF",
                border: "1px solid transparent",
              }}
            >
              <Volume2 size={16} aria-hidden="true" />
              <span>
                {isDeterministicFallback
                  ? "Play synthetic tone preview"
                  : "Play confirmed Gemini voice"}
              </span>
            </button>
          )}

          <button
            type="button"
            disabled={!hasOriginalAudio}
            onClick={onPlayOriginalAudio}
            className="ui-control inline-flex items-center gap-2 rounded-lg px-4 py-2.5 type-sm font-semibold cursor-pointer disabled:opacity-50 disabled:cursor-not-allowed"
            style={{
              backgroundColor: "var(--bg-surface)",
              color: "var(--text-primary)",
              border: "1px solid var(--border-strong)",
            }}
          >
            <Play size={16} aria-hidden="true" />
            <span>Play original audio</span>
          </button>
        </div>
      </div>

      {errorMessage && (
        <p
          role="alert"
          className="type-sm m-0 pt-2"
          style={{
            borderTop: "1px solid var(--border-hairline)",
            color: "var(--state-overwrite-text)",
          }}
        >
          {errorMessage}
        </p>
      )}
    </section>
  );
}
