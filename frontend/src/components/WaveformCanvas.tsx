import { useCallback, useEffect, useMemo, useRef } from "react";
import type { TimelineBus } from "../utils/timelineBus";
import { extractWaveformEnvelope } from "../utils/wavEncoder";

interface WaveformCanvasProps {
  wavB64: string;
  durationMs: number;
  highlightWindowMs: [number, number];
  timelineBus: TimelineBus;
}

export function WaveformCanvas({
  wavB64,
  durationMs,
  highlightWindowMs,
  timelineBus,
}: WaveformCanvasProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const envelope = useMemo(() => extractWaveformEnvelope(wavB64, 92), [wavB64]);

  const drawFrame = useCallback(
    (playheadMs: number) => {
      const canvas = canvasRef.current;
      if (!canvas) return;
      const ctx = canvas.getContext("2d");
      if (!ctx) return;

      const width = canvas.width;
      const height = canvas.height;
      const styles = getComputedStyle(document.documentElement);
      const bgSubtle = styles.getPropertyValue("--bg-subtle").trim() || "#E8ECF2";
      const borderHairline = styles.getPropertyValue("--border-hairline").trim() || "#D0D8E5";
      const overwriteBorder =
        styles.getPropertyValue("--state-overwrite-border").trim() || "#F87171";
      const overwriteText = styles.getPropertyValue("--state-overwrite-text").trim() || "#991B1B";
      const textMuted = styles.getPropertyValue("--text-muted").trim() || "#42526B";

      ctx.clearRect(0, 0, width, height);
      ctx.fillStyle = bgSubtle;
      ctx.fillRect(0, 0, width, height);

      const safeDur = Math.max(1, durationMs);
      const startX = (highlightWindowMs[0] / safeDur) * width;
      const endX = (highlightWindowMs[1] / safeDur) * width;

      ctx.fillStyle = "rgba(239, 68, 68, 0.14)";
      ctx.fillRect(startX, 0, Math.max(10, endX - startX), height);

      ctx.strokeStyle = borderHairline;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(0, height / 2);
      ctx.lineTo(width, height / 2);
      ctx.stroke();

      const barStep = width / envelope.length;
      const barWidth = Math.max(2, barStep - 1.5);
      for (let i = 0; i < envelope.length; i++) {
        const x = i * barStep;
        const tMs = (i / envelope.length) * safeDur;
        const inWindow = tMs >= highlightWindowMs[0] && tMs <= highlightWindowMs[1];
        const amp = Math.max(0.08, envelope[i]);
        const barH = amp * (height * 0.78);
        const y = (height - barH) / 2;

        ctx.fillStyle = inWindow ? overwriteBorder : textMuted;
        ctx.globalAlpha = inWindow ? 0.95 : 0.6;
        ctx.fillRect(x, y, barWidth, barH);
      }
      ctx.globalAlpha = 1;

      const cursorX = Math.max(0, Math.min(width - 2, (playheadMs / safeDur) * width));
      ctx.strokeStyle = overwriteText;
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(cursorX, 0);
      ctx.lineTo(cursorX, height);
      ctx.stroke();
    },
    [envelope, durationMs, highlightWindowMs]
  );

  useEffect(() => {
    drawFrame(timelineBus.getTimeMs());
    return timelineBus.subscribe(drawFrame);
  }, [drawFrame, timelineBus]);

  return (
    <div className="space-y-2">
      <div
        className="flex flex-wrap items-center justify-between gap-2 type-sm tabular-nums"
        style={{ color: "var(--text-muted)" }}
      >
        <span>Acoustic waveform (16 kHz mono)</span>
        <span>
          Masked cue: {highlightWindowMs[0]} to {highlightWindowMs[1]} ms
        </span>
      </div>
      <canvas
        ref={canvasRef}
        width={520}
        height={112}
        role="img"
        aria-label="Audio-only acoustic waveform highlighting masked consonant and negation window"
        className="w-full max-w-full rounded-lg block"
        style={{
          height: "112px",
          border: "1px solid var(--border-hairline)",
        }}
      />
    </div>
  );
}
