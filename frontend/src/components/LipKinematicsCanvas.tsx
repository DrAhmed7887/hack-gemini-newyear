import { useCallback, useEffect, useRef, useState } from "react";
import { Pause, Play } from "lucide-react";
import type { KinematicsFrame, KinematicsSummary } from "../types/api";
import type { TimelineBus } from "../utils/timelineBus";

interface LipKinematicsCanvasProps {
  kinematics: KinematicsSummary;
  durationMs: number;
  bilabialWindowMs: [number, number];
  timelineBus: TimelineBus;
  reducedMotion: boolean;
}

const DEFAULT_FRAME: KinematicsFrame = {
  t_ms: 0,
  mouth_close: 0.2,
  mouth_pucker: 0.15,
  jaw_open: 0.2,
  lip_aperture: 0.18,
  lip_spread: 0.45,
  head_yaw_deg: 0,
  head_pitch_deg: 0,
};

export function LipKinematicsCanvas({
  kinematics,
  durationMs,
  bilabialWindowMs,
  timelineBus,
  reducedMotion,
}: LipKinematicsCanvasProps) {
  const [isPlaying, setIsPlaying] = useState(true);
  const lipCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const traceCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const frameLabelRef = useRef<HTMLDivElement | null>(null);
  const mouthCloseRef = useRef<HTMLSpanElement | null>(null);
  const mouthPuckerRef = useRef<HTMLSpanElement | null>(null);
  const headYawRef = useRef<HTMLSpanElement | null>(null);

  const frames =
    kinematics.frames && kinematics.frames.length > 0 ? kinematics.frames : [DEFAULT_FRAME];
  const safeDur = Math.max(1, durationMs);
  const windowSpanMs = Math.max(0, bilabialWindowMs[1] - bilabialWindowMs[0]);
  const peakKeyMs = Math.round((bilabialWindowMs[0] + bilabialWindowMs[1]) / 2);

  const drawAtTime = useCallback(
    (rawTimeMs: number) => {
      const effectiveTimeMs = Math.round(reducedMotion ? peakKeyMs : rawTimeMs);
      const frameIdx = Math.min(
        frames.length - 1,
        Math.max(0, Math.round((effectiveTimeMs / safeDur) * (frames.length - 1)))
      );
      const activeFrame = frames[frameIdx] ?? DEFAULT_FRAME;
      const inSealWindow =
        effectiveTimeMs >= bilabialWindowMs[0] && effectiveTimeMs <= bilabialWindowMs[1];

      // Update imperative DOM telemetry spans (zero React re-renders per frame)
      if (frameLabelRef.current) {
        frameLabelRef.current.textContent = inSealWindow
          ? `Bilabial seal window (${windowSpanMs} ms)`
          : `Frame time: ${effectiveTimeMs} ms`;
        frameLabelRef.current.style.color = inSealWindow
          ? "var(--state-gate-text)"
          : "var(--text-muted)";
        frameLabelRef.current.style.fontWeight = inSealWindow ? "600" : "500";
      }
      if (mouthCloseRef.current) {
        mouthCloseRef.current.textContent = `${activeFrame.mouth_close.toFixed(2)} (peak ${kinematics.mouth_close_peak.toFixed(2)})`;
      }
      if (mouthPuckerRef.current) {
        mouthPuckerRef.current.textContent = activeFrame.mouth_pucker.toFixed(2);
      }
      if (headYawRef.current) {
        headYawRef.current.textContent = `${activeFrame.head_yaw_deg.toFixed(1)} deg`;
      }

      const styles = getComputedStyle(document.documentElement);

      // 1. Draw lip-contour canvas
      const lipCanvas = lipCanvasRef.current;
      if (lipCanvas) {
        lipCanvas.style.border = inSealWindow
          ? "2px solid var(--state-gate-border)"
          : "1px solid var(--border-hairline)";
        const ctx = lipCanvas.getContext("2d");
        if (ctx) {
          const w = lipCanvas.width;
          const h = lipCanvas.height;
          const stageBg = styles.getPropertyValue("--canvas-stage-bg").trim() || "#0E1726";
          const gridColor = styles.getPropertyValue("--canvas-stage-grid").trim() || "#1E2E47";

          ctx.clearRect(0, 0, w, h);
          ctx.fillStyle = stageBg;
          ctx.fillRect(0, 0, w, h);

          ctx.strokeStyle = gridColor;
          ctx.lineWidth = 1;
          for (let x = 24; x < w; x += 28) {
            ctx.beginPath();
            ctx.moveTo(x, 0);
            ctx.lineTo(x, h);
            ctx.stroke();
          }
          for (let y = 20; y < h; y += 24) {
            ctx.beginPath();
            ctx.moveTo(0, y);
            ctx.lineTo(w, y);
            ctx.stroke();
          }

          const cx = w / 2 + activeFrame.head_yaw_deg * 0.9;
          const cy = h / 2 + activeFrame.head_pitch_deg * 0.6;
          const halfWidth =
            46 + (activeFrame.lip_spread - 0.5) * 24 - activeFrame.mouth_pucker * 16;
          const innerOpen = Math.max(
            1.5,
            activeFrame.lip_aperture * 54 * (1 - activeFrame.mouth_close * 0.85)
          );
          const outerUpper = innerOpen + 11;
          const outerLower = innerOpen + 13;

          const contourColor = inSealWindow ? "#FBBF24" : "#60A5FA";
          const innerColor = inSealWindow ? "#FDE68A" : "#93C5FD";

          const outerPoints: [number, number][] = [
            [cx - halfWidth, cy],
            [cx - halfWidth * 0.65, cy - outerUpper * 0.65],
            [cx - halfWidth * 0.25, cy - outerUpper],
            [cx, cy - outerUpper * 0.82],
            [cx + halfWidth * 0.25, cy - outerUpper],
            [cx + halfWidth * 0.65, cy - outerUpper * 0.65],
            [cx + halfWidth, cy],
            [cx + halfWidth * 0.65, cy + outerLower * 0.72],
            [cx + halfWidth * 0.25, cy + outerLower],
            [cx, cy + outerLower * 1.05],
            [cx - halfWidth * 0.25, cy + outerLower],
            [cx - halfWidth * 0.65, cy + outerLower * 0.72],
          ];

          ctx.strokeStyle = contourColor;
          ctx.lineWidth = 2.5;
          ctx.fillStyle = inSealWindow
            ? "rgba(251, 191, 36, 0.14)"
            : "rgba(96, 165, 250, 0.14)";
          ctx.beginPath();
          outerPoints.forEach(([x, y], idx) => {
            if (idx === 0) ctx.moveTo(x, y);
            else ctx.lineTo(x, y);
          });
          ctx.closePath();
          ctx.fill();
          ctx.stroke();

          ctx.strokeStyle = innerColor;
          ctx.lineWidth = 2;
          ctx.beginPath();
          ctx.moveTo(cx - halfWidth * 0.78, cy);
          ctx.quadraticCurveTo(cx, cy - innerOpen, cx + halfWidth * 0.78, cy);
          ctx.quadraticCurveTo(cx, cy + innerOpen, cx - halfWidth * 0.78, cy);
          ctx.stroke();

          ctx.fillStyle = innerColor;
          for (const [x, y] of outerPoints) {
            ctx.beginPath();
            ctx.arc(x, y, 2.3, 0, Math.PI * 2);
            ctx.fill();
          }

          ctx.strokeStyle = "#F8FAFC";
          ctx.lineWidth = 1.5;
          ctx.beginPath();
          ctx.moveTo(cx, cy - innerOpen);
          ctx.lineTo(cx, cy + innerOpen);
          ctx.stroke();
        }
      }

      // 2. Draw synchronized trace canvas
      const traceCanvas = traceCanvasRef.current;
      if (traceCanvas) {
        const ctx = traceCanvas.getContext("2d");
        if (ctx) {
          const w = traceCanvas.width;
          const h = traceCanvas.height;
          const bgSubtle = styles.getPropertyValue("--bg-subtle").trim() || "#E8ECF2";
          const borderHairline =
            styles.getPropertyValue("--border-hairline").trim() || "#D0D8E5";
          const accent = styles.getPropertyValue("--accent-primary").trim() || "#1D4ED8";
          const gateBorder =
            styles.getPropertyValue("--state-gate-border").trim() || "#FBBF24";
          const overwriteBorder =
            styles.getPropertyValue("--state-overwrite-border").trim() || "#F87171";

          ctx.clearRect(0, 0, w, h);
          ctx.fillStyle = bgSubtle;
          ctx.fillRect(0, 0, w, h);

          const winStartX = (bilabialWindowMs[0] / safeDur) * w;
          const winEndX = (bilabialWindowMs[1] / safeDur) * w;
          ctx.fillStyle = "rgba(251, 191, 36, 0.24)";
          ctx.fillRect(winStartX, 0, Math.max(10, winEndX - winStartX), h);

          ctx.strokeStyle = borderHairline;
          ctx.lineWidth = 1;
          [0.25, 0.5, 0.75].forEach((ratio) => {
            const y = h * ratio;
            ctx.beginPath();
            ctx.moveTo(0, y);
            ctx.lineTo(w, y);
            ctx.stroke();
          });

          const plotSeries = (
            selector: (f: KinematicsFrame) => number,
            color: string,
            widthPx: number
          ) => {
            ctx.strokeStyle = color;
            ctx.lineWidth = widthPx;
            ctx.beginPath();
            frames.forEach((f, idx) => {
              const x = (idx / Math.max(1, frames.length - 1)) * w;
              const clamped = Math.max(0, Math.min(1, selector(f)));
              const y = h - 8 - clamped * (h - 16);
              if (idx === 0) ctx.moveTo(x, y);
              else ctx.lineTo(x, y);
            });
            ctx.stroke();
          };

          plotSeries((f) => f.mouth_close, accent, 2.4);
          plotSeries((f) => f.mouth_pucker, gateBorder, 2);
          plotSeries((f) => Math.min(1, Math.abs(f.head_yaw_deg) / 22), overwriteBorder, 1.8);

          const cursorX = Math.max(0, Math.min(w - 2, (effectiveTimeMs / safeDur) * w));
          ctx.strokeStyle = accent;
          ctx.lineWidth = 2;
          ctx.beginPath();
          ctx.moveTo(cursorX, 0);
          ctx.lineTo(cursorX, h);
          ctx.stroke();
        }
      }
    },
    [bilabialWindowMs, frames, kinematics.mouth_close_peak, peakKeyMs, reducedMotion, safeDur, windowSpanMs]
  );

  // Local 30-FPS rAF loop updates the shared imperative timelineBus (zero parent re-renders)
  useEffect(() => {
    timelineBus.setTimeMs(peakKeyMs);
    drawAtTime(peakKeyMs);

    if (!isPlaying || reducedMotion) {
      return;
    }

    let rafId = 0;
    let lastTs = performance.now();
    const step = (now: number) => {
      const dt = now - lastTs;
      lastTs = now;
      const nextMs = (timelineBus.getTimeMs() + dt) % Math.max(800, safeDur);
      timelineBus.setTimeMs(nextMs);
      rafId = requestAnimationFrame(step);
    };
    rafId = requestAnimationFrame(step);
    return () => cancelAnimationFrame(rafId);
  }, [drawAtTime, isPlaying, peakKeyMs, reducedMotion, safeDur, timelineBus]);

  useEffect(() => {
    return timelineBus.subscribe(drawAtTime);
  }, [drawAtTime, timelineBus]);

  const initialFrame =
    frames[
      Math.min(frames.length - 1, Math.max(0, Math.round((peakKeyMs / safeDur) * (frames.length - 1))))
    ] ?? DEFAULT_FRAME;

  return (
    <div className="space-y-3">
      <div className="flex flex-wrap items-center justify-between gap-2 type-sm tabular-nums">
        <span style={{ color: "var(--text-muted)" }}>
          30-FPS lip contour and kinematics ({kinematics.fps} FPS, {kinematics.frame_count} frames)
        </span>
        <button
          type="button"
          onClick={() => setIsPlaying((p) => !p)}
          className="ui-control inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 type-sm font-semibold cursor-pointer"
          style={{
            border: "1px solid var(--border-strong)",
            backgroundColor: "var(--bg-surface)",
            color: "var(--text-primary)",
          }}
        >
          {isPlaying && !reducedMotion ? (
            <>
              <Pause size={14} aria-hidden="true" />
              <span>Pause replay</span>
            </>
          ) : (
            <>
              <Play size={14} aria-hidden="true" />
              <span>Play 30-FPS replay</span>
            </>
          )}
        </button>
      </div>

      <div className="grid grid-cols-1 sm:grid-cols-[176px_1fr] gap-3 items-stretch">
        <div className="flex flex-col gap-1.5">
          <canvas
            ref={lipCanvasRef}
            width={220}
            height={132}
            role="img"
            aria-label="30-FPS lip-contour landmark visualizer showing mouth aperture and bilabial closure"
            className="w-full max-w-full rounded-lg block"
            style={{
              height: "132px",
              border: "2px solid var(--state-gate-border)",
            }}
          />
          <div
            ref={frameLabelRef}
            className="type-sm tabular-nums"
            style={{
              color: "var(--state-gate-text)",
              fontWeight: 600,
            }}
          >
            Bilabial seal window ({windowSpanMs} ms)
          </div>
        </div>

        <div className="flex flex-col justify-between gap-2">
          <canvas
            ref={traceCanvasRef}
            width={420}
            height={132}
            role="img"
            aria-label="Synchronized mouthClose, mouthPucker, and headYaw trace with highlighted bilabial closure window"
            className="w-full max-w-full rounded-lg block"
            style={{
              height: "132px",
              border: "1px solid var(--border-hairline)",
            }}
          />
          <div
            className="flex flex-wrap items-center gap-x-4 gap-y-1 type-sm tabular-nums"
            style={{ color: "var(--text-muted)" }}
          >
            <span>
              <strong style={{ color: "var(--accent-primary)" }}>Lip closure:</strong>{" "}
              <span ref={mouthCloseRef}>
                {initialFrame.mouth_close.toFixed(2)} (peak {kinematics.mouth_close_peak.toFixed(2)})
              </span>
            </span>
            <span>
              <strong style={{ color: "var(--state-gate-text)" }}>Lip rounding:</strong>{" "}
              <span ref={mouthPuckerRef}>{initialFrame.mouth_pucker.toFixed(2)}</span>
            </span>
            <span>
              <strong style={{ color: "var(--state-overwrite-text)" }}>Head turn:</strong>{" "}
              <span ref={headYawRef}>{initialFrame.head_yaw_deg.toFixed(1)} deg</span>
            </span>
          </div>
        </div>
      </div>
    </div>
  );
}
