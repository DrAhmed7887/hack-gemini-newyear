import { useEffect, useRef, useState, type KeyboardEvent } from "react";
import {
  FALLBACK_BENCHMARK_SUMMARY,
  WORST_CASE_STRESS_DATA,
} from "../data/fallbackBenchmark";
import { fetchEvalSummary } from "../services/api";
import type { BenchmarkSummary } from "../types/api";

function formatPct(value: number | null | undefined): string {
  if (value === null || value === undefined || !Number.isFinite(value)) return "—";
  return `${(value * 100).toFixed(1)}%`;
}

function formatDecimal(value: number | null | undefined): string {
  if (value === null || value === undefined || !Number.isFinite(value)) return "—";
  return value.toFixed(3);
}

function formatLatencyPair(p50: number | null, p95: number | null): string {
  if (p50 === null && p95 === null) return "—";
  const left = p50 !== null ? `${Math.round(p50)} ms` : "—";
  const right = p95 !== null ? `${Math.round(p95)} ms` : "—";
  return `${left} / ${right}`;
}

export function BenchmarkView() {
  const [summary, setSummary] = useState<BenchmarkSummary>(FALLBACK_BENCHMARK_SUMMARY);
  const [fromFile, setFromFile] = useState(false);
  const [stressMode, setStressMode] = useState(false);
  const modeRadioRefs = useRef<(HTMLButtonElement | null)[]>([]);

  useEffect(() => {
    let active = true;
    fetchEvalSummary().then((res) => {
      if (!active) return;
      setSummary(res.summary);
      setFromFile(res.fromFile);
    });
    return () => {
      active = false;
    };
  }, []);

  const displayedSummary = stressMode ? WORST_CASE_STRESS_DATA.summary : summary;
  const hasCoverageColumn = displayedSummary.arms.some(
    (arm) => arm.auto_accept_coverage !== undefined && arm.auto_accept_coverage !== null
  );

  const handleModeKeyDown = (event: KeyboardEvent<HTMLButtonElement>, idx: number) => {
    if (event.key === "ArrowRight" || event.key === "ArrowLeft") {
      event.preventDefault();
      const nextIdx = (idx + 1) % 2;
      setStressMode(nextIdx === 1);
      modeRadioRefs.current[nextIdx]?.focus();
    }
  };

  return (
    <div id="panel-benchmark" role="tabpanel" aria-labelledby="tab-benchmark" className="space-y-8">
      <div className="flex flex-wrap items-end justify-between gap-4 pt-2">
        <div className="space-y-2">
          <h1 className="hero-headline">Offline benchmark and safety boundaries</h1>
          <p className="type-body prose-measure m-0" style={{ color: "var(--text-muted)" }}>
            Four-arm ablation results, articulatory limits, and everyday non-clinical scope for
            adults (18+).
          </p>
        </div>

        {/* break-ui Worst-Case Stress Toggle with Roving Tabindex */}
        <div
          className="segmented-track shrink-0"
          role="radiogroup"
          aria-label="Benchmark display data mode"
        >
          <button
            ref={(el) => {
              modeRadioRefs.current[0] = el;
            }}
            type="button"
            role="radio"
            tabIndex={!stressMode ? 0 : -1}
            aria-checked={!stressMode}
            onClick={() => setStressMode(false)}
            onKeyDown={(e) => handleModeKeyDown(e, 0)}
            className="segmented-option"
          >
            Demo data
          </button>
          <button
            ref={(el) => {
              modeRadioRefs.current[1] = el;
            }}
            type="button"
            role="radio"
            tabIndex={stressMode ? 0 : -1}
            aria-checked={stressMode}
            onClick={() => setStressMode(true)}
            onKeyDown={(e) => handleModeKeyDown(e, 1)}
            className="segmented-option"
          >
            Worst-case stress text
          </button>
        </div>
      </div>

      {/* Worst-Case UI Stress Check Preview Panel */}
      {stressMode && (
        <section
          aria-label="Worst-case UI stress test preview"
          className="rounded-xl p-5 space-y-4"
          style={{
            backgroundColor: "var(--state-gate-bg)",
            border: "2px solid var(--state-gate-border)",
          }}
        >
          <div className="space-y-1">
            <h2 className="type-heading m-0" style={{ color: "var(--state-gate-text)" }}>
              Worst-case layout stress preview
            </h2>
            <p className="type-sm m-0" style={{ color: "var(--text-primary)" }}>
              Tests mixed RTL/LTR names, long uninterrupted utterances, unbreakable tokens, zero
              candidates, and extreme numeric bounds without horizontal overflow.
            </p>
          </div>

          <div
            className="grid grid-cols-1 md:grid-cols-2 gap-4 pt-3"
            style={{ borderTop: "1px solid var(--border-hairline)" }}
          >
            <div className="space-y-2 min-w-0">
              <p
                className="type-body font-semibold m-0 break-words"
                dir="auto"
                style={{ color: "var(--text-primary)" }}
              >
                {WORST_CASE_STRESS_DATA.speakerLabel}
              </p>
              <p className="type-body m-0 break-words" style={{ color: "var(--text-primary)" }}>
                “{WORST_CASE_STRESS_DATA.longUtterance}”
              </p>
              <p
                className="type-sm m-0 break-all tabular-nums"
                style={{ color: "var(--text-muted)" }}
              >
                Token: {WORST_CASE_STRESS_DATA.unbreakableToken}
              </p>
            </div>

            <div
              className="rounded-lg p-4 space-y-2 min-w-0"
              style={{
                backgroundColor: "var(--bg-surface)",
                border: "1px solid var(--border-hairline)",
              }}
            >
              <p className="type-body font-semibold m-0" style={{ color: "var(--text-primary)" }}>
                Zero-candidate fallback check ({WORST_CASE_STRESS_DATA.emptyCandidates.length}{" "}
                candidates)
              </p>
              <p className="type-sm m-0" style={{ color: "var(--text-muted)" }}>
                When zero candidates return, voicing stays locked and the speaker is routed to the
                one-turn binary yes or no repair prompt.
              </p>
            </div>
          </div>
        </section>
      )}

      {/* Protocol Metadata & 4-Arm Ablation Table */}
      <section
        aria-label="Evaluation protocol verification"
        className="rounded-xl p-6 space-y-5"
        style={{
          backgroundColor: "var(--bg-surface)",
          border: "1px solid var(--border-hairline)",
        }}
      >
        <div className="flex flex-wrap items-baseline justify-between gap-2">
          <h2 className="type-heading m-0" style={{ color: "var(--text-primary)" }}>
            Four-arm ablation table (Track-B real audio-visual corpora)
          </h2>
          <span className="type-sm tabular-nums" style={{ color: "var(--text-muted)" }}>
            {stressMode
              ? "Synthetic stress fixture"
              : fromFile
                ? `Loaded /eval_summary.json (${displayedSummary.generated_at})`
                : `Fallback schema (${displayedSummary.generated_at})`}
          </span>
        </div>

        <div
          className="grid grid-cols-2 sm:grid-cols-4 gap-4 py-3 tabular-nums"
          style={{
            borderTop: "1px solid var(--border-hairline)",
            borderBottom: "1px solid var(--border-hairline)",
          }}
        >
          <div>
            <div className="type-sm" style={{ color: "var(--text-muted)" }}>
              Speaker overlap
            </div>
            <div className="type-body font-semibold" style={{ color: "var(--text-primary)" }}>
              {displayedSummary.protocol.speaker_overlap_pct !== null
                ? `${displayedSummary.protocol.speaker_overlap_pct.toFixed(1)}%`
                : "—"}
            </div>
          </div>
          <div>
            <div className="type-sm" style={{ color: "var(--text-muted)" }}>
              Raw participant audio files committed
            </div>
            <div
              className="type-body font-semibold"
              style={{ color: "var(--state-confirmed-text)" }}
            >
              {displayedSummary.protocol.raw_patient_files_committed}
            </div>
          </div>
          <div>
            <div className="type-sm" style={{ color: "var(--text-muted)" }}>
              Evaluation strata
            </div>
            <div className="type-body font-semibold" style={{ color: "var(--text-primary)" }}>
              {displayedSummary.protocol.speaker_count !== null
                ? displayedSummary.protocol.speaker_count
                : "—"}
            </div>
          </div>
          <div>
            <div className="type-sm" style={{ color: "var(--text-muted)" }}>
              Evaluated utterances
            </div>
            <div className="type-body font-semibold" style={{ color: "var(--text-primary)" }}>
              {displayedSummary.protocol.utterance_count !== null
                ? displayedSummary.protocol.utterance_count.toLocaleString()
                : "—"}
            </div>
          </div>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full border-collapse text-left tabular-nums">
            <thead>
              <tr style={{ borderBottom: "2px solid var(--border-hairline)" }}>
                <th
                  className="py-3 pr-4 type-sm font-semibold"
                  style={{ color: "var(--text-primary)" }}
                >
                  Evaluation arm
                </th>
                <th
                  className="py-3 px-3 type-sm font-semibold"
                  style={{ color: "var(--text-primary)" }}
                >
                  Speaker-Macro WER
                </th>
                <th
                  className="py-3 px-3 type-sm font-semibold"
                  style={{ color: "var(--text-primary)" }}
                >
                  Recall@3
                </th>
                <th
                  className="py-3 px-3 type-sm font-semibold"
                  style={{ color: "var(--text-primary)" }}
                >
                  Negation-Preservation Rate
                </th>
                <th
                  className="py-3 px-3 type-sm font-semibold"
                  style={{ color: "var(--text-primary)" }}
                >
                  Unconfirmed Silent-Overwrite Rate
                </th>
                {hasCoverageColumn && (
                  <th
                    className="py-3 px-3 type-sm font-semibold"
                    style={{ color: "var(--text-primary)" }}
                  >
                    Auto-accept coverage
                  </th>
                )}
                <th
                  className="py-3 px-3 type-sm font-semibold"
                  style={{ color: "var(--text-primary)" }}
                >
                  Out-of-Fold ECE
                </th>
                <th
                  className="py-3 pl-3 type-sm font-semibold"
                  style={{ color: "var(--text-primary)" }}
                >
                  p50 / p95 Latency
                </th>
              </tr>
            </thead>
            <tbody>
              {displayedSummary.arms.map((arm) => (
                <tr key={arm.arm_id} style={{ borderBottom: "1px solid var(--border-hairline)" }}>
                  <td
                    className="py-3.5 pr-4 type-sm break-words max-w-[300px]"
                    style={{ color: "var(--text-primary)", fontWeight: 600 }}
                  >
                    {arm.label}
                  </td>
                  <td className="py-3.5 px-3 type-sm" style={{ color: "var(--text-primary)" }}>
                    {formatPct(arm.speaker_macro_wer)}
                  </td>
                  <td className="py-3.5 px-3 type-sm" style={{ color: "var(--text-primary)" }}>
                    {formatPct(arm.recall_at_3)}
                  </td>
                  <td className="py-3.5 px-3 type-sm" style={{ color: "var(--text-primary)" }}>
                    {formatPct(arm.negation_preservation_rate)}
                  </td>
                  <td
                    className="py-3.5 px-3 type-sm font-semibold"
                    style={{
                      color:
                        arm.unconfirmed_silent_overwrite_rate === 0
                          ? "var(--state-confirmed-text)"
                          : arm.unconfirmed_silent_overwrite_rate !== null
                            ? "var(--state-overwrite-text)"
                            : "var(--text-muted)",
                    }}
                  >
                    {formatPct(arm.unconfirmed_silent_overwrite_rate)}
                  </td>
                  {hasCoverageColumn && (
                    <td className="py-3.5 px-3 type-sm" style={{ color: "var(--text-primary)" }}>
                      {formatPct(arm.auto_accept_coverage)}
                    </td>
                  )}
                  <td className="py-3.5 px-3 type-sm" style={{ color: "var(--text-primary)" }}>
                    {formatDecimal(arm.oof_ece)}
                  </td>
                  <td
                    className="py-3.5 pl-3 type-sm whitespace-nowrap"
                    style={{ color: "var(--text-muted)" }}
                  >
                    {formatLatencyPair(arm.latency_p50_ms, arm.latency_p95_ms)}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>

        <p className="type-sm prose-measure m-0" style={{ color: "var(--text-muted)" }}>
          <strong style={{ color: "var(--text-primary)" }}>Known intra-viseme limit:</strong>{" "}
          {displayedSummary.intra_viseme_honesty_note}
        </p>
      </section>

      {/* Citations & Non-Clinical Adult (18+) Scope Note */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <section
          aria-label="Dataset citations and licensing"
          className="rounded-xl p-6 space-y-3"
          style={{
            backgroundColor: "var(--bg-surface)",
            border: "1px solid var(--border-hairline)",
          }}
        >
          <h2 className="type-heading m-0" style={{ color: "var(--text-primary)" }}>
            Dataset citations and isolation
          </h2>
          <ul
            className="space-y-2.5 pl-5 m-0 type-body prose-measure"
            style={{ color: "var(--text-primary)" }}
          >
            <li>{displayedSummary.citation_cremad}</li>
            {displayedSummary.citation_grid && <li>{displayedSummary.citation_grid}</li>}
            <li>{displayedSummary.citation_torgo}</li>
          </ul>
          <p className="type-sm prose-measure m-0 pt-2" style={{ color: "var(--text-muted)" }}>
            Track-B evaluates 48 real RGB video utterances across 8 verified disjoint speakers
            (CREMA-D ODbL v1.0 + GRID CC BY 4.0, 100.0% MediaPipe FaceLandmarker detection, 0.0%
            speaker overlap). Supplementary Track-A evaluates 24 dysarthric and control TORGO audio
            utterances (USOR reduced from 62.5% to 8.3% via out-of-fold selective abstention). Raw
            TORGO audio and Carstens AG500 articulatory files stay strictly local and are never
            committed to Git or hosted publicly.
          </p>
        </section>

        <section
          aria-label="Everyday non-clinical scope and safety boundaries"
          className="rounded-xl p-6 space-y-3"
          style={{
            backgroundColor: "var(--bg-surface)",
            border: "1px solid var(--border-hairline)",
          }}
        >
          <h2 className="type-heading m-0" style={{ color: "var(--text-primary)" }}>
            Scope and safety boundaries (adults 18+)
          </h2>
          <ul
            className="space-y-2 pl-5 m-0 type-body prose-measure"
            style={{ color: "var(--text-primary)" }}
          >
            <li>
              Built for adults (18+) as an everyday speech-clarity and communication repair aid at
              home, work, or with a helper.
            </li>
            <li>
              Strictly non-clinical: provides zero medical diagnosis, severity grading, therapy
              instructions, or emergency triage.
            </li>
            <li>
              Never auto-voices a guess: speech output unlocks only after an explicit single-use
              speaker confirmation token is verified.
            </li>
            <li>
              Camera and microphone remain off by default, run with store=False on Gemini API
              calls, and release every media track immediately on Stop.
            </li>
            <li>
              Live Gemini TTS output preserves SynthID watermarks verbatim and is labeled clearly
              beside the original audio replay.
            </li>
          </ul>
        </section>
      </div>
    </div>
  );
}
