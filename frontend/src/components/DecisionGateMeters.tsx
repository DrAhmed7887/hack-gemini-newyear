import {
  formatAnalysisSourceLabel,
  type AnalysisSource,
  type DecisionGate,
} from "../types/api";

interface DecisionGateMetersProps {
  gate: DecisionGate;
  decisionModel: string;
  source: AnalysisSource | string;
  modelUsed: string;
  latencyMs?: number;
}

const POLICY_LABELS: Record<string, string> = {
  highlight_negation_guard: "Highlight negation guard and wait for speaker confirmation",
  binary_yes_no_first: "Lead with one yes or no confirmation question",
  confirm_3_cards: "Show 3 ranked candidates and wait for speaker confirmation",
};

function clampPct(noul: number): number {
  const safe = Number.isFinite(noul) ? noul : 0;
  return Math.max(0, Math.min(100, safe * 100));
}

export function DecisionGateMeters({
  gate,
  decisionModel,
  source,
  modelUsed,
  latencyMs,
}: DecisionGateMetersProps) {
  const conflictPct = clampPct(gate.lip_audio_conflict.noul);
  const negationPct = clampPct(gate.negation_flip_risk.noul);
  const routingPct = clampPct(gate.routing_action.confidence);
  const policyText =
    POLICY_LABELS[gate.routing_action.choice] ?? gate.routing_action.choice;
  const sourceLabel = formatAnalysisSourceLabel(source, modelUsed);

  return (
    <div
      className="pt-4 space-y-3"
      style={{ borderTop: "1px solid var(--border-hairline)" }}
    >
      <div className="flex flex-wrap items-baseline justify-between gap-2">
        <h3 className="type-body font-semibold m-0" style={{ color: "var(--text-primary)" }}>
          Conflict and negation safety check
        </h3>
        <span className="type-sm tabular-nums" style={{ color: "var(--text-muted)" }}>
          {sourceLabel}
          {typeof latencyMs === "number" ? ` · ${latencyMs} ms` : ""}
        </span>
      </div>

      <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
        <div className="space-y-1.5">
          <div className="flex items-center justify-between gap-2 type-sm tabular-nums">
            <span style={{ color: "var(--text-primary)" }}>Lip-audio mismatch</span>
            <strong style={{ color: "var(--state-gate-text)" }}>
              {conflictPct.toFixed(0)}%
            </strong>
          </div>
          <div
            className="h-2.5 w-full rounded-full overflow-hidden"
            style={{ backgroundColor: "var(--bg-subtle)" }}
            role="meter"
            aria-label="Lip-audio conflict probability"
            aria-valuemin={0}
            aria-valuemax={1}
            aria-valuenow={Number(gate.lip_audio_conflict.noul.toFixed(2))}
          >
            <div
              className="h-full rounded-full ui-progress-fill"
              style={{
                width: `${conflictPct}%`,
                backgroundColor: "var(--state-gate-border)",
              }}
            />
          </div>
        </div>

        <div className="space-y-1.5">
          <div className="flex items-center justify-between gap-2 type-sm tabular-nums">
            <span style={{ color: "var(--text-primary)" }}>Negation drop risk</span>
            <strong
              style={{
                color:
                  negationPct >= 50
                    ? "var(--state-overwrite-text)"
                    : "var(--text-muted)",
              }}
            >
              {negationPct.toFixed(0)}%
            </strong>
          </div>
          <div
            className="h-2.5 w-full rounded-full overflow-hidden"
            style={{ backgroundColor: "var(--bg-subtle)" }}
            role="meter"
            aria-label="Negation flip risk probability"
            aria-valuemin={0}
            aria-valuemax={1}
            aria-valuenow={Number(gate.negation_flip_risk.noul.toFixed(2))}
          >
            <div
              className="h-full rounded-full ui-progress-fill"
              style={{
                width: `${negationPct}%`,
                backgroundColor:
                  negationPct >= 50
                    ? "var(--state-overwrite-border)"
                    : "var(--accent-primary)",
              }}
            />
          </div>
        </div>
      </div>

      <div
        className="flex flex-wrap items-center justify-between gap-2 pt-2 type-sm tabular-nums"
        style={{
          borderTop: "1px solid var(--border-hairline)",
          color: "var(--text-muted)",
        }}
      >
        <span>
          <strong style={{ color: "var(--text-primary)" }}>Safety action:</strong>{" "}
          {policyText} ({routingPct.toFixed(0)}%)
        </span>
        <span style={{ color: "var(--state-gate-text)", fontWeight: 600 }}>
          Auto-voicing locked by speaker-confirmation policy
        </span>
      </div>

      <details className="pt-1 type-sm" style={{ color: "var(--text-muted)" }}>
        <summary className="cursor-pointer font-medium select-none">
          Technical details (Gemini models, calibrated scores &amp; verification)
        </summary>
        <div className="pt-2 space-y-1 tabular-nums">
          <p className="m-0">
            Candidate model: {modelUsed} · Decision model: {decisionModel.replace("models/", "")} ·
            API policy: v1beta (store=False, 0 decision output tokens)
          </p>
          <p className="m-0">
            Calibrated noul probabilities: lip_audio_conflict={gate.lip_audio_conflict.noul.toFixed(3)},{" "}
            negation_flip_risk={gate.negation_flip_risk.noul.toFixed(3)}, routing_choice=
            {gate.routing_action.choice} ({gate.routing_action.confidence.toFixed(3)})
          </p>
          <p className="m-0">
            Voicing guard: server-signed HMAC-SHA256 candidate digest + single-use jti confirmation
            token required before Gemini 3.8 TTS synthesis.
          </p>
        </div>
      </details>
    </div>
  );
}
