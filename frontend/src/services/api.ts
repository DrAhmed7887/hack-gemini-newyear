import { FALLBACK_BENCHMARK_SUMMARY } from "../data/fallbackBenchmark";
import { FALLBACK_SCENARIOS } from "../data/fallbackScenarios";
import type {
  AnalysisPayload,
  AnalyzeRequest,
  BenchmarkSummary,
  ConfirmRequest,
  ConfirmResponse,
  HealthResponse,
  LiveSessionRequest,
  LiveSessionResponse,
  RepairTurnRequest,
  RepairTurnResponse,
  ScenarioItem,
  ScenariosResponse,
  VoiceConfirmedRequest,
  VoiceConfirmedResponse,
} from "../types/api";

async function parseJsonOrThrow<T>(response: Response, fallbackMessage: string): Promise<T> {
  if (!response.ok) {
    const body = await response.json().catch(() => ({}));
    const detail =
      typeof body?.detail === "string"
        ? body.detail
        : `${fallbackMessage} (HTTP ${response.status})`;
    throw new Error(detail);
  }
  return (await response.json()) as T;
}

export async function fetchHealth(): Promise<HealthResponse | null> {
  try {
    const res = await fetch("/api/health");
    if (!res.ok) return null;
    return (await res.json()) as HealthResponse;
  } catch {
    return null;
  }
}

export async function fetchScenarios(): Promise<{
  scenarios: ScenarioItem[];
  fromBackend: boolean;
}> {
  try {
    const res = await fetch("/api/scenarios");
    if (!res.ok) {
      return { scenarios: FALLBACK_SCENARIOS, fromBackend: false };
    }
    const data = (await res.json()) as ScenariosResponse;
    if (Array.isArray(data.scenarios) && data.scenarios.length > 0) {
      return { scenarios: data.scenarios, fromBackend: true };
    }
    return { scenarios: FALLBACK_SCENARIOS, fromBackend: false };
  } catch {
    return { scenarios: FALLBACK_SCENARIOS, fromBackend: false };
  }
}

export async function analyzeUtterance(payload: AnalyzeRequest): Promise<AnalysisPayload> {
  const res = await fetch("/api/analyze", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  return parseJsonOrThrow<AnalysisPayload>(res, "Live Gemini analysis failed");
}

export async function confirmCandidate(payload: ConfirmRequest): Promise<ConfirmResponse> {
  const res = await fetch("/api/confirm", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  return parseJsonOrThrow<ConfirmResponse>(res, "Confirmation token request failed");
}

export async function voiceConfirmed(
  payload: VoiceConfirmedRequest
): Promise<VoiceConfirmedResponse> {
  const res = await fetch("/api/voice-confirmed", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  return parseJsonOrThrow<VoiceConfirmedResponse>(res, "Confirmed voicing failed");
}

export async function createLiveSession(
  payload: LiveSessionRequest
): Promise<LiveSessionResponse> {
  const res = await fetch("/api/live-session", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  return parseJsonOrThrow<LiveSessionResponse>(res, "Live repair session unavailable");
}

export async function submitRepairTurn(
  payload: RepairTurnRequest
): Promise<RepairTurnResponse> {
  const res = await fetch("/api/repair-turn", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  return parseJsonOrThrow<RepairTurnResponse>(res, "Binary yes/no repair turn failed");
}

export async function fetchEvalSummary(): Promise<{
  summary: BenchmarkSummary;
  fromFile: boolean;
}> {
  try {
    const res = await fetch("/eval_summary.json");
    if (!res.ok) {
      return { summary: FALLBACK_BENCHMARK_SUMMARY, fromFile: false };
    }
    const data = (await res.json()) as BenchmarkSummary;
    if (Array.isArray(data.arms) && data.arms.length > 0) {
      return { summary: data, fromFile: true };
    }
    return { summary: FALLBACK_BENCHMARK_SUMMARY, fromFile: false };
  } catch {
    return { summary: FALLBACK_BENCHMARK_SUMMARY, fromFile: false };
  }
}
