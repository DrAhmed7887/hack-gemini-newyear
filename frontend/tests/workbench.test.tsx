import { readFileSync, readdirSync, statSync } from "node:fs";
import { join, resolve } from "node:path";
import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";
import App from "../src/App";
import { FALLBACK_BENCHMARK_SUMMARY } from "../src/data/fallbackBenchmark";
import { FALLBACK_SCENARIOS } from "../src/data/fallbackScenarios";

function mockDefaultFetch(overrides?: {
  onAnalyze?: (body: unknown) => unknown;
  onConfirm?: (body: unknown) => unknown;
  onVoiceConfirmed?: (body: unknown) => unknown;
  onRepairTurn?: (body: unknown) => unknown;
}) {
  return vi.spyOn(globalThis, "fetch").mockImplementation(async (input, init) => {
    const url = typeof input === "string" ? input : input.toString();
    const body = init?.body ? JSON.parse(String(init.body)) : undefined;

    if (url.endsWith("/api/scenarios")) {
      return new Response(JSON.stringify({ scenarios: FALLBACK_SCENARIOS }), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      });
    }

    if (url.endsWith("/eval_summary.json")) {
      return new Response(JSON.stringify(FALLBACK_BENCHMARK_SUMMARY), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      });
    }

    if (url.endsWith("/api/analyze")) {
      const custom = overrides?.onAnalyze?.(body);
      const payload = custom ?? {
        ...FALLBACK_SCENARIOS[0].precomputed_analysis,
        source: "live_gemini_api",
        latency_ms: 285,
      };
      return new Response(JSON.stringify(payload), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      });
    }

    if (url.endsWith("/api/confirm")) {
      const custom = overrides?.onConfirm?.(body);
      const payload = custom ?? {
        confirmation_token: "cGF5bG9hZA.hmacsignaturehex",
        confirmed_text: body?.confirmed_text ?? "Don't move my chair, my heel hurts.",
        issued_at: 1798765000,
        expires_in_seconds: 300,
      };
      return new Response(JSON.stringify(payload), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      });
    }

    if (url.endsWith("/api/voice-confirmed")) {
      const custom = overrides?.onVoiceConfirmed?.(body);
      const payload = custom ?? {
        audio_wav_b64: FALLBACK_SCENARIOS[0].sample_audio_wav_b64,
        mime_type: "audio/wav",
        model_used: "gemini-3.8-flash-lite-tts",
        provenance_label: "AI-voiced via Gemini (SynthID watermark preserved)",
        confirmed_text: body?.confirmed_text ?? "Don't move my chair, my heel hurts.",
        latency_ms: 340,
      };
      return new Response(JSON.stringify(payload), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      });
    }

    if (url.endsWith("/api/repair-turn")) {
      const custom = overrides?.onRepairTurn?.(body);
      const payload = custom ?? {
        session_nonce: body?.session_nonce ?? "demo_chair_heel_negation",
        candidates: [
          {
            id: "rep_1",
            rank: 1,
            text: "Don't move my chair, my heel hurts.",
            viseme_match_note: "Confirmed refusal to move chair.",
          },
          {
            id: "rep_2",
            rank: 2,
            text: "Don't move my chair right now.",
            viseme_match_note: "Direct chair refusal.",
          },
          {
            id: "rep_3",
            rank: 3,
            text: "Please leave my chair where it is.",
            viseme_match_note: "Alternative refusal phrasing.",
          },
        ],
        followup_yes_no_question: "Does your heel hurt right now?",
        model_used: "gemini-helium",
      };
      return new Response(JSON.stringify(payload), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      });
    }

    return new Response(JSON.stringify({ detail: "Not found" }), { status: 404 });
  });
}

describe("Say It My Way Workbench & Accessibility Suite", () => {
  beforeEach(() => {
    document.documentElement.setAttribute("data-theme", "daylight");
  });

  it("renders mute-safe Click-1 workbench without camera prompt or login wall", async () => {
    const getUserMedia = vi.fn();
    Object.defineProperty(navigator, "mediaDevices", {
      configurable: true,
      value: { getUserMedia },
    });
    mockDefaultFetch();

    render(<App />);

    expect(
      screen.getByRole("heading", {
        level: 1,
        name: "AI should never put wrong words in your mouth.",
      })
    ).toBeInTheDocument();

    expect(screen.getByRole("radio", { name: "Chair & heel discomfort" })).toBeInTheDocument();
    expect(screen.getByRole("radio", { name: "A case our system got wrong" })).toBeInTheDocument();
    expect(screen.getByText("Audio-only baseline")).toBeInTheDocument();
    expect(screen.getByText("Say It My Way: audio + 30-FPS lip movement")).toBeInTheDocument();
    await waitFor(() => {
      expect(screen.queryByText(/built-in offline fixtures/i)).not.toBeInTheDocument();
    });
    expect(getUserMedia).not.toHaveBeenCalled();
  });

  it("locks voicing strictly before speaker confirmation and keeps auto_voice_allowed=false", async () => {
    mockDefaultFetch();
    render(<App />);

    await waitFor(() => {
      expect(screen.queryByText(/built-in offline fixtures/i)).not.toBeInTheDocument();
    });
    expect(screen.getByText("Voicing locked until speaker confirms")).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: /Play confirmed Gemini voice/i })).not.toBeInTheDocument();
    expect(screen.getByText(/Auto-voice blocked \(false\)/i)).toBeInTheDocument();

    for (const s of FALLBACK_SCENARIOS) {
      expect(s.precomputed_analysis.decision_gate.auto_voice_allowed).toBe(false);
    }
  });

  it("unlocks Gemini TTS voicing with SynthID provenance only after /api/confirm -> /api/voice-confirmed", async () => {
    const user = userEvent.setup();
    const onConfirm = vi.fn();
    const onVoiceConfirmed = vi.fn();
    mockDefaultFetch({ onConfirm, onVoiceConfirmed });

    render(<App />);

    const option1 = screen.getByRole("button", {
      name: /Don't move my chair, my heel hurts\./i,
    });
    await user.click(option1);

    await waitFor(() => {
      expect(onConfirm).toHaveBeenCalledTimes(1);
      expect(onVoiceConfirmed).toHaveBeenCalledTimes(1);
    });

    await waitFor(() => {
      expect(
        screen.getByText(/AI-voiced via Gemini \(SynthID watermark preserved\)/i)
      ).toBeInTheDocument();
    });
    expect(
      screen.getByRole("button", { name: /Play confirmed Gemini voice/i })
    ).toBeEnabled();
    expect(screen.getByRole("button", { name: /Play original audio/i })).toBeEnabled();
  });

  it("supports keyboard shortcuts (1 confirms, 0 opens None of these repair)", async () => {
    const onConfirm = vi.fn();
    mockDefaultFetch({ onConfirm });

    render(<App />);

    fireEvent.keyDown(window, { key: "0" });
    expect(screen.getByText("One-turn binary repair question")).toBeInTheDocument();

    fireEvent.keyDown(window, { key: "1" });
    await waitFor(() => {
      expect(onConfirm).toHaveBeenCalledWith(
        expect.objectContaining({
          candidate_id: "cand_1",
          confirmation_method: "keyboard",
        })
      );
    });
  });

  it("runs 1-turn binary Yes/No repair via /api/repair-turn while keeping voicing locked", async () => {
    const user = userEvent.setup();
    const onRepairTurn = vi.fn();
    mockDefaultFetch({ onRepairTurn });

    render(<App />);

    await user.click(
      screen.getByRole("button", { name: /None of these: ask one yes or no question/i })
    );
    expect(
      screen.getByText("Are you asking us NOT to move your chair right now?")
    ).toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: "Yes" }));

    await waitFor(() => {
      expect(onRepairTurn).toHaveBeenCalledWith(
        expect.objectContaining({ yes_no_answer: "yes" })
      );
    });

    expect(screen.getByText("Voicing locked until speaker confirms")).toBeInTheDocument();
    expect(screen.getByText(/Please leave my chair where it is\./i)).toBeInTheDocument();
  });

  it("displays honest /p, b, m/ intra-viseme failure explanation on 'A case our system got wrong'", async () => {
    const user = userEvent.setup();
    mockDefaultFetch();
    render(<App />);

    await user.click(screen.getByRole("radio", { name: "A case our system got wrong" }));

    expect(
      screen.getByText("Honest articulatory limit: /p, b, m/ bilabial homophenes")
    ).toBeInTheDocument();
    expect(
      screen.getByRole("button", { name: /Pass the mat, please\./i })
    ).toBeInTheDocument();
  });

  it("posts real scenario WAV and 30-FPS kinematics to /api/analyze on 'Run live Gemini API check'", async () => {
    const user = userEvent.setup();
    const onAnalyze = vi.fn();
    mockDefaultFetch({ onAnalyze });
    render(<App />);

    await user.click(screen.getByRole("button", { name: /Run live Gemini API check/i }));

    await waitFor(() => {
      expect(onAnalyze).toHaveBeenCalledTimes(1);
    });
    expect(onAnalyze).toHaveBeenCalledWith(
      expect.objectContaining({
        audio_mime_type: "audio/wav",
        scenario_id: "chair_heel_negation",
      })
    );
    expect(screen.getByText(/Live check completed via gemini-helium/i)).toBeInTheDocument();
  });

  it("renders Offline benchmark citations, non-clinical scope, and Worst-case stress text toggle", async () => {
    const user = userEvent.setup();
    mockDefaultFetch();
    render(<App />);

    await user.click(screen.getByRole("tab", { name: "Offline benchmark" }));

    await waitFor(() => {
      expect(screen.getByText(/Four-arm ablation table/i)).toBeInTheDocument();
    });
    expect(screen.getByText(/Rudzicz, F\., Namasivayam/i)).toBeInTheDocument();
    expect(screen.getByText(/CREMA-D/i)).toBeInTheDocument();
    expect(screen.getByText(/Strictly non-clinical/i)).toBeInTheDocument();

    await user.click(screen.getByRole("radio", { name: "Worst-case stress text" }));
    expect(screen.getByText("Worst-case layout stress preview")).toBeInTheDocument();
    expect(screen.getByText(/عبد الرحمن آل ثاني/)).toBeInTheDocument();
    expect(screen.getByText(/Zero-candidate fallback check \(0 candidates\)/i)).toBeInTheDocument();
  });

  it("toggles Daylight and Evening themes on documentElement", async () => {
    const user = userEvent.setup();
    mockDefaultFetch();
    render(<App />);

    expect(document.documentElement.getAttribute("data-theme")).toBe("daylight");
    await user.click(screen.getByRole("radio", { name: "Evening" }));
    expect(document.documentElement.getAttribute("data-theme")).toBe("ink");
  });

  it("completes 600 ms simulated head-nod dwell to confirm focused candidate", async () => {
    const user = userEvent.setup();
    const onConfirm = vi.fn();
    mockDefaultFetch({ onConfirm });
    render(<App />);

    await user.click(screen.getByRole("button", { name: /Simulate head nod \(600 ms\)/i }));
    expect(screen.getByRole("progressbar")).toBeInTheDocument();

    await waitFor(
      () => {
        expect(onConfirm).toHaveBeenCalledWith(
          expect.objectContaining({
            candidate_id: "cand_1",
            confirmation_method: "head_nod",
          })
        );
      },
      { timeout: 1800 }
    );
  });

  it("has zero API key leaks, zero transition:all, and never uses track.enabled=false to stop tracks", () => {
    const rootDir = resolve(__dirname, "..");
    const filesToScan: string[] = [join(rootDir, "index.html")];

    const walk = (dir: string) => {
      for (const entry of readdirSync(dir)) {
        const full = join(dir, entry);
        if (statSync(full).isDirectory()) {
          walk(full);
        } else if (/\.(ts|tsx|css|html)$/.test(entry)) {
          filesToScan.push(full);
        }
      }
    };
    walk(join(rootDir, "src"));

    for (const file of filesToScan) {
      const content = readFileSync(file, "utf-8");
      expect(content, `API key leak in ${file}`).not.toMatch(/VITE_GEMINI_API_KEY|GEMINI_API_KEY/);
      expect(content, `transition: all in ${file}`).not.toMatch(/transition\s*:\s*all/i);
      expect(content, `track.enabled = false in ${file}`).not.toMatch(/track\.enabled\s*=\s*false/);
    }
  });
});
