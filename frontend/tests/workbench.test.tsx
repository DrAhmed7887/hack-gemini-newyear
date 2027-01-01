import { readFileSync, readdirSync, statSync } from "node:fs";
import { join, resolve } from "node:path";
import { act, fireEvent, render, screen, waitFor } from "@testing-library/react";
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
        model_used: "gemini-helium",
        decision_model_used: "gemini-decision-2",
        candidate_set_token: "live_candidate_set_sig",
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
        confirmed_text: body?.confirmed_text ?? "Don't forget a jacket.",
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
        source: "live_gemini_tts",
        audio_wav_b64: FALLBACK_SCENARIOS[0].sample_audio_wav_b64,
        mime_type: "audio/wav",
        model_used: "gemini-3.8-flash-lite-tts",
        provenance_label: "AI-voiced via Gemini (SynthID watermark preserved)",
        confirmed_text: body?.confirmed_text ?? "Don't forget a jacket.",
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
        session_nonce: body?.session_nonce ?? "demo_dont_forget_jacket_negation",
        candidate_set_token: "repaired_candidate_set_sig",
        candidates: [
          {
            id: "rep_1",
            rank: 1,
            text: "Don't forget a jacket.",
            viseme_match_note: "Confirmed negation on jacket reminder.",
          },
          {
            id: "rep_2",
            rank: 2,
            text: "Don't forget the jacket.",
            viseme_match_note: "Definite article variant.",
          },
          {
            id: "rep_3",
            rank: 3,
            text: "Please bring a jacket with you.",
            viseme_match_note: "Alternative jacket phrasing.",
          },
        ],
        followup_yes_no_question: "Did you mean 'Don't forget a jacket'?",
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

  it("renders mute-safe Click-1 workbench with real recorded mouth-ROI strip without camera prompt", async () => {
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

    expect(screen.getByRole("radio", { name: "Don't forget a jacket" })).toBeInTheDocument();
    expect(screen.getByRole("radio", { name: "A case our system got wrong" })).toBeInTheDocument();
    expect(screen.getByText(/Track-B benchmark capture/i)).toBeInTheDocument();
    expect(screen.getByText("Negation polarity guard active")).toBeInTheDocument();
    expect(
      screen.getByAltText(/Chronological 6-frame lower-face mouth ROI strip/i)
    ).toBeInTheDocument();
    expect(
      screen.getByText(/Technical details \(Gemini models, calibrated scores/i)
    ).toBeInTheDocument();

    await waitFor(() => {
      expect(screen.getByText(/CREMA-D Actor 1004/i)).toBeInTheDocument();
    });
    expect(getUserMedia).not.toHaveBeenCalled();
  });

  it("locks voicing strictly before speaker confirmation and keeps auto_voice_allowed=false", async () => {
    mockDefaultFetch();
    render(<App />);

    await waitFor(() => {
      expect(screen.getByText("Voicing locked until speaker confirms")).toBeInTheDocument();
    });
    expect(
      screen.queryByRole("button", { name: /Play confirmed Gemini voice/i })
    ).not.toBeInTheDocument();
    expect(
      screen.getByText("Auto-voicing locked by speaker-confirmation policy")
    ).toBeInTheDocument();

    for (const s of FALLBACK_SCENARIOS) {
      expect(s.precomputed_analysis.decision_gate.auto_voice_allowed).toBe(false);
      expect(s.precomputed_analysis.source).toBe("recorded_real_capture");
      expect(Boolean(s.mouth_strip_jpeg_b64)).toBe(true);
    }
  });

  it("unlocks Gemini TTS voicing with SynthID provenance and sends candidate_set_token on /api/confirm", async () => {
    const user = userEvent.setup();
    const onConfirm = vi.fn();
    const onVoiceConfirmed = vi.fn();
    mockDefaultFetch({ onConfirm, onVoiceConfirmed });

    render(<App />);

    const option1 = screen.getByRole("button", {
      name: /don't forget a jacket/i,
    });
    await user.click(option1);

    await waitFor(() => {
      expect(onConfirm).toHaveBeenCalledWith(
        expect.objectContaining({
          candidate_id: "cand_1",
          candidate_set_token: "offline_fixture_token",
        })
      );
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

  it("honestly labels deterministic_fallback for /api/analyze and /api/voice-confirmed when no key exists", async () => {
    const user = userEvent.setup();
    mockDefaultFetch({
      onAnalyze: () => ({
        ...FALLBACK_SCENARIOS[0].precomputed_analysis,
        source: "deterministic_fallback",
        model_used: "deterministic-fallback",
        decision_model_used: "deterministic-fallback",
        candidate_set_token: "fallback_sig",
        latency_ms: 12,
      }),
      onVoiceConfirmed: (body: unknown) => ({
        source: "deterministic_fallback",
        audio_wav_b64: FALLBACK_SCENARIOS[0].sample_audio_wav_b64,
        mime_type: "audio/wav",
        model_used: "synthetic-tone-fallback",
        provenance_label: "Offline synthetic tone preview (no Gemini TTS called)",
        confirmed_text: (body as { confirmed_text?: string })?.confirmed_text ?? "",
        latency_ms: 8,
      }),
    });

    render(<App />);

    await user.click(screen.getByRole("button", { name: /Run live Gemini API check/i }));
    await waitFor(() => {
      expect(
        screen.getByText(/Offline deterministic fallback \(no server key\)/i)
      ).toBeInTheDocument();
    });
    expect(screen.queryByText(/Live Gemini API check completed/i)).not.toBeInTheDocument();

    await user.click(
      screen.getByRole("button", { name: /don't forget a jacket/i })
    );
    await waitFor(() => {
      expect(
        screen.getByText(/Offline synthetic tone preview \(no Gemini TTS called\)/i)
      ).toBeInTheDocument();
    });
    expect(
      screen.queryByText(/AI-voiced via Gemini \(SynthID watermark preserved\)/i)
    ).not.toBeInTheDocument();
  });

  it("does NOT fire keyboard shortcuts 1-3 when focus is on a tab or external button", async () => {
    const onConfirm = vi.fn();
    mockDefaultFetch({ onConfirm });

    render(<App />);

    // Focus a tab in the masthead -> pressing "1" MUST NOT confirm Option 1
    const sandboxTab = screen.getByRole("tab", { name: "Sandbox replay" });
    sandboxTab.focus();
    fireEvent.keyDown(window, { key: "1" });
    expect(onConfirm).not.toHaveBeenCalled();

    // Focus an external button outside the deck -> pressing "1" MUST NOT confirm Option 1
    const liveCheckBtn = screen.getByRole("button", { name: /Run live Gemini API check/i });
    liveCheckBtn.focus();
    fireEvent.keyDown(window, { key: "1" });
    expect(onConfirm).not.toHaveBeenCalled();

    // Focus inside the confirmation deck -> pressing "1" DOES confirm Option 1
    const option1 = screen.getByRole("button", {
      name: /don't forget a jacket/i,
    });
    act(() => {
      option1.focus();
    });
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

  it("runs 1-turn binary Yes/No repair via /api/repair-turn, updates candidate_set_token, and keeps voicing locked", async () => {
    const user = userEvent.setup();
    const onRepairTurn = vi.fn();
    const onConfirm = vi.fn();
    mockDefaultFetch({ onRepairTurn, onConfirm });

    render(<App />);

    await user.click(
      screen.getByRole("button", { name: /None of these: ask one yes or no question/i })
    );
    expect(
      screen.getByText("[Editorial note] Did you say 'Don't forget a jacket'?")
    ).toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: "Yes" }));

    await waitFor(() => {
      expect(onRepairTurn).toHaveBeenCalledWith(
        expect.objectContaining({ yes_no_answer: "yes" })
      );
    });

    expect(screen.getByText("Voicing locked until speaker confirms")).toBeInTheDocument();
    const newCard = screen.getByRole("button", {
      name: /Please bring a jacket with you\./i,
    });
    await user.click(newCard);

    await waitFor(() => {
      expect(onConfirm).toHaveBeenCalledWith(
        expect.objectContaining({
          candidate_set_token: "repaired_candidate_set_sig",
        })
      );
    });
  });

  it("displays honest /p, b, m/ failure explanation and auto-opens binary repair on 'A case our system got wrong'", async () => {
    const user = userEvent.setup();
    mockDefaultFetch();
    render(<App />);

    await user.click(screen.getByRole("radio", { name: "A case our system got wrong" }));

    expect(
      screen.getByText("Honest articulatory limit: /p, b, m/ bilabial homophenes")
    ).toBeInTheDocument();
    expect(
      screen.getByRole("button", { name: /bin blue with m one soon/i })
    ).toBeInTheDocument();
    // P2 routing_action = binary_yes_no_first auto-opens the binary repair panel
    expect(screen.getByText("One-turn binary repair question")).toBeInTheDocument();
  });

  it("posts real WAV, real 6-frame mouth-ROI strip, and zero hints to /api/analyze on 'Run live Gemini API check'", async () => {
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
        mouth_strip_jpeg_b64: expect.any(String),
        audio_only_hint: null,
        scenario_id: null,
        include_audio_baseline: true,
      })
    );
    expect(
      screen.getByText(/Live Gemini API check completed via gemini-helium/i)
    ).toBeInTheDocument();
  });

  it("renders Offline benchmark non-clinical participant wording, citations, and Worst-case stress text toggle", async () => {
    const user = userEvent.setup();
    mockDefaultFetch();
    render(<App />);

    await user.click(screen.getByRole("tab", { name: "Offline benchmark" }));

    await waitFor(() => {
      expect(screen.getByText(/Four-arm ablation table/i)).toBeInTheDocument();
    });
    expect(screen.getByText("Raw participant audio files committed")).toBeInTheDocument();
    expect(screen.queryByText("Raw patient files committed")).not.toBeInTheDocument();
    expect(screen.getByText(/Rudzicz, F\., Namasivayam/i)).toBeInTheDocument();
    expect(screen.getByText(/Cooke, M\., Barker/i)).toBeInTheDocument();
    expect(screen.getAllByText(/CREMA-D/i).length).toBeGreaterThanOrEqual(1);
    expect(screen.getByText(/Strictly non-clinical/i)).toBeInTheDocument();

    await user.click(screen.getByRole("radio", { name: "Worst-case stress text" }));
    expect(screen.getByText("Worst-case layout stress preview")).toBeInTheDocument();
    expect(screen.getByText(/عبد الرحمن آل ثاني/)).toBeInTheDocument();
    expect(
      screen.getByText(/Zero-candidate fallback check \(0 candidates\)/i)
    ).toBeInTheDocument();
  });

  it("supports arrow-key roving tabIndex on tabs and omits aria-controls on inactive tabs", async () => {
    mockDefaultFetch();
    render(<App />);

    const sandboxTab = screen.getByRole("tab", { name: "Sandbox replay" });
    const liveTab = screen.getByRole("tab", { name: "Live camera & mic" });
    const benchTab = screen.getByRole("tab", { name: "Offline benchmark" });

    expect(sandboxTab).toHaveAttribute("aria-controls", "panel-sandbox");
    expect(liveTab).not.toHaveAttribute("aria-controls");
    expect(benchTab).not.toHaveAttribute("aria-controls");
    expect(sandboxTab.tabIndex).toBe(0);
    expect(liveTab.tabIndex).toBe(-1);

    sandboxTab.focus();
    fireEvent.keyDown(sandboxTab, { key: "ArrowRight" });
    await waitFor(() => {
      expect(liveTab).toHaveAttribute("aria-selected", "true");
    });
    expect(liveTab.tabIndex).toBe(0);
    expect(sandboxTab).not.toHaveAttribute("aria-controls");
  });

  it("refuses head-nod confirmation without explicit card focus, and confirms only once a card is focused", async () => {
    const user = userEvent.setup();
    const onConfirm = vi.fn();
    mockDefaultFetch({ onConfirm });
    render(<App />);

    // P1-6: Head nod without explicitly focusing a candidate card MUST NOT confirm Option 1
    await user.click(screen.getByRole("button", { name: /Simulate head nod \(600 ms\)/i }));
    expect(
      screen.getByText("Focus a candidate card first before confirming with a head nod.")
    ).toBeInTheDocument();
    expect(screen.queryByRole("progressbar")).not.toBeInTheDocument();
    expect(onConfirm).not.toHaveBeenCalled();

    // Explicitly focus Option 2, then trigger 600 ms head-nod dwell -> confirms Option 2!
    const option2 = screen.getByRole("button", {
      name: /don't forget a packet/i,
    });
    fireEvent.focus(option2);
    await user.click(screen.getByRole("button", { name: /Simulate head nod \(600 ms\)/i }));
    expect(screen.getByRole("progressbar")).toBeInTheDocument();

    await waitFor(
      () => {
        expect(onConfirm).toHaveBeenCalledWith(
          expect.objectContaining({
            candidate_id: "cand_2",
            confirmation_method: "head_nod",
          })
        );
      },
      { timeout: 1800 }
    );
  });

  it("toggles Daylight and Evening themes on documentElement", async () => {
    const user = userEvent.setup();
    mockDefaultFetch();
    render(<App />);

    expect(document.documentElement.getAttribute("data-theme")).toBe("daylight");
    await user.click(screen.getByRole("radio", { name: "Evening" }));
    expect(document.documentElement.getAttribute("data-theme")).toBe("ink");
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
