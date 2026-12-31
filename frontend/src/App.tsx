import { lazy, Suspense, useEffect, useState } from "react";
import { BenchmarkView } from "./components/BenchmarkView";
import { Masthead } from "./components/Masthead";
import { SandboxView } from "./components/SandboxView";
import { FALLBACK_SCENARIOS } from "./data/fallbackScenarios";
import { fetchScenarios } from "./services/api";
import type { ScenarioItem, ThemeMode, WorkspaceTab } from "./types/api";

const LiveCaptureView = lazy(() =>
  import("./components/LiveCaptureView").then((m) => ({ default: m.LiveCaptureView }))
);

export default function App() {
  const [activeTab, setActiveTab] = useState<WorkspaceTab>("sandbox");
  const [theme, setTheme] = useState<ThemeMode>("daylight");
  const [scenarios, setScenarios] = useState<ScenarioItem[]>(FALLBACK_SCENARIOS);
  const [fromBackend, setFromBackend] = useState(false);
  const [pendingLiveRepair, setPendingLiveRepair] = useState<{
    sessionNonce: string;
    question: string;
    candidates: string[];
  } | null>(null);

  useEffect(() => {
    document.documentElement.setAttribute("data-theme", theme);
  }, [theme]);

  useEffect(() => {
    let active = true;
    fetchScenarios().then((res) => {
      if (!active) return;
      setScenarios(res.scenarios);
      setFromBackend(res.fromBackend);
    });
    return () => {
      active = false;
    };
  }, []);

  const handleRequestLiveRepair = (payload: {
    sessionNonce: string;
    question: string;
    candidates: string[];
  }) => {
    setPendingLiveRepair(payload);
    setActiveTab("live");
    window.scrollTo?.({ top: 0, behavior: "smooth" });
  };

  return (
    <div className="min-h-screen flex flex-col" style={{ backgroundColor: "var(--bg-canvas)" }}>
      <Masthead
        activeTab={activeTab}
        onSelectTab={setActiveTab}
        theme={theme}
        onToggleTheme={setTheme}
      />

      <main id="workspace-main" className="app-container flex-1 w-full py-6 pb-16">
        {activeTab === "sandbox" && (
          <SandboxView
            scenarios={scenarios}
            fromBackend={fromBackend}
            onRequestLiveRepair={handleRequestLiveRepair}
          />
        )}

        {activeTab === "live" && (
          <Suspense
            fallback={
              <div
                className="rounded-xl p-6 type-body"
                style={{
                  backgroundColor: "var(--bg-surface)",
                  border: "1px solid var(--border-hairline)",
                  color: "var(--text-muted)",
                }}
              >
                Loading live camera and 30-FPS MediaPipe module...
              </div>
            }
          >
            <LiveCaptureView pendingRepair={pendingLiveRepair} />
          </Suspense>
        )}

        {activeTab === "benchmark" && <BenchmarkView />}
      </main>
    </div>
  );
}
