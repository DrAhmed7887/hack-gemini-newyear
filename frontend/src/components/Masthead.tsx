import { useEffect, useState } from "react";
import { Moon, Sun } from "lucide-react";
import type { ThemeMode, WorkspaceTab } from "../types/api";

interface MastheadProps {
  activeTab: WorkspaceTab;
  onSelectTab: (tab: WorkspaceTab) => void;
  theme: ThemeMode;
  onToggleTheme: (theme: ThemeMode) => void;
}

const NAV_TABS: { id: WorkspaceTab; label: string }[] = [
  { id: "sandbox", label: "Sandbox replay" },
  { id: "live", label: "Live camera & mic" },
  { id: "benchmark", label: "Offline benchmark" },
];

export function Masthead({
  activeTab,
  onSelectTab,
  theme,
  onToggleTheme,
}: MastheadProps) {
  const [scrolled, setScrolled] = useState(false);

  useEffect(() => {
    const onScroll = () => {
      setScrolled(window.scrollY > 8);
    };
    onScroll();
    window.addEventListener("scroll", onScroll, { passive: true });
    return () => window.removeEventListener("scroll", onScroll);
  }, []);

  return (
    <header
      className="sticky top-0 z-30 ui-control"
      style={{
        minHeight: "60px",
        backgroundColor: scrolled ? "var(--bg-surface)" : "var(--bg-canvas)",
        borderBottom: scrolled
          ? "1px solid var(--border-hairline)"
          : "1px solid transparent",
      }}
    >
      <div className="app-container flex flex-wrap items-center justify-between gap-3 py-2.5">
        <a
          href="#workspace-main"
          className="wordmark no-underline flex items-center gap-2.5 shrink-0"
          aria-label="Say It My Way home"
        >
          <svg
            width="24"
            height="24"
            viewBox="0 0 24 24"
            fill="none"
            aria-hidden="true"
          >
            <rect
              x="1.5"
              y="1.5"
              width="21"
              height="21"
              rx="6"
              stroke="var(--accent-primary)"
              strokeWidth="2"
            />
            <path
              d="M5.5 12C8 8.7 16 8.7 18.5 12C16 15.3 8 15.3 5.5 12Z"
              stroke="var(--accent-primary)"
              strokeWidth="2"
              strokeLinecap="round"
              strokeLinejoin="round"
            />
            <circle cx="12" cy="12" r="1.8" fill="var(--accent-primary)" />
          </svg>
          <span>Say It My Way</span>
        </a>

        <nav aria-label="Workspace views" className="min-w-0 max-w-full">
          <div className="segmented-track" role="tablist" aria-label="Primary views">
            {NAV_TABS.map((tab) => (
              <button
                key={tab.id}
                type="button"
                role="tab"
                id={`tab-${tab.id}`}
                aria-selected={activeTab === tab.id}
                aria-controls={`panel-${tab.id}`}
                onClick={() => onSelectTab(tab.id)}
                className="segmented-option"
              >
                {tab.label}
              </button>
            ))}
          </div>
        </nav>

        <div
          className="segmented-track shrink-0"
          role="radiogroup"
          aria-label="Color theme"
        >
          <button
            type="button"
            role="radio"
            aria-checked={theme === "daylight"}
            onClick={() => onToggleTheme("daylight")}
            className="segmented-option inline-flex items-center gap-1.5"
          >
            <Sun size={15} aria-hidden="true" />
            <span>Daylight</span>
          </button>
          <button
            type="button"
            role="radio"
            aria-checked={theme === "ink"}
            onClick={() => onToggleTheme("ink")}
            className="segmented-option inline-flex items-center gap-1.5"
          >
            <Moon size={15} aria-hidden="true" />
            <span>Evening</span>
          </button>
        </div>
      </div>
    </header>
  );
}
