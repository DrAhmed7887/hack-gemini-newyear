import { useEffect, useRef, useState, type KeyboardEvent } from "react";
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

const THEME_OPTIONS: ThemeMode[] = ["daylight", "ink"];

export function Masthead({
  activeTab,
  onSelectTab,
  theme,
  onToggleTheme,
}: MastheadProps) {
  const [scrolled, setScrolled] = useState(false);
  const tabRefs = useRef<(HTMLButtonElement | null)[]>([]);
  const themeRefs = useRef<(HTMLButtonElement | null)[]>([]);

  useEffect(() => {
    const onScroll = () => {
      setScrolled(window.scrollY > 8);
    };
    onScroll();
    window.addEventListener("scroll", onScroll, { passive: true });
    return () => window.removeEventListener("scroll", onScroll);
  }, []);

  const handleTabKeyDown = (event: KeyboardEvent<HTMLButtonElement>, idx: number) => {
    let nextIdx: number | null = null;
    if (event.key === "ArrowRight") {
      nextIdx = (idx + 1) % NAV_TABS.length;
    } else if (event.key === "ArrowLeft") {
      nextIdx = (idx - 1 + NAV_TABS.length) % NAV_TABS.length;
    } else if (event.key === "Home") {
      nextIdx = 0;
    } else if (event.key === "End") {
      nextIdx = NAV_TABS.length - 1;
    }
    if (nextIdx !== null) {
      event.preventDefault();
      onSelectTab(NAV_TABS[nextIdx].id);
      tabRefs.current[nextIdx]?.focus();
    }
  };

  const handleThemeKeyDown = (event: KeyboardEvent<HTMLButtonElement>, idx: number) => {
    if (event.key === "ArrowRight" || event.key === "ArrowLeft") {
      event.preventDefault();
      const nextIdx = (idx + 1) % THEME_OPTIONS.length;
      onToggleTheme(THEME_OPTIONS[nextIdx]);
      themeRefs.current[nextIdx]?.focus();
    }
  };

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
      <div className="app-container flex flex-wrap items-center justify-between gap-3 py-2">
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
            {NAV_TABS.map((tab, idx) => {
              const isSelected = activeTab === tab.id;
              return (
                <button
                  key={tab.id}
                  ref={(el) => {
                    tabRefs.current[idx] = el;
                  }}
                  type="button"
                  role="tab"
                  id={`tab-${tab.id}`}
                  tabIndex={isSelected ? 0 : -1}
                  aria-selected={isSelected}
                  aria-controls={isSelected ? `panel-${tab.id}` : undefined}
                  onClick={() => onSelectTab(tab.id)}
                  onKeyDown={(e) => handleTabKeyDown(e, idx)}
                  className="segmented-option"
                >
                  {tab.label}
                </button>
              );
            })}
          </div>
        </nav>

        <div
          className="segmented-track shrink-0"
          role="radiogroup"
          aria-label="Color theme"
        >
          <button
            ref={(el) => {
              themeRefs.current[0] = el;
            }}
            type="button"
            role="radio"
            tabIndex={theme === "daylight" ? 0 : -1}
            aria-checked={theme === "daylight"}
            onClick={() => onToggleTheme("daylight")}
            onKeyDown={(e) => handleThemeKeyDown(e, 0)}
            className="segmented-option inline-flex items-center gap-1.5"
          >
            <Sun size={15} aria-hidden="true" />
            <span>Daylight</span>
          </button>
          <button
            ref={(el) => {
              themeRefs.current[1] = el;
            }}
            type="button"
            role="radio"
            tabIndex={theme === "ink" ? 0 : -1}
            aria-checked={theme === "ink"}
            onClick={() => onToggleTheme("ink")}
            onKeyDown={(e) => handleThemeKeyDown(e, 1)}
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
