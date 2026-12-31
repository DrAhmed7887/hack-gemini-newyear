import { useState } from "react";
import { Click1Sandbox } from "./components/Click1Sandbox";
import { Click2Live } from "./components/Click2Live";
import { HonestyPanel } from "./components/HonestyPanel";

export default function App() {
  const [pendingRepairQuestion, setPendingRepairQuestion] = useState<string | null>(null);

  const handleRequestLiveRepair = (question: string) => {
    setPendingRepairQuestion(question);
    const el = document.getElementById("click2-live");
    el?.scrollIntoView({ behavior: "smooth" });
  };

  return (
    <div className="min-h-screen bg-[#F6F7F9] text-[#111827]">
      <header className="border-b border-slate-200 bg-white/90 backdrop-blur sticky top-0 z-20">
        <div className="mx-auto max-w-6xl px-4 py-3.5 flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-3">
            <div className="h-9 w-9 rounded-xl bg-teal-700 text-white font-display font-extrabold flex items-center justify-center text-sm">
              SM
            </div>
            <div>
              <span className="font-display font-extrabold text-lg tracking-tight text-slate-900">
                Say It My Way
              </span>
              <span className="ml-2.5 rounded-full bg-teal-50 border border-teal-200 px-2.5 py-0.5 text-xs font-bold text-teal-800">
                Audio + 30-FPS Lip
              </span>
            </div>
          </div>

          <div className="text-xs font-semibold text-slate-600">
            Accessibility · Adults 18+ · Zero Enrollment · Non-Clinical
          </div>
        </div>
      </header>

      <main className="mx-auto max-w-6xl px-4 py-7 space-y-8">
        <div className="space-y-2 max-w-3xl">
          <h1 className="font-display text-3xl sm:text-4xl font-extrabold tracking-tight text-slate-900 leading-[1.08]">
            AI shouldn&apos;t put wrong words in your mouth.
          </h1>
          <p className="text-base text-slate-600">
            When quiet or slurred speech makes audio-only AI guess wrong, Say It My Way fuses
            voice + 30-FPS lip movement, asks for confirmation, and voices only your words.
          </p>
        </div>

        <Click1Sandbox onRequestLiveRepair={handleRequestLiveRepair} />

        <div id="click2-live">
          <Click2Live pendingRepairQuestion={pendingRepairQuestion} />
        </div>

        <HonestyPanel />
      </main>
    </div>
  );
}
