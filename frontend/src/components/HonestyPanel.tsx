import { useState } from "react";
import { AlertCircle, ChevronDown, ChevronUp, Info } from "lucide-react";

export function HonestyPanel() {
  const [showFailureCase, setShowFailureCase] = useState(false);

  return (
    <section className="space-y-4">
      <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h3 className="text-lg font-bold text-slate-900">
              Honesty &amp; Limitations — Zero Overclaiming
            </h3>
            <p className="text-sm text-slate-600">
              Everyday speech-clarity aid for adults (18+). Strictly non-clinical — never gives
              medical or diagnostic advice.
            </p>
          </div>
          <button
            type="button"
            onClick={() => setShowFailureCase((v) => !v)}
            className="inline-flex items-center gap-2 rounded-xl border border-amber-300 bg-amber-50 px-4 py-2 text-sm font-bold text-amber-900 hover:bg-amber-100 cursor-pointer"
          >
            <AlertCircle className="h-4 w-4" />
            A case our system got wrong
            {showFailureCase ? <ChevronUp className="h-4 w-4" /> : <ChevronDown className="h-4 w-4" />}
          </button>
        </div>

        {showFailureCase && (
          <div className="mt-4 rounded-xl border border-amber-200 bg-amber-50/60 p-4 text-sm text-slate-800 space-y-2">
            <p className="font-bold text-amber-950">
              Intra-Viseme Limit Case: /p, b, m/ Homophenes (“pat” vs. “bat” vs. “mat”)
            </p>
            <p>
              All three consonants share an identical bilabial lip closure viseme at 30 FPS. Under
              heavy masking noise where voicing (/b/ vs /p/) and nasalization (/m/) are lost in
              audio, lip kinematics alone cannot separate them.
            </p>
            <p className="font-semibold text-teal-900">
              Why Say It My Way still stays safe: <code>gemini-decision-2</code> flags low
              confidence and surfaces all competing candidates + a 1-turn yes/no question instead of
              silently committing a wrong word.
            </p>
          </div>
        )}
      </div>

      <div className="rounded-2xl border border-slate-200 bg-slate-900 text-slate-100 p-5 text-sm space-y-2">
        <div className="flex items-center gap-2 font-bold text-teal-300">
          <Info className="h-4 w-4" />
          <span>100% Free-Tier Gemini Stack + Zero-Leakage Offline Eval</span>
        </div>
        <p className="text-slate-300">
          Runtime: <code>models/gemini-helium</code> (audio + 30-FPS lip fusion) ·{" "}
          <code>models/gemini-decision-2</code> (<code>noul</code> conflict &amp; negation gates) ·{" "}
          <code>models/gemini-live-1</code> (ephemeral WebRTC 1-turn repair) ·{" "}
          <code>models/gemini-3.8-flash-lite-tts</code> (confirmed-only voice with SynthID).
          Offline benchmarks (<code>TORGO</code> 8-speaker LOSO &amp; <code>CREMA-D</code>) are
          strictly isolated from runtime and never hosted.
        </p>
      </div>
    </section>
  );
}
