# Product & Engineering Spec — `Say It My Way` (Audio + 30-FPS Lip-Movement Edition)

> **Planning document, superseded by [`README.md`](README.md).** Retained for historical design context; current benchmarks, models, setup steps, and safety disclosures live in `README.md`.

**Status:** G0 LOCKED (December 31, 2026 — superseded by `README.md`)  
**Event:** Build the future with the Gemini API: New Year Virtual Hackathon (Google DeepMind x Cerebral Valley)  
**Submission Portal:** https://cerebralvalley.ai/e/gemini-new-year-hackathon/hackathon/submit  
**Deadline:** **Mon Jan 11, 2027 08:59 CET / 07:59 UTC** (`Sun Jan 10 11:59 PM PT`) · **Internal submit-by:** **Sat Jan 9, 2027 21:00 CET**  
**Focus Area:** **③ Communities and daily life — Accessibility** *(everyday speech-clarity and speaker-controlled communication repair aid for adults 18+; **strictly zero clinical, diagnostic, or medical-advice claims**)*  
**Judging Weights:** **Technical execution `40%` · Potential impact `25%` · Innovation & wow `20%` · Presentation & demo `15%`**

---

## 1. Draft Official Submission Copy

- **One-line pitch (`<= 160 chars`, 149 chars):**
  > `When weak or slurred speech makes AI guess wrong, Say It My Way fuses voice + 30-FPS lip movement, asks for confirmation, and voices only your words.`
- **Target framing (compliant with `"no clinical medical or mental-health advice"`):**
  - Helps **adults (18+) with quiet, slurred, or atypical motor speech** communicate everyday needs clearly at **home, work, or with a helper/caregiver** — without pre-recording 500 enrollment phrases and without voice AI silently putting wrong words in their mouth.
  - Everyday demo pairs (non-diagnostic, zero medical advice): **`"Don't move my chair — my heel hurts"`** vs. **`"Move me — I'm hot"`**, **`"Water, not coffee"`**, **`"More pillows"`** vs. **`"No"`**.
- **Scientific motivation (`docs/research/05_*`):**
  - Published benchmarks show audio-only `Whisper` reaches **39.56% WER** cross-etiology on `TORGO` and **~45% to >50% WER** on severe `UASpeech`.
  - **30-FPS lip movement** resolves bilabial closure (`/p, b, m/`), labiodental (`/f, v/`), lip rounding (`/w, u, o/` vs. spread `/i, e/`), and head-shake negation cues lost in weak airflow.
  - Unlike Google *Project Relate* (`~500` enrollment phrases, Android-only), `Say It My Way` works **cold (zero enrollment)**.

---

## 2. System Architecture — **100% `$0.00` Free-Tier Gemini Stack**

Free-tier and paid-tier builds are judged **on the exact same footing**. The default runtime uses **100% Free-Tier verified models** (zero card charge), with `GEMINI_MODEL=gemini-4-neon` supported as an optional env override. Pin `api_version="v1beta"` everywhere for `Decisions`, `Live Interactions`, `TTS`, and `auth_tokens`.

```mermaid
flowchart LR
    U["Adult Speaker (18+)<br/>Push-to-Speak Consent"] --> C["Browser Capture<br/>WebAudio 16kHz + Camera"]
    C --> MP["MediaPipe FaceLandmarker<br/>(WASM, 30-60 FPS, Local)"]
    MP -->|"mouthClose, mouthPucker,<br/>jawOpen, headYaw + ROI clip"| BE["FastAPI Backend<br/>(Key stays server-side)"]
    C -->|"Raw 2-4s Audio"| BE
    BE --> H["gemini-helium (FREE)<br/>(opt override: gemini-4-neon)<br/>3 Ranked Candidates + 1 Yes/No"]
    BE --> D["gemini-decision-2 (FREE)<br/>200 RPM / 10k RPD, ~143ms<br/>negation_flip, lip_conflict"]
    H --> UI["High-Contrast Confirm UI<br/>3 Giant Cards + 'None of these'<br/>(Tap OR Head Nod/Shake)"]
    D --> UI
    UI -->|"Click-2 'None of these'"| L["gemini-live-1 (FREE, 20 RPD)<br/>WebRTC Ephemeral auth_token<br/>1-Turn Binary Yes/No Repair"]
    L --> UI
    UI -->|"Confirmed Token ONLY"| T["gemini-3.8-flash-lite-tts (FREE)<br/>(SynthID kept) + Play Original"]
```

### Runtime model quota plan (Free Tier — Dec 28, 2026 official guide)

| Role | Default Free-Tier Model | Official Free-Tier Cap | Quota-Safety Strategy |
| --- | --- | --- | --- |
| Raw audio + mouth clip + 30-FPS viseme fusion | **`models/gemini-helium`** *(env override: `gemini-4-neon`)* | Shared project pool | Cache Click-1 starter traces locally; debounce inputs; exponential backoff on `429/503` |
| Calibrated ambiguity & conflict gate | **`models/gemini-decision-2`** | **`200 RPM / 10,000 RPD`** (`~143ms`, 0 out tok) | Handles all real-time gating effortlessly at `$0.00` |
| Live 1-turn yes/no repair | **`models/gemini-live-1`** (**Stable**) | **`5 RPM / 20 RPD / 5 concurrent`** | Reserved **strictly for Click-2 `"Try Live Repair"`** — Click-1 never burns the `20 RPD` cap! |
| Confirmed-only voice output | **`models/gemini-3.8-flash-lite-tts`** (or `gemini-3.8-flash-tts`) | Free tier | Gated behind explicit confirmation token; SynthID watermark preserved; labeled `"AI-voiced via Gemini"` |

### Browser lip-movement design (beating the 1-FPS Live API cap)
- Continuous video inside `gemini-live-1` is capped at **1 FPS** — too slow for an `80–120 ms` bilabial seal.
- `@mediapipe/tasks-vision` **`FaceLandmarker` (WASM, Apache-2.0)** runs at **30–60 FPS locally** to draw a glowing lip-contour mesh + live aperture waveform, emit millisecond `mouthClose`/`mouthPucker`/`jawOpen`/`headYaw` cues, crop a tight `2–4s` mouth-ROI clip (explicit Stop **stops/removes the video track**), and add **head nod = confirm / head shake = reject**.

---

## 3. Click-1 15-Second Judge Sandbox (Mute-Safe Hero UX)

- **Zero login, zero paywall, zero API key, zero camera prompt on Click 1** — stays online through **January 18, 2027**.
- **Side-by-side "Silent Overwrite Caught" card (100% impact even muted):**
  - **Left (Audio-Only Baseline):** Consented minimal-pair clip under background noise -> audio-only transcript visibly locks in red **`"Move me"`** (`/m/` vs `/t/` ambiguity) or **`"Turn me"`**.
  - **Right (`Say It My Way` — Audio + 30-FPS Lip):** Animated lip mesh zooms onto the **`0.14s` bilabial seal (`/p, b, m/`)**, flashes `lip_audio_conflict` + `negation_flip_risk` from `gemini-decision-2`, blocks the silent overwrite, shows 3 giant confirmation cards + **`"None of these — ask 1 yes/no"`**, and voices/prints green *only* after confirmation.
- **Honesty toggle:** **`"A case our system got wrong"`** button (intra-viseme `/p, b, m/` limit case).
- **Click 2 (Opt-In Live Mode):** Push-to-speak mic + camera running real `MediaPipe FaceLandmarker` -> `gemini-helium` + `gemini-decision-2` + ephemeral `gemini-live-1` WebRTC repair.

---

## 4. Two-Track Zero-Leakage Evaluation Plan (`eval/` Only)

Full spec in `docs/research/06_deep_research_datasets_and_eval_design.md`:
- **Track A (offline academic evaluation only):** **`TORGO`** (`8` dysarthric CP/ALS speakers, 8-fold LOSO, `head-mounted` mic deduplicated + pure-Python AG500 `.pos` `UL`/`LL`/`LI` parser; cite *Rudzicz et al. 2012*). **Zero raw `.wav`/`.pos` files ever enter Git, public web, or demo video.**
- **Track B (public RGB AV + background-noise stress test):** **`CREMA-D`** (`ODbL v1.0 + DbCL v1.0`, `91` actors, demo-safe) + **`GRID`** (`CC BY 4.0`, word-aligned minimal pairs) + consented adult minimal-pair clips under deterministic SNR sweeps.
- **4 Arms:** (1) `Whisper large-v3-turbo` top-1 · (2) `Whisper text -> Gemini text repair` · (3) `Raw Audio -> gemini-helium` · (4) `Raw Audio + Lip Kinematics -> gemini-helium + gemini-decision-2`.
- **6 Metrics:** Speaker-Macro WER, `Recall@3`, Negation-Preservation Rate (`NPR`), Unconfirmed Silent-Overwrite Rate (`USOR`), out-of-fold `ECE`/Brier, and `p50`/`p95` latency.

---

## 5. Demo Video Script Budget (`95–110s` · HARD CAP `120s`)

Judges **stop watching at `2:00`** and expect the **working app within `0:20`**:
- `0:00 – 0:05`: One-sentence hook (*"AI shouldn't put wrong words in your mouth."*).
- **`0:05 – 0:30`:** **LIVE APP** Click-1 mute-safe replay — silent overwrite caught by `0.14s` bilabial lip seal + `gemini-decision-2` gate + confirmation tap -> `3.8-flash-lite-tts` speaks.
- `0:30 – 1:00`: Live camera + push-to-speak mic demo (`MediaPipe 30-FPS` mesh + head-shake `"None of these"` -> `gemini-live-1` 1-turn yes/no repair!).
- `1:00 – 1:25`: Architecture + honest 4-arm `TORGO` & `CREMA-D` numbers + `"A case our system got wrong"` + zero-enrollment contrast vs. 500-phrase personalized ASR.
- `1:25 – 1:45`: Clear limitations (non-clinical aid 18+, zero raw patient audio hosted) + live public URL & GitHub link. *(English voiceover + burned-in captions, `-16 LUFS`.)*

---

## 6. Six-Day Solo Build Schedule (Submit-By: Sat Jan 9, 2027 21:00 CET)

| Day | Date | Deliverable & Gate |
| --- | --- | --- |
| **Day 1** | **Thu Dec 31 – Fri Jan 1** | Optional fresh unbilled AI Studio Free-Tier key (Habit #2); smoke-test `gemini-helium`, `gemini-decision-2`, `gemini-live-1`, `gemini-3.8-flash-lite-tts`; download `TORGO` subset + `CREMA-D` sample; run 30-utterance 4-arm Day-1 ablation gate |
| **Day 2** | **Sat Jan 2** | Full `eval/` 4-arm LOSO benchmark + pure-Python AG500 `.pos` lip-aperture check -> freeze `eval/results/*.json` |
| **Day 3** | **Mon Jan 4** *(Sun Jan 3 family day!)* | FastAPI backend (`/api/analyze`, `/api/live-session`, cryptographically gated `/api/voice-confirmed`) + `pytest` invariants |
| **Day 4** | **Tue Jan 5** | React 19 + `MediaPipe FaceLandmarker` 30-FPS lip mesh + Click-1 mute-safe sandbox + head nod/shake controls |
| **Day 5** | **Wed Jan 6** | Record consented adult minimal-pair clips + wire live Click-2 `gemini-live-1` WebRTC repair + deploy public URL (must stay live through **Jan 18**) + attend Discord unblock session if helpful |
| **Day 6** | **Thu Jan 7 – Sat Jan 9** | `break-ui` + `a11y-debugging` + incognito QA + **`95–110s` real-capture demo video** + `150–300w` Gemini API write-up + secret/`TORGO` scan -> **Submit Sat Jan 9 by 21:00 CET** *(buffer before Mon Jan 11 08:59 CET)* |
