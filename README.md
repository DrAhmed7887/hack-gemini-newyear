# Say It My Way (Audio + 30-FPS Lip-Movement Edition)

> **When weak or slurred speech makes AI guess wrong, Say It My Way fuses voice + 30-FPS lip movement, asks for confirmation, and voices only your words.**

Built for **Build the future with the Gemini API: New Year Virtual Hackathon** (Google DeepMind x Cerebral Valley) under **Focus Area 3: Communities and daily life — Accessibility**.

> **Non-Clinical Scope:** Say It My Way is an everyday speech-clarity and speaker-controlled communication repair aid for **adults (18+)** at home, work, or with a helper/caregiver. It provides **strictly zero clinical, diagnostic, or medical-advice claims**.

## Why It Exists

Audio-only speech recognition silently overwrites quiet or slurred speech with confident wrong guesses (e.g., turning `"Don't move my chair — my heel hurts"` into `"Move me"` or `"Water, not coffee"` into `"Coffee"`). Say It My Way works **cold with zero enrollment phrases**:

1. **Local 30-FPS Lip-Movement Kinematics (`@mediapipe/tasks-vision` `FaceLandmarker` WASM):** Tracks bilabial closures (`/p, b, m/`), lip rounding (`/w, u, o/`), jaw aperture, and head-shake/nod cues at 30–60 FPS in the browser — beating the 1-FPS Live API video cap.
2. **Calibrated Conflict & Negation Gate (`models/gemini-decision-2`):** Evaluates `lip_audio_conflict` and `negation_flip_risk` (`v1beta` Decisions API) to block silent overwrites before they happen.
3. **Multimodal Fusion (`models/gemini-helium`):** Fuses raw 2–4s speech audio with 30-FPS lip telemetry to surface 3 ranked candidate interpretations + 1 binary yes/no repair question.
4. **Speaker-Controlled Confirmation + Cryptographic Voice Gate (`models/gemini-3.8-flash-lite-tts`):** `/api/voice-confirmed` verifies a server-signed HMAC-SHA256 `confirmation_token` before calling Gemini TTS (preserving SynthID and labeling `"AI-voiced via Gemini"`). Unconfirmed words can never be voiced.
5. **1-Turn Live Repair (`models/gemini-live-1`):** Opt-in Click-2 `"None of these"` repair via ephemeral `auth_tokens` (`store=False`).

## Quickstart (Local)

### 1. Backend (FastAPI + `google-genai >= 3.11.0`)

```bash
uv venv .venv
source .venv/bin/activate
uv pip install -e .
cp .env.example .env  # Add your Free-Tier GEMINI_API_KEY (or leave blank for mock mode)
uvicorn backend.main:app --reload --port 8000
```

Run backend tests:
```bash
.venv/bin/pytest -v
```

### 2. Frontend (React 19 + Vite + Tailwind + MediaPipe)

```bash
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173`. Click-1 works immediately with zero login, zero paywall, and zero camera prompt. Click-2 enables opt-in camera + push-to-speak microphone with an explicit **Stop & Remove Tracks** control.

## Limitations & Disclosures

- **Intra-viseme homophenes (`/p, b, m/`):** Words like `"pat"`, `"bat"`, and `"mat"` share identical bilabial lip closure at 30 FPS. When audio voicing/nasality is masked by noise, Say It My Way surfaces competing candidates + a 1-turn yes/no question rather than guessing silently.
- **Offline Evaluation Separation:** Any offline benchmark scripts (`TORGO` / `CREMA-D`) are strictly isolated from the runtime app; zero raw `TORGO` audio/kinematics files are committed or hosted.
- **Open-Source & AI Tooling:** Built with `google-genai`, `@google/genai`, `@mediapipe/tasks-vision` (Apache-2.0), FastAPI, React 19, Vite, Tailwind CSS, and Google Antigravity. See [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).
