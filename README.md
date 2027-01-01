# Say It My Way

> **One-line pitch (148 chars):** When weak or slurred speech makes AI guess wrong, Say It My Way fuses voice + 30-FPS lip movement, asks for confirmation, and voices only your words.

`Say It My Way` is an everyday speech-clarity and speaker-controlled
communication repair workbench built for **Build the future with the Gemini
API: New Year Virtual Hackathon** ([event portal](https://cerebralvalley.ai/e/gemini-new-year-hackathon))
under **Focus Area 3: Communities and daily life (Accessibility)**.

Standard single-pass speech recognition such as `Whisper large-v3` and
off-the-shelf multimodal models exceed 51% word error rate (WER) on severe
atypical motor speech on the external `TORGO` corpus
([arXiv:2512.17474v2](https://arxiv.org/abs/2512.17474v2)) and commit silent,
meaning-reversing guesses when quiet airflow drops stop consonants or negation
words. `Say It My Way` pairs client-side **30-FPS MediaPipe `FaceLandmarker`
lip and head kinematics** with a **zero-cost Free-Tier Gemini `v1beta` runtime**
that blocks unconfirmed guesses, surfaces three motor-accessible confirmation
cards alongside **"None of these: ask one yes or no question,"** and
cryptographically locks speech synthesis behind explicit speaker confirmation.

- **Click-1 zero-login sandbox:** Opens directly into a mute-safe side-by-side
  comparison stage with five interactive scenarios (including an honest
  `/p, b, m/` intra-viseme limit case) and a one-click **Run live Gemini API
  check** button.
- **Click-2 opt-in camera and mic:** Runs 30-FPS `FaceLandmarker` blendshapes
  locally in WebAssembly (`store=False`), supports hands-free head-nod
  confirmation and head-shake rejection, and connects to `gemini-live-1` over
  WebRTC using server-minted ephemeral `auth_tokens`.
- **Cloud Run / Google AI Studio Starter Tier ready:** Ships as a single
  container (`Dockerfile`) where FastAPI serves both `/api/*` and the compiled
  React 19 application with server-side API key isolation.

## How the Gemini API powers the runtime

*(Official submission Gemini API write-up: 248 words, within the 150 to 300
word limit.)*

`Say It My Way` runs end to end on the official Google GenAI SDKs
(`google-genai >= 3.11.0` in Python and `@google/genai >= 3.11.0` in TypeScript)
pinned to `api_version="v1beta"` with `store=False` on every user turn. Because
continuous Live API video streams at 1 FPS, browser WebAssembly runs
`@mediapipe/tasks-vision` `FaceLandmarker` locally at 30 to 60 FPS to capture
140 ms bilabial lip seals (`mouthClose`), lip rounding (`mouthPucker`), jaw
aperture, a privacy-cropped three-frame mouth strip, and lateral head-shake
negation cues.

First, `POST /api/analyze` sends the 16 kHz audio waveform, optional mouth-ROI
keyframes, and 30-FPS kinematic summary to `models/gemini-helium` (with
automatic Free-Tier `429` quota fallback to `models/gemini-3.5-flash-lite`)
using JSON Schema structured output to produce three ranked everyday candidate
phrases, a viseme rationale, and one binary yes/no repair question. Second,
`models/gemini-decision-2` scores `lip_audio_conflict` (`noul`),
`negation_flip_risk` (`noul`), and `routing_action` (`choice`) in one parallel
pass with zero output tokens. Third, when a speaker selects **None of these**,
`POST /api/live-session` mints an interaction-scoped ephemeral token
(`auth_tokens/...`) for `models/gemini-live-1` WebRTC 1-turn voice repair
(`InteractionWebRTCTransport`), backed by a 20-RPD sliding-window guard and
instant `/api/repair-turn` fallback. Fourth, `POST /api/voice-confirmed`
requires a server-signed `HMAC-SHA256` confirmation token before calling
`models/gemini-3.8-flash-lite-tts`, streaming unmodified `audio/wav` bytes so
SynthID watermarks remain intact. Open-source packages (`React 19`, `Vite`,
`FastAPI`, `@mediapipe/tasks-vision`) and offline-only academic benchmark data
(`TORGO`, Rudzicz et al. 2012; `CREMA-D`, ODbL v1.0) are disclosed in
`THIRD_PARTY_NOTICES.md`.

## Architecture

```mermaid
flowchart LR
    U["Adult Speaker (18+)<br/>Push-to-Speak Consent"] --> C["Browser Capture<br/>16 kHz WAV + Camera"]
    C --> MP["MediaPipe FaceLandmarker<br/>(WASM, 30-60 FPS, Local)"]
    MP -->|"mouthClose, mouthPucker,<br/>headYaw + 3-frame ROI"| BE["FastAPI Server<br/>(v1beta, store=False)"]
    C -->|"16 kHz Mono PCM"| BE
    BE --> H["gemini-helium<br/>(429 fallback: 3.5-flash-lite)<br/>3 Candidates + 1 Yes/No"]
    BE --> D["gemini-decision-2<br/>(200 RPM / 10k RPD, 0 out tok)<br/>Conflict & Negation Gate"]
    H --> UI["Confirmation Deck<br/>3 Cards + 'None of these'<br/>(Tap, Keys 1-3/0, Nod/Shake)"]
    D --> UI
    UI -->|"Click-2 Live Repair"| L["gemini-live-1<br/>WebRTC Ephemeral auth_token"]
    L --> UI
    UI -->|"HMAC-SHA256 Token ONLY"| T["gemini-3.8-flash-lite-tts<br/>(SynthID Intact) + Original Audio"]
```

## Zero-leakage 4-arm offline benchmark (`eval/`)

We evaluate `Say It My Way` offline on a held-out 9-fold Leave-One-Speaker-Out
(`0.0%` speaker overlap, microphone-deduplicated) slice of `TORGO` (Rudzicz et
al., 2012, *Language Resources and Evaluation*, 46(4), 523-541; `24` utterances
across `9` dysarthric and control speaker strata mixed deterministically with
`0.0 dB` room and alarm background noise). Zero raw `.wav` or `.pos` files are
committed to Git or served by the web application. Full methodology and
per-utterance intra-viseme (`/p, b, m/`) limit cases appear in
`eval/results/ablation_report.md`.

| Experimental arm | Speaker-macro WER | Recall@3 | Negation preservation (`k/n`, 95% Wilson CI) | Unconfirmed silent-overwrite rate (`USOR`) | Out-of-fold ECE / Brier | Median `p50` latency |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Arm 1:** Audio-only ASR top-1 (`gemini-transcribe-1`) | `0.5149` | `0.3750` | `0.889` (`8/9`, `[0.565, 0.980]`) | `0.6250` | `—` | `498 ms` |
| **Arm 2:** ASR top-1 to text-only repair (`gemini-helium`) | `0.4655` | `0.5417` | `0.889` (`8/9`, `[0.565, 0.980]`) | `0.5417` | `—` | `3,352 ms` |
| **Arm 3:** Raw audio to multimodal top-3 (`gemini-3.5-flash-lite`) | `0.4502` | `0.5417` | `0.889` (`8/9`, `[0.565, 0.980]`) | `0.5000` | `—` | `1,629 ms` |
| **Arm 4:** `Say It My Way` (Audio + lip kinematics + `gemini-decision-2` OOF gate) | `0.5190` | `0.4167` | `0.778` (`7/9`, `[0.453, 0.937]`) | **`0.0417` (15x lower)** | `0.2936` / `0.2793` | `1,523 ms` |

## Run locally

Follow these steps to build the frontend, run the FastAPI server, and execute
the verification suites:

1. Create a Python 3.12 virtual environment and install dependencies:

   ```bash
   uv venv --python 3.12 .venv
   uv pip install --python .venv/bin/python -e ".[dev]"
   ```

2. Build the React 19 + Vite frontend bundle:

   ```bash
   cd frontend
   npm install
   npm run build
   cd ..
   ```

3. Set `GEMINI_API_KEY` from an unbilled Free-Tier Google AI Studio project and
   start the unified full-stack server on `http://127.0.0.1:8000`:

   ```bash
   export GEMINI_API_KEY="<YOUR_AI_STUDIO_KEY>"
   .venv/bin/uvicorn backend.app:app --host 127.0.0.1 --port 8000
   ```

4. Run the backend, offline evaluation, and frontend test suites:

   ```bash
   .venv/bin/pytest tests/backend tests/eval -k "not live"
   cd frontend && npm test -- --run
   ```

## Scope and safety boundaries

- **Everyday communication aid (adults 18+):** Designed for everyday home,
  workplace, and helper conversations. It isn't a medical device and provides
  zero clinical diagnosis, disease grading, or medical advice.
- **Not for emergency services:** Never rely on `Say It My Way` for emergency
  calls (`112` or `911`) or urgent clinical decisions.
- **Speaker agency by construction:** `POST /api/voice-confirmed` rejects any
  request lacking a fresh (`<= 300s`) `HMAC-SHA256` speaker confirmation token
  with `HTTP 403`.
- **Privacy and provenance:** All runtime Gemini calls enforce `store=False`,
  explicit `Stop` terminates and removes browser media tracks (`track.stop()`),
  and TTS outputs preserve **SynthID** watermarks unmodified.
