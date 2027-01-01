# Say It My Way

> **One-line pitch (149 chars):** When weak or slurred speech makes AI guess wrong, Say It My Way fuses voice + 30-FPS lip movement, asks for confirmation, and voices only your words.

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
cryptographically binds speech synthesis to a single-use speaker confirmation
token verified against server-issued candidates.

- **Click-1 zero-login sandbox:** Opens directly into a mute-safe side-by-side
  comparison stage with five scripted illustrative scenarios (including an
  honest `/p, b, m/` intra-viseme limit case) and a one-click **Run live Gemini
  API check** button.
- **Click-2 opt-in camera and mic:** Runs 30-FPS `FaceLandmarker` blendshapes
  locally in WebAssembly, requires explicit card focus before head-nod
  confirmation, and connects an audio-only stream to `gemini-live-1` over
  WebRTC using server-minted ephemeral `auth_tokens`.
- **Cloud Run / Google AI Studio Starter Tier ready:** Ships as a non-root
  container (`Dockerfile` + `.dockerignore` + `HEALTHCHECK`) where FastAPI
  serves both `/api/*` and the compiled React 19 SPA (`--max-instances=1`,
  `TRUST_PROXY_HEADERS=1`, `CORS_ALLOWED_ORIGINS` set to the service URL, and
  `CONFIRMATION_HMAC_SECRET` set).

## How the Gemini API powers the runtime

*(Official submission Gemini API write-up: 230 words, within the 150 to 300
word limit.)*

`Say It My Way` runs end to end on the official Google GenAI SDKs
(`google-genai >= 3.11.0` in Python and `@google/genai >= 3.11.0` in TypeScript)
pinned to `api_version="v1beta"` with `store=False` on every API interaction.
Because continuous Live API video streams at 1 FPS, browser WebAssembly runs
`@mediapipe/tasks-vision` `FaceLandmarker` locally at 30 to 60 FPS to capture
bilabial lip seals (`mouthClose`), lip rounding (`mouthPucker`), jaw aperture, a
privacy-cropped three-frame mouth strip, and lateral head-shake negation cues.

First, `POST /api/analyze` sends the 16 kHz audio waveform, optional mouth-ROI
keyframes, and 30-FPS kinematic summary to `models/gemini-helium` (with
automatic Free-Tier `429` circuit-breaker fallback to
`models/gemini-3.5-flash-lite`) using JSON Schema structured output to produce
three ranked everyday candidate phrases, a viseme rationale, a binary yes/no
repair question, and an `HMAC-SHA256` signed `candidate_set_token`. Second,
`models/gemini-decision-2` scores `lip_audio_conflict` (`noul`),
`negation_flip_risk` (`noul`), and `routing_action` (`choice`) in one parallel
pass with zero output tokens. Third, when a speaker selects **None of these**,
`POST /api/live-session` verifies `candidate_set_token` and mints an
interaction-scoped ephemeral token (`auth_tokens/...`) for `models/gemini-live-1`
audio-only WebRTC 1-turn repair (`InteractionWebRTCTransport`), backed by a
20-RPD sliding-window guard and `/api/repair-turn` fallback. Fourth,
`POST /api/confirm` verifies membership in `candidate_set_token` and issues a
single-use `jti` token required by `POST /api/voice-confirmed` before calling
`models/gemini-3.8-flash-lite-tts`, streaming unmodified `audio/wav` bytes with
SynthID watermarks intact. Open-source packages (`React 19`, `Vite`, `FastAPI`,
`@mediapipe/tasks-vision`) and offline benchmark data (`TORGO`, Rudzicz et al.
2012; `CREMA-D`, ODbL v1.0) are disclosed in `THIRD_PARTY_NOTICES.md`.

## Architecture

```mermaid
flowchart LR
    U["Adult Speaker (18+)<br/>Push-to-Speak Consent"] --> C["Browser Capture<br/>16 kHz WAV + Camera"]
    C --> MP["MediaPipe FaceLandmarker<br/>(WASM, 30-60 FPS, Local)"]
    MP -->|"mouthClose, mouthPucker,<br/>headYaw + 3-frame ROI"| BE["FastAPI Server<br/>(v1beta, store=False)"]
    C -->|"16 kHz Mono PCM"| BE
    BE --> H["gemini-helium<br/>(429 fallback: 3.5-flash-lite)<br/>3 Candidates + Signed Digest"]
    BE --> D["gemini-decision-2<br/>(200 RPM / 10k RPD, 0 out tok)<br/>Conflict & Negation Gate"]
    H --> UI["Confirmation Deck<br/>3 Cards + 'None of these'<br/>(Tap, Keys 1-3/0, Focused Nod)"]
    D --> UI
    UI -->|"Audio-Only Live Repair"| L["gemini-live-1<br/>WebRTC Ephemeral auth_token"]
    L --> UI
    UI -->|"Single-Use HMAC jti Token"| T["gemini-3.8-flash-lite-tts<br/>(SynthID Intact) + Original Audio"]
```

## Target-blind 4-arm offline benchmark (`eval/`)

We evaluate `Say It My Way` offline on a 9-block severity-by-gender stratified
cross-validation slice of `TORGO` (Rudzicz et al., 2012, *Language Resources and
Evaluation*, 46(4), 523-541; `24` audio utterances: `18` dysarthria + `6`
control mixed deterministically with `0.0 dB` room and alarm noise). Because the
Hugging Face `abnerh/TORGO-database` mirror omits raw `F01..M05` speaker IDs and
Carstens AG500 `.pos` coil files, blocks are stratified across disjoint
`(speech_status, severity, gender)` groups (with the two severe-male offset
blocks disclosed as unverified speaker-disjoint), `eval/ag500_pos.py` is tested
standalone on binary unit fixtures, and Arm 4 evaluates target-blind acoustic
selective abstention using the exact production `DECISION_QUESTIONS` and pure
out-of-fold (`OOF`) threshold fitting (`test_arm4_prediction_and_gate_are_invariant_to_reference_text`).
Among Arm 4's `4` auto-accepted utterances (`16.7%` coverage), `2` had word
errors (`2/4 = 50.0%` accepted-set error rate vs `12/24 = 50.0%` ungated),
showing that on audio-only `TORGO` without visual lip video, the lower `USOR`
(`0.6250 -> 0.0833`) comes from conservative abstention (`83.3%` routed to
confirmation) and directly motivates our production rule (`auto_voice_allowed =
False`) requiring speaker confirmation on every utterance.
Zero `.wav` or `.pos` files are committed to Git. Full details appear in
`eval/results/ablation_report.md`.

| Experimental arm | Speaker-macro WER | Recall@3 | Negation preservation (`k/n`, 95% CI) | Auto-accept coverage | Unconfirmed silent-overwrite rate (`USOR`, 95% CI) | OOF ECE / Brier | Median `p50` latency |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Arm 1:** Audio-only ASR top-1 (`gemini-transcribe-1`) | `0.5149` | `0.3750` | `0.889` (`8/9`, `[0.565, 0.980]`) | `1.000` (`24/24`) | `0.6250` (`15/24`, `[0.427, 0.788]`) | `—` | `498 ms` |
| **Arm 2:** ASR top-1 to text-only repair (`gemini-helium`) | `0.4655` | `0.5417` | `0.889` (`8/9`, `[0.565, 0.980]`) | `1.000` (`24/24`) | `0.5417` (`13/24`, `[0.351, 0.721]`) | `—` | `3,352 ms` |
| **Arm 3:** Raw audio to multimodal top-3 (`gemini-3.5-flash-lite`) | `0.4502` | `0.5417` | `0.889` (`8/9`, `[0.565, 0.980]`) | `1.000` (`24/24`) | `0.5000` (`12/24`, `[0.314, 0.686]`) | `—` | `1,629 ms` |
| **Arm 4:** `Say It My Way` (`Arm 3` + acoustic cues + `gemini-decision-2` pure OOF gate) | `0.4502` | `0.5417` | `0.889` (`8/9`, `[0.565, 0.980]`) | `0.167` (`4/24`) | **`0.0833` (`2/24`, `[0.023, 0.259]`)** | `0.1875` / `0.2663` | `1,981 ms` |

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

3. Set `GEMINI_API_KEY` (from an unbilled Free-Tier Google AI Studio project)
   and `CONFIRMATION_HMAC_SECRET`, then start the unified full-stack server on
   `http://127.0.0.1:8000`:

   ```bash
   export GEMINI_API_KEY="<YOUR_AI_STUDIO_KEY>"
   export CONFIRMATION_HMAC_SECRET="$(python3 -c 'import secrets; print(secrets.token_hex(32))')"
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
- **Speaker agency by construction:** `POST /api/confirm` verifies membership in
  the server-signed `candidate_set_token`, and `POST /api/voice-confirmed`
  requires a single-use (`jti`), short-lived (`<= 300s`) `HMAC-SHA256` speaker
  confirmation token (`HTTP 403` otherwise).
- **Privacy and provenance:** Runtime Gemini API calls enforce `store=False`,
  browser landmarks run locally while short audio and optional mouth crops are
  processed by the Gemini API Free Tier on explicit submission, `Stop` stops and
  removes media tracks, and live TTS outputs preserve **SynthID** watermarks.
