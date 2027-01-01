# Third-Party Notices & Disclosures

`Say It My Way` is original software created during the **Build the future with the Gemini API: New Year Virtual Hackathon** (December 31, 2026 – January 10, 2027). Per the official Submission Guide & Builder Guide, all runtime Gemini models, open-source libraries, offline evaluation tools, and benchmark datasets are disclosed transparently below.

## 1. Runtime Google Gemini API & First-Party SDKs (`100%` Free Tier Compatible)

- **`google-genai` (Python SDK `>= 3.11.0`) & `@google/genai` (TypeScript SDK `>= 3.11.0`)** — Apache License 2.0 (Google LLC). Pinned to `api_version="v1beta"` with `store=False`.
- **Runtime Gemini Models:**
  - `models/gemini-helium` — Multimodal raw audio + mouth-ROI keyframe + 30-FPS viseme kinematic candidate & binary repair question generation (optional environment override: `models/gemini-4-neon`).
  - `models/gemini-decision-2` — Calibrated `noul` and `choice` risk/conflict gating (`lip_audio_conflict`, `negation_flip_risk`, `routing_action`) with `0` output tokens.
  - `models/gemini-live-1` — Opt-in Click-2 interactive 1-turn WebRTC voice repair using server-minted interaction-scoped Ephemeral Auth Tokens (`auth_tokens/...`).
  - `models/gemini-3.8-flash-lite-tts` — Cryptographically speaker-confirmed speech synthesis with **SynthID** audio watermarking preserved unmodified.
- **`@mediapipe/tasks-vision` (`FaceLandmarker` WASM)** — Apache License 2.0 (Google LLC). Runs 100% client-side in the browser at 30–60 FPS to extract 478 3D face landmarks, 52 facial blendshapes, and rigid head-nod/head-shake pose cues.

## 2. Open-Source Web & Backend Packages

- **React 19** (`react`, `react-dom`) — MIT License
- **Vite** (`vite`, `@vitejs/plugin-react`) — MIT License
- **FastAPI** (`fastapi`), **Starlette** (`starlette`), **Pydantic v2** (`pydantic`), **Uvicorn** (`uvicorn`) — MIT / BSD-3-Clause Licenses
- **NumPy** (`numpy`) & **SciPy** (`scipy`) — BSD-3-Clause License
- **Pytest** (`pytest`, `pytest-asyncio`, `pytest-cov`) & **Vitest** (`vitest`) — MIT License

## 3. Offline Academic Evaluation Baseline & Datasets (`eval/` Only — Never in Runtime App)

- **Offline ASR Baseline (`eval/` only):** `faster-whisper` / `Whisper` (MIT License) is strictly isolated to offline academic benchmark scripts inside `eval/` and is never imported or invoked by the runtime web application.
- **`TORGO` Database (Offline Academic Evaluation Only):**
  - Rudzicz, F., Namasivayam, A. K., & Wolff, T. (2012). *The TORGO database of acoustic and articulatory speech from speakers with dysarthria.* Language Resources and Evaluation, 46(4), 523–541. University of Toronto & Holland Bloorview Kids Rehabilitation Hospital.
  - Used strictly offline for non-profit academic benchmarking with Leave-One-Speaker-Out evaluation. **Zero raw `.wav` or `.pos` files from `TORGO` are stored in Git, hosted on the live web application, or played in public demo videos.**
- **`CREMA-D` Dataset (Track-B Real Audio-Visual Benchmark & Privacy-Cropped Click-1 Starter Captures):**
  - Cao, H., Cooper, D. G., Keutmann, M. K., Gur, R. C., Nenkova, A., & Verma, R. (2014). *CREMA-D: Crowd-sourced Emotional Multimodal Actors Dataset.* IEEE Transactions on Affective Computing, 5(4), 377–390. Licensed under **Open Database License (`ODbL v1.0`)** and **Database Contents License (`DbCL v1.0`)**. Lower-face mouth-only ROI contact sheets (eyes and upper face excluded) and 16 kHz speech excerpts are attributed under `ODbL v1.0` / `DbCL v1.0`.
- **`GRID` Audio-Visual Corpus (Track-B Real Minimal-Pair Audio-Visual Benchmark & Privacy-Cropped Click-1 Starter Captures):**
  - Cooke, M., Barker, J., Cunningham, S., & Shao, X. (2006). *An audio-visual corpus for speech perception and automatic speech recognition.* The Journal of the Acoustical Society of America, 120(5), 2421–2424. Zenodo Record `3625687`. Licensed under **Creative Commons Attribution 4.0 International (`CC BY 4.0`)**. Lower-face mouth-only ROI contact sheets (eyes and upper face excluded) and 16 kHz speech excerpts are attributed under `CC BY 4.0`.

## 4. Development-Time Tooling Disclosure

Built and verified using **Google Antigravity 2.0** (`/swarm`), `gemini-api` CLI, and cross-family code review (`Claude Opus 5.5`). Zero non-Google AI APIs exist anywhere in the runtime application.
