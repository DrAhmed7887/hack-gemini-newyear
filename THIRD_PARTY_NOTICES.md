# Third-Party Notices & Disclosures

`Say It My Way` is original software created during **Build the future with the Gemini API: New Year Virtual Hackathon** (December 31, 2026 to January 10, 2027). Per the official Submission Guide and Builder Guide, all runtime Gemini models, open-source packages, benchmark datasets, and development-time tools are disclosed transparently below.

## 1. Runtime Google Gemini API & First-Party SDKs (`100%` Free Tier)

- **`google-genai` (Python SDK `>= 3.11.0`) & `@google/genai` (TypeScript SDK `>= 3.11.0`)** - Apache License 2.0 (Google LLC). Pinned to `api_version="v1beta"`, with `store=False` enforced on every `interactions.create` call and locked inside every ephemeral Live API session configuration.
- **Runtime Gemini Models:**
  - `models/gemini-helium` - Primary multimodal audio + 6-frame mouth-ROI strip + 25-to-60-FPS kinematic candidate and binary repair question generator, with automatic Free-Tier `429`/timeout fallback to `models/gemini-3.5-flash-lite` and `models/gemini-4-hydrogen`.
  - `models/gemini-transcribe-1` - Live zero-prompt audio-only baseline transcription when `include_audio_baseline=True`, and offline `Arm 1` / `Arm B1` ASR baseline.
  - `models/gemini-decision-2` - Stateless zero-output-token `noul` and `choice` risk gate (`lip_audio_conflict`, `negation_flip_risk`, `routing_action`).
  - `models/gemini-live-1` - Opt-in Click-2 interactive 1-turn WebRTC voice repair (`InteractionWebRTCTransport`) using server-minted interaction-scoped Ephemeral Auth Tokens (`auth_tokens/...`), guarded by an `18-RPD` global (`5-RPD` per-IP) quota protector and `/api/repair-turn` fallback.
  - `models/gemini-3.8-flash-lite-tts` (with Free-Tier fallback `models/gemini-3.8-flash-tts`) - Cryptographically speaker-confirmed speech synthesis gated by a single-use `HMAC-SHA256` `jti` token, preserving **SynthID** audio watermarks unmodified.
- **`@mediapipe/tasks-vision` (`FaceLandmarker` WASM)** - Apache License 2.0 (Google LLC). Runs client-side in WebAssembly at 25 to 60 FPS to extract 478 3D face landmarks, 52 facial blendshapes, inner-vermilion lip closure ratios, and rigid head-nod/head-shake pose cues.

## 2. Open-Source Web, Backend & Evaluation Packages

- **React 19** (`react`, `react-dom`), **Vite** (`vite`, `@vitejs/plugin-react`), **Tailwind CSS** (`tailwindcss`), **Lucide React** (`lucide-react`) - MIT / ISC Licenses
- **FastAPI** (`fastapi`), **Starlette** (`starlette`), **Pydantic v2** (`pydantic`), **Uvicorn** (`uvicorn`), **HTTPX** (`httpx`), **Keyring** (`keyring`) - MIT / BSD-3-Clause Licenses
- **NumPy** (`numpy`), **OpenCV** (`opencv-python-headless`, Apache-2.0, offline `eval/` frame extraction), **Pillow** (`pillow`, MIT-CMU, offline `eval/` contact-sheet assembly) - BSD / Apache-2.0 / MIT-CMU Licenses
- **Pytest** (`pytest`, `pytest-asyncio`, `pytest-cov`) & **Vitest** (`vitest`, `@testing-library/react`, `jsdom`) - MIT License

## 3. Offline Evaluation Datasets (`eval/`) & Licensed Starter Excerpts

- **`TORGO` Database (Offline Academic Evaluation Only):**
  - Rudzicz, F., Namasivayam, A. K., & Wolff, T. (2012). *The TORGO database of acoustic and articulatory speech from speakers with dysarthria.* Language Resources and Evaluation, 46(4), 523-541. University of Toronto & Holland Bloorview Kids Rehabilitation Hospital.
  - Used strictly offline for non-profit academic benchmarking (`eval/`). **Zero `TORGO` audio, video, or `.pos` articulography files (neither standalone nor base64-encoded) are stored in Git, served by the web application, or played in demo videos.**
- **`CREMA-D` Dataset (Track-B Real Audio-Visual Benchmark & Click-1 Starter Excerpts):**
  - Cao, H., Cooper, D. G., Keutmann, M. K., Gur, R. C., Nenkova, A., & Verma, R. (2014). *CREMA-D: Crowd-sourced Emotional Multimodal Actors Dataset.* IEEE Transactions on Affective Computing, 5(4), 377-390. Licensed under **Open Database License (`ODbL v1.0`)** and **Database Contents License (`DbCL v1.0`)**. Lower-face mouth-only ROI contact sheets (cropped below nose tip) and noise-mixed 16 kHz speech excerpts for two starter scenarios are embedded as base64 JSON fixtures with attribution under `ODbL v1.0` / `DbCL v1.0`.
- **`GRID` Audio-Visual Corpus (Track-B Minimal-Pair Benchmark & Click-1 Starter Excerpts):**
  - Cooke, M., Barker, J., Cunningham, S., & Shao, X. (2006). *An audio-visual corpus for speech perception and automatic speech recognition.* The Journal of the Acoustical Society of America, 120(5), 2421-2424. Zenodo Record `3625687`. Licensed under **Creative Commons Attribution 4.0 International (`CC BY 4.0`)**. Lower-face mouth-only ROI contact sheets and noise-mixed 16 kHz speech excerpts for three starter scenarios are embedded as base64 JSON fixtures with attribution under `CC BY 4.0`.

## 4. Development-Time Tooling Disclosure

Built, recorded, and audited using **Google Antigravity** (`/swarm`), `gemini-api` CLI, **Playwright**, **FFmpeg**, `models/gemini-3.8-flash-tts` (demo video voiceover narration), and cross-family adversarial code/claims audits (**Claude Opus 5.5** and **Meta Muse Wonder 1.0**). Zero non-Google AI APIs exist anywhere in the runtime application.
