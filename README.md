# Say It My Way

> **One-line pitch (142 chars):** When weak or slurred speech makes AI guess wrong, Say It My Way fuses voice + lip movement, asks for confirmation, and voices only your words.

> **Research prototype.** Not a medical device. Not for emergency calls (112/911) or clinical decisions. Check the words on screen before you confirm.

**Live working app (zero login, incognito ready):** [https://drzayed-say-it-my-way.hf.space](https://drzayed-say-it-my-way.hf.space) · **Demo video (1:55, 1080p):** [https://youtu.be/Uu8VwyLRhbk](https://youtu.be/Uu8VwyLRhbk) · **Space repo:** [huggingface.co/spaces/DrZayed/say-it-my-way](https://huggingface.co/spaces/DrZayed/say-it-my-way)

`Say It My Way` is an everyday speech-clarity and speaker-controlled
communication repair workbench built for **Build the future with the Gemini
API: New Year Virtual Hackathon** ([event portal](https://cerebralvalley.ai/e/gemini-new-year-hackathon))
under **Focus Area 3: Communities and daily life (Accessibility)**.

Standard single-pass speech recognition such as `Whisper large-v3` and
off-the-shelf multimodal models exceed 51% word error rate (WER) on severe
atypical motor speech on the external `TORGO` corpus
([arXiv:2512.17474v2](https://arxiv.org/abs/2512.17474v2)) and commit silent,
meaning-reversing guesses when quiet airflow drops stop consonants or negation
words. `Say It My Way` pairs client-side **MediaPipe `FaceLandmarker` lip and
head kinematics (`25` to `60` FPS)** with a **zero-cost Free-Tier Gemini `v1beta` runtime**
that blocks unconfirmed guesses, surfaces three motor-accessible confirmation
cards alongside **"None of these: ask one yes or no question,"** and
cryptographically binds speech synthesis to a single-use speaker confirmation
token verified against server-issued candidates.

- **Click-1 zero-login sandbox:** Opens directly into a mute-safe side-by-side
  comparison stage with five real recorded audio-visual captures from `CREMA-D`
  (`ODbL v1.0`) and `GRID` (`CC BY 4.0`) (including **"A case our system got
  wrong,"** where the top-1 guess gets the last word wrong — `"please"` for
  `"soon"` — while separately noting that external lip shape alone cannot tell
  `/p/`, `/b/`, and `/m/` apart), real 6-frame privacy-cropped mouth-ROI
  strips, and a zero-hint **Run live Gemini API check** button.
- **Click-2 opt-in camera and mic:** Runs 25 to 60 FPS `FaceLandmarker` blendshapes
  locally in WebAssembly, requires explicit card focus before head-nod
  confirmation, and connects an audio-only stream to `gemini-live-1` over
  WebRTC using server-minted ephemeral `auth_tokens`. After a live voice repair
  turn, the speaker still picks and confirms a card on screen.
- **Cloud Run / Google AI Studio Starter Tier ready:** Ships as a non-root
  container (`Dockerfile` + `.dockerignore` + `HEALTHCHECK`) where FastAPI
  serves both `/api/*` and the compiled React 19 SPA (`--max-instances=1`,
  `TRUST_PROXY_HEADERS=1`, `CORS_ALLOWED_ORIGINS` set to the service URL, and
  `CONFIRMATION_HMAC_SECRET` set).

## How the Gemini API powers the runtime

*(Official submission Gemini API write-up: 242 words, within the 150 to 300
word limit.)*

`Say It My Way` runs end to end on the official Google GenAI SDKs
(`google-genai >= 3.11.0` in Python and `@google/genai >= 3.11.0` in TypeScript)
pinned to `api_version="v1beta"`, enforcing `store=False` on every
`interactions.create` call and ephemeral Live session config. Because continuous
Live API video streams at 1 FPS, browser WebAssembly runs
`@mediapipe/tasks-vision` `FaceLandmarker` locally at 25 to 60 FPS to capture
bilabial lip seals (`mouthClose`), lip rounding (`mouthPucker`), jaw aperture, a
privacy-cropped six-frame mouth-ROI strip (three keyframes on live webcam push),
and lateral head-shake negation cues.

First, `POST /api/analyze` sends the 16 kHz audio waveform, optional mouth-ROI
strip, and kinematic summary to `models/gemini-helium` (with Free-Tier `429` or
15s timeout fallback to `models/gemini-3.5-flash-lite` and
`models/gemini-4-hydrogen`) using JSON Schema structured output to produce three
ranked candidate phrases, a viseme rationale, a binary yes/no repair question,
and an `HMAC-SHA256` signed `candidate_set_token`, alongside a live audio-only
baseline via `models/gemini-transcribe-1`. Second, `models/gemini-decision-2`
scores `lip_audio_conflict` (`noul`), `negation_flip_risk` (`noul`), and
`routing_action` (`choice`) with zero output tokens. Third, when a speaker opens
**None of these** and clicks **Try live voice repair**, `POST /api/live-session`
verifies `candidate_set_token` and mints an ephemeral `auth_token` for
`models/gemini-live-1` audio-only WebRTC repair (`18-RPD` global / `5-RPD`
per-IP guard, `/api/repair-turn` fallback). Fourth, `POST /api/confirm` mints a
single-use `jti` token required by `POST /api/voice-confirmed` before calling
`models/gemini-3.8-flash-lite-tts` (fallback `gemini-3.8-flash-tts`) with
SynthID intact. Disclosures: `React 19`, `Vite`, `Tailwind`, `FastAPI`,
`@mediapipe/tasks-vision`, `CREMA-D` (ODbL v1.0), `GRID` (CC BY 4.0), `TORGO`
(Rudzicz et al., 2012), Google Antigravity, Playwright, FFmpeg, and
`gemini-3.8-flash-tts` narration (`THIRD_PARTY_NOTICES.md`).

## Architecture

![Say It My Way Runtime Pipeline](docs/workflow.svg)

```mermaid
flowchart LR
    U["Adult Speaker (18+)<br/>Push-to-Speak Consent"] --> C["Browser Capture<br/>16 kHz WAV + Camera"]
    C --> MP["MediaPipe FaceLandmarker<br/>(WASM, 25-60 FPS, Local)"]
    MP -->|"mouthClose, mouthPucker,<br/>headYaw + mouth-ROI strip"| BE["FastAPI Server<br/>(v1beta, store=False)"]
    C -->|"16 kHz Mono PCM"| BE
    BE --> H["gemini-helium<br/>(429 fallback: 3.5-flash-lite)<br/>3 Candidates + Signed Digest"]
    BE --> D["gemini-decision-2<br/>(200 RPM / 10k RPD, 0 out tok)<br/>Conflict & Negation Gate"]
    H --> UI["Confirmation Deck<br/>3 Cards + 'None of these'<br/>(Tap, Keys 1-3/0, Focused Nod)"]
    D --> UI
    UI -->|"Audio-Only Live Repair"| L["gemini-live-1<br/>WebRTC Ephemeral auth_token"]
    L --> UI
    UI -->|"Single-Use HMAC jti Token"| T["gemini-3.8-flash-lite-tts<br/>(SynthID Intact) + Original Audio"]
```

## Controlled 4-arm offline benchmarks (`eval/`)

We evaluate `Say It My Way` across two controlled 4-arm offline benchmarks with
strict out-of-fold (`OOF`) threshold selection, zero `TORGO` media committed
anywhere, and zero standalone `.wav` or `.mp4` files in Git (only five licensed,
noise-mixed `CREMA-D` ODbL v1.0 and `GRID` CC BY 4.0 base64 starter excerpts are
embedded for Click-1 replay). **Limitation:** Lip-movement fusion has not been
tested on people with dysarthria (Track-B evaluates actors from `CREMA-D` and
`GRID` under added noise; Track-A `TORGO` dysarthric speech is audio-only).

### Track-B primary real audio-visual benchmark (`CREMA-D` + `GRID`, `n=48`, 8 verified disjoint speakers)

Track-B (`eval/real_av_extractor.py` and `eval/run_track_b_av_ablation.py`)
evaluates `48` real RGB video utterances (`24` everyday sentences at `29.97` FPS
from `CREMA-D` actors `1001..1004`, Cao et al. 2014, `ODbL v1.0`, where the 4
disjoint actors speak the same 6 everyday sentences yielding `24/48` cross-fold
sentence overlap, plus `24` unique minimal-pair commands at `25` FPS from `GRID`
speakers `s2..s5`, Cooke et al. 2006, `CC BY 4.0`, Zenodo `3625687`) under
deterministic speech-band room noise (`+0.5 dB` SNR, `1750 Hz` roll-off) using
**8-fold Leave-One-Speaker-Out (`LOSO`) cross-validation (`0.0%` speaker
overlap)** with MediaPipe `FaceLandmarker` detecting faces across all `48/48`
video clips. `Arm B1` runs off-the-shelf zero-prompt `gemini-transcribe-1`,
while `Arm B2` (audio-only) and `Arm B3` (audio + 6-frame lower-face mouth-ROI
strip + 25-to-30-FPS MediaPipe kinematics) run on the **exact same**
`gemini-3.5-flash-lite` model, JSON schema, and shared domain prompt (containing
zero `CREMA-D` target words per `test_b2_and_b3_prompts_contain_zero_cremad_target_words`,
plus the standard 6-slot `GRID` command grammar shared identically across `B2`
and `B3` to isolate the paired visual contribution; the live production
`/api/analyze` prompt contains neither corpus vocabulary):

- **3-card recall vs Rank-1 WER trade-off:** `Recall@3` counts an exact
  normalized match or a bag-of-tokens near match (`F1 >= 0.90`, so `"I would
  like a new alarm."` passes for `"I would like a new alarm clock."`). Adding
  the 6-frame mouth strip and kinematics directionally lifts overall `Recall@3`
  from `14.6%` (`7/48`) to `20.8%` (`10/48`; not statistically significant,
  exact two-sided McNemar `p = 0.45`; exact normalized top-3 matches are `B1`
  `6/48`, `B2` `4/48`, `B3` `7/48`), with `GRID` minimal pairs rising from
  `4.2%` (`1/24`) to `20.8%` (`5/24`) — a gain that depends on giving the model
  the `GRID` grammar in the offline benchmark prompt — and inter-viseme
  contrasts from `15.0%` (`6/40`) to `20.0%` (`8/40`). On `CREMA-D` everyday
  sentences (`n=24`), plain transcription (`B1`) achieves Speaker-Macro WER
  `0.382`, compared with `0.535` for `B2` and `0.590` for `B3` (`Recall@3`
  shifts from `25.0%` `6/24` on `B2` to `20.8%` `5/24` on `B3`, overlapping 95%
  Wilson CIs at `n=48`); `B3`'s top guess was a `GRID`-style command on `10/24`
  everyday clips (`12/24` including `2` partial `GRID`-verb command frames, vs.
  `6/24` for `B2`), such as `"set blue at b zero again"` for `"Don't forget a
  jacket."`, likely driven by the shared `GRID` grammar in the offline prompt.
  Overall Rank-1 `Speaker-Macro WER` shifts from `0.4479` (`B2`) to `0.4861`
  (`B3`; `GRID` `0.3611 -> 0.3819`, and `0.3333 -> 0.3333` null delta on `n=8`
  `/b, p, m/` intra-viseme bilabial controls). Combined negation and stop-cue
  preservation (`don't` on `DFA`, `stop` on `WSI`) holds at `6/8` (`75.0%`,
  `[40.9%, 92.8%]`), but splitting the two cues shows `don't` preservation is
  `B1 3/4`, `B2 2/4`, `B3 2/4`, while `stop` (`WSI`) is `B1 3/4`, `B2 4/4`
  (3 with `"stop"`, 1 with `"not"`), `B3 4/4`.
- **Selective confirmation gate (`Arm B4`):** Because static keyframes broaden
  3-card candidate recall without eliminating Rank-1 errors (`93.8%` ungated
  `USOR`), `Arm B4` (`gemini-decision-2` pure 8-fold LOSO OOF gate) reduces
  `Unconfirmed Silent-Overwrite Rate` (`USOR`) from `87.5%` (`42/48` on `B1`)
  and `93.8%` (`45/48` on `B3`) down to **`4.2%` (`2/48`, 95% Wilson CI
  `[1.1%, 14.0%]`)** at `8.3%` (`4/48`) auto-accept coverage. Of the `4`
  auto-accepted clips, `2` were wrong (`50%`); the USOR drop comes from sending
  `44/48` clips to speaker confirmation, not from better recognition. Click-1
  starter captures package verbatim Track-B `Arm B3` candidates and `Arm B4`
  `gemini-decision-2` scores (with `[Editorial note]` captions) from five
  `+0.5 dB / 1750 Hz` clips via `eval/build_real_demo_assets.py`. Full details
  appear in `eval/results/track_b_av_report.md`.

| Track-B experimental arm (`n=48`, 8-fold LOSO, `0.0%` speaker overlap) | Speaker-macro WER | Exact top-1 | Recall@3 | Negation / stop preservation (`k/n`, 95% CI) | Auto-accept coverage | Unconfirmed silent-overwrite rate (`USOR`, 95% CI) | OOF ECE / Brier | Median `p50` latency |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Arm B1:** Audio-only ASR top-1 (`gemini-transcribe-1`, `0` visual frames) | `0.6042` | `12.5%` | `16.7%` | `0.750` (`6/8`, `[0.409, 0.928]`) | `1.000` (`48/48`) | `0.8750` (`42/48`, `[0.753, 0.941]`) | `—` | `3,291 ms` |
| **Arm B2:** Audio-only multimodal top-3 (`gemini-3.5-flash-lite`, `0` visual frames) | `0.4479` | `8.3%` | `14.6%` | `0.750` (`6/8`, `[0.409, 0.928]`) | `1.000` (`48/48`) | `0.9167` (`44/48`, `[0.805, 0.967]`) | `—` | `7,522 ms` |
| **Arm B3:** Audio + real 6-frame mouth-ROI strip + 25-30 FPS kinematics (`gemini-3.5-flash-lite`) | `0.4861` | `6.2%` | **`20.8%`** | `0.750` (`6/8`, `[0.409, 0.928]`) | `1.000` (`48/48`) | `0.9375` (`45/48`, `[0.832, 0.979]`) | `—` | `7,659 ms` |
| **Arm B4:** `Say It My Way` (`Arm B3` + `gemini-decision-2` 8-fold LOSO OOF gate) | `0.4861` | `6.2%` | **`20.8%`** | `0.750` (`6/8`, `[0.409, 0.928]`) | `0.083` (`4/48`) | **`0.0417` (`2/48`, `[0.011, 0.140]`)** | `0.4600` / `0.2466` | `8,779 ms` |

### Track-A supplementary dysarthric audio benchmark (`TORGO`, `n=24`)

Track-A (`eval/run_ablation.py`, `eval/results/ablation_report.md`) evaluates a
9-block severity-by-gender stratified slice of `TORGO` (Rudzicz et al., 2012;
`24` audio utterances: `18` dysarthria + `6` control at `0.0 dB` room and alarm
noise). Because the Hugging Face `abnerh/TORGO-database` mirror is audio-only
and omits raw `F01..M05` speaker IDs, Track-A isolates target-blind acoustic
selective abstention (`USOR` reduced from `0.6250` on `gemini-transcribe-1` to
`0.0833` at `16.7%` coverage), motivating our production rule
(`auto_voice_allowed = False`).

| Track-A experimental arm (`TORGO`, `n=24`) | Stratum-macro WER | Recall@3 | Negation preservation (`k/n`, 95% CI) | Auto-accept coverage | Unconfirmed silent-overwrite rate (`USOR`, 95% CI) | OOF ECE / Brier | Median `p50` latency |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Arm 1:** Audio-only ASR top-1 (`gemini-transcribe-1`) | `0.5149` | `0.3750` | `0.889` (`8/9`, `[0.565, 0.980]`) | `1.000` (`24/24`) | `0.6250` (`15/24`, `[0.427, 0.788]`) | `—` | `498 ms` |
| **Arm 2:** ASR top-1 to text-only repair (`gemini-helium`) | `0.4655` | `0.5417` | `0.889` (`8/9`, `[0.565, 0.980]`) | `1.000` (`24/24`) | `0.5417` (`13/24`, `[0.351, 0.721]`) | `—` | `3,352 ms` |
| **Arm 3:** Raw audio to multimodal top-3 (`gemini-3.5-flash-lite`) | `0.4502` | `0.5417` | `0.889` (`8/9`, `[0.565, 0.980]`) | `1.000` (`24/24`) | `0.5000` (`12/24`, `[0.314, 0.686]`) | `—` | `1,629 ms` |
| **Arm 4:** `Say It My Way` (`Arm 3` + acoustic cues + `gemini-decision-2` pure OOF gate) | `0.4502` | `0.5417` | `0.889` (`8/9`, `[0.565, 0.980]`) | `0.167` (`4/24`) | **`0.0833` (`2/24`, `[0.023, 0.259]`)** | `0.1875` / `0.2663` | `1,981 ms` |

## Run locally

Requires **Python 3.12**, **`uv`**, and **Node 22.13+** (Node 22.12+ for Vitest).
Follow these steps to clone the repository, build the frontend, run the FastAPI
server, and execute the verification suites:

1. Clone the repository, create a Python 3.12 virtual environment, and install
   dependencies:

   ```bash
   git clone https://github.com/DrAhmed7887/hack-gemini-newyear.git
   cd hack-gemini-newyear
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
   `http://127.0.0.1:8000` (if you copy `.env.example` to `.env`, pass
   `--env-file .env` to `uvicorn`, because the backend reads environment
   variables directly; on Hugging Face Spaces or any reverse-proxy deployment,
   set `TRUST_PROXY_HEADERS=1` so visitors do not share one per-IP rate limit):

   ```bash
   export GEMINI_API_KEY="<YOUR_AI_STUDIO_KEY>"
   export CONFIRMATION_HMAC_SECRET="$(python3 -c 'import secrets; print(secrets.token_hex(32))')"
   .venv/bin/uvicorn backend.app:app --host 127.0.0.1 --port 8000
   # Or, if using a local .env file copied from .env.example:
   # .venv/bin/uvicorn backend.app:app --env-file .env --host 127.0.0.1 --port 8000
   ```

4. Run the backend, offline evaluation, and frontend test suites:

   ```bash
   .venv/bin/pytest tests/backend tests/eval --ignore=tests/backend/test_live_gemini_integration.py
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
- **Privacy and provenance:** Every `interactions.create` call and ephemeral
  Live session config enforces `store=False`, browser landmarks run locally
  while short audio and optional mouth crops are processed by the Gemini API
  Free Tier on explicit submission, `Stop` stops and removes media tracks, and
  live TTS outputs preserve **SynthID** watermarks. This demo uses the Gemini
  free tier. Google may use submitted audio and images to improve its products.
  Do not submit confidential or patient information.
