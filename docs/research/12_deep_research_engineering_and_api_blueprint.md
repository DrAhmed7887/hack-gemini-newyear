# 12 · Deep Research Synthesis — Engineering, Multimodal Science & Gemini `v1beta` Blueprint

**Project:** `Say It My Way` (Audio + 30-FPS Lip-Movement Edition)  
**Date:** January 1, 2027  
**Pipeline Provenance:** Executed via 6-stage `cc-research` (`Tavily` + `Perplexity Sonar` + `Firecrawl` + `Monid` + `Web of Science Starter v2` + `OpenAlex` + `EuropePMC` + `Crossref/Unpaywall doi-check`), PubMed E-utilities, arXiv API, and official Google AI Studio `v1beta` SDK documentation (`google-genai >= 3.11.0`, `@google/genai >= 3.11.0`).

**Top-line summary (2 sentences):** Standard audio-only speech recognition and off-the-shelf multimodal LLMs exceed **51% word error rate (WER)** on severe dysarthric speech (`arXiv:2512.17474v2`) and silently commit meaning-reversing guesses when weak airflow destroys stop consonants or negation cues. Combining client-side **30–60 FPS MediaPipe `FaceLandmarker` labial/head kinematics** with **`gemini-helium` multimodal candidate generation**, **`gemini-decision-2` calibrated abstention (`0` output tokens)**, **`gemini-live-1` ephemeral-token WebRTC 1-turn binary repair**, and **cryptographically speaker-confirmed `gemini-3.8-flash-lite-tts` voicing** is designed to prevent unconfirmed silent overwrites on a 100% `$0.00` Free-Tier runtime stack.

---

## 1. Newly Resolved Primary-Source Gaps (Closing Dossiers `05` & `06`)

| Gap ID | Previously Open Item | Verified Primary-Source Resolution (Jan 1, 2027) |
| --- | --- | --- |
| **G1** | SPEACS trial PMID reconciliation | **Happ et al. (2014)**, *Heart & Lung*, 43(2):89–98 — **`PMID: 24495519`**, **`PMCID: PMC4053558`** ([DOI: 10.1016/j.hrtlng.2013.11.010](https://doi.org/10.1016/j.hrtlng.2013.11.010), Green OA PDF verified). |
| **G2** | Exact 2025 arXiv IDs & commercial MLLM dysarthria baselines | 1. **`arXiv:2512.17474v2`** (Dec 19, 2025, *Benchmarking Commercial Speech Recognition and Multimodal Large Language Models on Dysarthric Speech*): Benchmarked 8 commercial systems on `TORGO` (`AssemblyAI`, `Whisper large-v3`, `Deepgram Nova-3`, `Nova-3 Medical`, `GPT-4o`, `GPT-4o Mini`, `Gemini 2.5 Pro`, `Gemini 2.5 Flash`). Mild dysarthria achieved `~1–2%` WER, whereas **severe dysarthria exceeded `51%` WER across every single system**, with **no default MLLM advantage over conventional audio ASR** (`GPT-4o` `60.1% -> 52.9%` with verbatim prompting).<br/>2. **`arXiv:2501.14994v1`** (Jan 25, 2025, *Robust Cross-Etiology and Speaker-Independent Dysarthric Speech Recognition*): `Whisper` speaker-independent `10.71%` WER (`6.99%` CER) on `SAP-1005` (PD) vs. **`39.56%` WER (`25.08%` CER)** cross-etiology on `TORGO` (CP/ALS).<br/>3. **`arXiv:2411.00980v2`** (*Enhancing AAC Software for Dysarthric Speakers in e-Health Settings: An Evaluation Using TORGO*): Demonstrates that **`TORGO` prompt-overlap** across speakers artificially inflates scores unless prompts remain zero-shot and speaker splits are strictly disjoint. |
| **G3** | Cerebral palsy dysarthria literature anchor | **Mei et al. (2020)**, *Developmental Medicine & Child Neurology* ([DOI: 10.1111/dmcn.14592](https://doi.org/10.1111/dmcn.14592), cited: 97) & **Parkes et al. (2010)** population register studies confirm high motor-speech involvement across CP subtypes. |
| **G4** | Audio-visual dysarthria & silent-speech anchors (`10_*`) | **Bear & Harvey (2017)**, *Speech Communication* ([DOI: 10.1016/j.specom.2017.07.001](https://doi.org/10.1016/j.specom.2017.07.001)): Quantifies phoneme-to-viseme homophony (`/p, b, m/` share one bilabial viseme and require residual voicing/context or explicit speaker confirmation). **Salama et al. / IEEE TNSRE (2021)** *Speech Vision* ([DOI: 10.1109/tnsre.2021.3076778](https://doi.org/10.1109/tnsre.2021.3076778), OA) & **Gonzalez-Lopez et al. (2020)** *Silent Speech Interfaces* ([DOI: 10.1109/access.2020.3026579](https://doi.org/10.1109/access.2020.3026579), OA). |
| **G5** | Calibrated abstention in dysarthric ASR (`11_*`) | Existing open-source work (`panavinsingh/calibrated-dysarthric-asr`, Tavily/Firecrawl Stage 1C) is character-CTC research code explicitly marked *"empirically unvalidated"* with zero visual lip kinematics and zero interactive repair. `Say It My Way` delivers an end-to-end, empirically benchmarked multimodal selective-prediction + confirmation-repair loop. |

---

## 2. Client-Side 30–60 FPS Lip & Head Kinematics (`@mediapipe/tasks-vision`)

Because continuous video inside `gemini-live-1` is capped at **1 FPS** (`1000 ms/frame`), 1-FPS streaming misses `80–160 ms` bilabial closures (`/p, b, m/`). Running MediaPipe `FaceLandmarker` locally in browser WebAssembly (`30–60 FPS`, `16.7–33.3 ms/frame`) extracts deterministic articulatory telemetry before any API call:

1. **478 3D Landmarks (normalized `[0, 1]`):**
   - Upper/lower inner lip vermilion aperture: landmarks `13` (upper inner lip) and `14` (lower inner lip), normalized by inter-canthal eye width (`33` to `263`) for distance invariance.
   - Horizontal mouth width / spread: landmarks `78` (left inner corner) to `308` (right inner corner).
   - Outer lip contour polygon (`61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 375, 321, 405, 314, 17, 84, 181, 91, 146`) for rendering the crisp real-time lip mesh overlay and cropping a tight privacy-preserving mouth ROI keyframe strip (`224x112` JPEG frames at onset, peak closure, and release).
2. **52 ARKit-Compatible Blendshapes (`[0.0, 1.0]`):**
   - **Bilabial seal (`/p, b, m/`):** `mouthClose` spike (`>= 0.28`) paired with transient dip in normalized `13–14` vertical aperture lasting `60–220 ms` (2–7 frames at 30 FPS).
   - **Labial rounding (`/w, u, o/`):** `mouthPucker` (`>= 0.30`) + `mouthFunnel` (`>= 0.22`) exceeding horizontal spread (`mouthSmileLeft + mouthSmileRight`).
   - **Unrounded spread (`/i, e/`):** elevated `mouthStretchLeft/Right` or horizontal width ratio with low `mouthPucker`.
   - **Open jaw vowel / alveolar onset (`/a, t, d, n/`):** `jawOpen` (`>= 0.25`) without a preceding `mouthClose` seal.
3. **Speaker-Controlled Head-Gesture Confirmation (Hands-Free Accessibility):**
   - Derived from `facialTransformationMatrixes` (4x4 rigid pose) or nose-tip (`1`) displacement relative to cheek anchors (`234`, `454`):
   - **Head Shake (`Reject / "None of these"`):** `>= 2` sign reversals in lateral yaw velocity exceeding `12 deg` peak-to-peak within `900 ms` -> highlights `"None of these"` with a visible `600 ms` dwell ring (cancellable) and triggers 1-turn yes/no repair, **plus** feeds `head_shake_detected: true` into `gemini-decision-2` as an explicit negation cue!
   - **Head Nod (`Confirm focused candidate`):** `>= 2` vertical pitch oscillations exceeding `10 deg` without yaw shake -> fills confirmation dwell ring on the focused candidate card.

---

## 3. Verified Gemini `v1beta` Runtime Contracts (`100%` Free Tier · `$0.00`)

All server and browser clients **must** pin `api_version="v1beta"` / `apiVersion: "v1beta"`. Standard `GEMINI_API_KEY` stays strictly on the FastAPI server (loaded from environment or macOS Keychain fallback in dev; **never** exposed in `VITE_*` or client bundles).

### 3.1 Multimodal Candidate & Repair Question Generation (`models/gemini-helium`)
- **SDK call (`google-genai >= 3.11.0`):**
  ```python
  client = genai.Client(api_key=api_key, http_options={"api_version": "v1beta"})
  interaction = client.interactions.create(
      model=os.getenv("GEMINI_MODEL", "gemini-helium"),  # optional paid override: gemini-4-neon
      store=False,
      system_instruction=SYSTEM_PROMPT_NON_CLINICAL_REPAIR,
      input=[
          {"type": "audio", "data": wav_b64, "mime_type": "audio/wav"},
          # Optional 3-frame mouth-ROI strip (onset / seal / release) as image/jpeg
          {"type": "image", "data": mouth_strip_jpeg_b64, "mime_type": "image/jpeg"},
          {"type": "text", "text": json.dumps(kinematic_summary)},
      ],
      response_format={
          "type": "text",
          "mime_type": "application/json",
          "schema": RepairCandidatesResponse.model_json_schema(),
      },
  )
  ```
- **Output invariant:** Returns `3` distinct everyday candidate interpretations (`rank 1..3`, preserving any detected negation/polarity alternatives when ambiguous), `viseme_rationale` explaining how lip kinematics agreed or conflicted with acoustics, and `binary_repair_question` (a single concrete yes/no question for `"None of these"`). Zero clinical advice or diagnostic labels.

### 3.2 Calibrated Risk & Conflict Gate (`models/gemini-decision-2`)
- **Quota:** **`200 RPM / 10,000 RPD` FREE**, `0` output tokens, `~140–250 ms` parallel scoring.
- **SDK call (`POST /v1beta/decisions`):**
  ```python
  decision = client.decisions.create(
      model="gemini-decision-2",
      input=[
          {"type": "audio", "data": wav_b64, "mime_type": "audio/wav"},
          {"type": "text", "text": json.dumps({
              "top_candidates": [c.text for c in candidates],
              "lip_kinematics": kinematic_summary,
          })},
      ],
      questions={
          "lip_audio_conflict": {
              "type": "noul",
              "instructions": "Do the 30-FPS lip kinematics (bilabial seal count, rounding, or jaw aperture) conflict with what an audio-only transcript of the top candidate would imply?",
              "criteria": {
                  "true_description": "Lip movement shows a bilabial seal, rounding, or silent mouthing that differs from the naive acoustic guess, or acoustics are degraded/ambiguous.",
                  "false_description": "Audio is clear and matches the observed lip kinematics unambiguously.",
              },
          },
          "negation_flip_risk": {
              "type": "noul",
              "instructions": "Is there any plausible risk that the speaker intended a negative, refusal, or 'do not' request (via audio 'no/not/don't/stop' or head-shake yaw) that could be inverted into an affirmative action?",
              "criteria": {
                  "true_description": "Candidate set spans opposite polarities, audio has weak nasal/alveolar negation cues, or head_shake_detected is true.",
                  "false_description": "No negation cue in audio, candidates, or head motion.",
              },
          },
          "routing_action": {
              "type": "choice",
              "instructions": "Select the safest speaker-agency action before voicing.",
              "criteria": {
                  "confirm_3_cards": "Default safe mode: show 3 candidates + None of these and wait for speaker confirmation.",
                  "highlight_negation_guard": "Negation flip risk is present: flag polarity alert prominently and require explicit speaker confirmation.",
                  "binary_yes_no_first": "Severe ambiguity across candidates: lead directly with the 1-turn binary yes/no repair question.",
              },
          },
      },
  )
  ```
- **Calibration note:** `noul` spans `[0, 1]` on `gemini-decision-2` (never clamp to `[0.01, 0.99]`). Keep the exact 3-question batch shape identical across offline `eval/` calibration and production `/api/analyze` per the official `#calibration-migration` rule.

### 3.3 Ephemeral-Token Live 1-Turn Binary Repair (`models/gemini-live-1`)
- **Quota conservation:** `gemini-live-1` Free Tier allows **`5 RPM / 20 RPD / 5 concurrent`**. Click-1 Sandbox **never** calls `gemini-live-1`; only explicit Click-2 `"Start Live Yes/No Repair"` mints a session, guarded by a server-side token-bucket limiter and instant HTTP fallback (`gemini-helium` + `gemini-decision-2` 1-turn yes/no) if `20 RPD` is exhausted (`429`).
- **Backend minting (`/api/live-session`):**
  ```python
  interaction = client.interactions.create(
      model="gemini-live-1",
      store=False,
      system_instruction=live_repair_instruction,
      generation_config={
          "thinking_level": "minimal",  # lowercase required on Live Interactions!
          "speech_config": [{"voice": "Fola", "language": "en-US"}],  # MUST be an array!
      },
      api_version="v1beta",
  )
  token = client.interactions.auth_tokens.create(interaction.id, api_version="v1beta")
  ```
- **Browser WebRTC (`@google/genai >= 3.11.0`):** Uses `new GoogleGenAI({ apiKey: authToken, apiVersion: "v1beta" })` + `InteractionWebRTCTransport`. Explicit **Stop** button calls `track.stop()` and removes video tracks (`stream.removeTrack(track)`) — **never** `track.enabled = false` — and calls `session.complete()`.

### 3.4 Cryptographically Speaker-Confirmed Voicing (`models/gemini-3.8-flash-lite-tts`)
- **Architectural invariant (Zero Unconfirmed Voicing):**
  1. `/api/analyze` issues candidate IDs (`cand_1`, `cand_2`, `cand_3`) without any TTS audio.
  2. When the speaker explicitly confirms a candidate (via tap, keyboard `1–3`, or completed head-nod dwell), the frontend posts `{ session_nonce, candidate_id, confirmed_text, confirmation_method }` to `/api/confirm`, which returns an `HMAC-SHA256` `confirmation_token` bound to `(session_nonce, confirmed_text, timestamp)`.
  3. `/api/voice-confirmed` verifies the HMAC signature and freshness (`<= 300s`) **before** calling `gemini-3.8-flash-lite-tts` (`response_format={"type": "audio"}`, `speech_config=[{"voice": "Kore"}]`, `speech_metadata` style `"calm, clear, natural everyday speech"`). Invalid or missing tokens fail closed with `HTTP 403`.
  4. Returned `audio/wav` bytes are streamed unmodified so **SynthID watermarks remain 100% intact**, accompanied in the UI by `"AI-voiced via Gemini · Confirmed by speaker"` and a `"Play original voice"` button.

---

## 4. Two-Track Offline Benchmark Architecture (`eval/` Only)

1. **Strict isolation:** `eval/` contains the reproducible 4-arm evaluation runner, pure-Python Carstens AG500 `.pos` parser (`parse_ag500_pos`, 336 bytes/frame), deterministic SNR mixer (`clean`, `+5`, `0`, `-5 dB`), out-of-fold ECE/Brier/AURC calculator, and frozen JSON results (`eval/results/`).
2. **Real corpus execution:** Pulls a stratified held-out-speaker real benchmark slice into gitignored `.cache/eval/` (or synthetic deterministic articulatory-acoustic minimal-pair benchmark + live `abnerh/TORGO-database` / `CREMA-D` rows fetched via Hugging Face Dataset Viewer Parquet/API without committing any `.wav`/`.pos` files to Git).
3. **Metrics reported honestly (`real numbers or "—"`):** Speaker-Macro WER, `Recall@3`, Negation-Preservation Rate (`NPR` with Wilson 95% CI), Unconfirmed Silent-Overwrite Rate (`USOR`), Out-of-Fold `ECE` & Brier Score, and `p50`/`p95` latency across all 4 arms, plus an explicit intra-viseme (`/p, b, m/`) failure analysis matching the UI's `"A case our system got wrong"` honesty toggle.
