# 06 · Deep Research — Datasets & Zero-Leakage Evaluation Design

**Project:** Say It My Way (Audio + 30-FPS Lip-Movement Edition)  
**Scope:** Primary-source technical specs for `TORGO`, permissive ungated RGB audio-visual corpora, and a leakage-proof 4-arm held-out-speaker ablation protocol.  
**Note on verification:** All figures, URLs, and terms come directly from primary sources checked December 31, 2026. Unverified items are flagged in **Section 4**.

---

## 1. Technical Specification: `TORGO` Database

- **Primary URL:** `https://www.cs.toronto.edu/~complingweb/data/TORGO/torgo.html`
- **Creators:** University of Toronto (Computer Science & Speech-Language Pathology), Holland Bloorview Kids Rehabilitation Hospital, and Ontario Federation for Cerebral Palsy.
- **Required citation:** Rudzicz, F., Namasivayam, A.K., & Wolff, T. (2012). *The TORGO database of acoustic and articulatory speech from speakers with dysarthria.* Language Resources and Evaluation, 46(4):523–541.
- **Hugging Face mirror:** `abnerh/TORGO-database` — single split (`train`), **16,552 rows**:
  - `audio`: path, array, sampling rate. Filename schema: **`speakerNumber_sessionNumber_micType_utteranceNumber.wav`** (critical leakage hazard — multiple `micType` rows exist for the same utterance; deduplicate per Section 3.1).
  - `transcription`: normalized string (punctuation stripped, casing preserved).
  - `speech_status`: `dysarthria` | `healthy`.
  - `gender`: `male` | `female`.
  - `duration`: float (seconds).
  - `severity`: speaker-level Frenchay category (`severe`, `moderate-severe`, `moderate`, `mild`, `typical`).

### 1.1 Speakers & Clinical Profile
- **Dysarthric speakers (8):** Female `F01`, `F03`, `F04`; Male `M01`, `M02`, `M03`, `M04`, `M05`.
- **Control speakers (7):** Female `FC01`, `FC02`, `FC03`; Male `MC01`, `MC02`, `MC03`, `MC04`.
- **Etiologies:** Cerebral palsy (**CP**) and amyotrophic lateral sclerosis (**ALS**).
- **Frenchay Dysarthria Assessment (FDA; Enderby, 1983):** 28 perceptual dimensions across 8 categories (0 = no function to 8 = normal): Reflex, **Respiration**, **Lips**, **Jaw**, Soft Palate, Laryngeal, **Tongue**, and **Intelligibility**.

### 1.2 Archive Structure & AG500 Pure-Python `.pos` Parser (No MATLAB/TAPADM)
- **Official archives:** `F.tar.bz2` (`~1.14 GB` HTTP-200 verified Dec 31), `M.tar.bz2`, `FC.tar.bz2`, `MC.tar.bz2`.
- **Audio:** Simultaneous **head-mounted mic** and **directional array mic** (16 kHz).
- **Articulatory `.pos` files:** Legacy Carstens **AG500 V001** binary files are **headerless**, little-endian IEEE-754 32-bit floats (`<f4`): `12 channels x 7 floats` (`x, y, z, phi, theta, rms, extra`) = **84 floats = 336 bytes/frame**.
- **Sampling rate check:** Raw AG500 `.pos` is typically **200 Hz** (often downsampled to 100 Hz). Always verify per file via `num_frames / wav_duration_sec` and inspect `CoilLocations.pdf` for exact indices of `UL`, `LL`, `LI`, and lip corners before aligning with audio.

```python
import numpy as np

def parse_ag500_pos(file_path: str, num_channels: int = 12, values_per_channel: int = 7) -> np.ndarray:
    """Parse headerless Carstens AG500 V001 EMA .pos binary -> (frames, channels, 7) float32."""
    bytes_per_sample = num_channels * values_per_channel * 4  # 336 bytes
    with open(file_path, "rb") as f:
        raw = f.read()
    n_bytes = len(raw)
    n_frames = n_bytes // bytes_per_sample
    if n_bytes % bytes_per_sample != 0:
        raise ValueError(f"{file_path}: {n_bytes} bytes not divisible by {bytes_per_sample}")
    data = np.frombuffer(raw, dtype="<f4", count=n_frames * num_channels * values_per_channel)
    return data.reshape((n_frames, num_channels, values_per_channel))
```

### 1.3 Stimulus Categories & License Rule
- **Stimuli:** (1) Kent (1989) 18-category phonetic-contrast words, (2) restricted sentences (including Grandfather Passage, Yorkston-Beukelman, MOCHA-TIMIT), (3) Webber Photo Cards spontaneous picture descriptions.
- **License rule:** Free for **academic (non-profit) use** with citation to Rudzicz et al. (2012). **Offline benchmark only** — never commit raw `.wav`/`.pos` files to Git or host them in a public web demo.

---

## 2. Permissive / Open-Access RGB Audio-Visual Face+Speech Corpora

| Corpus | Source / Direct Download (No Email Gate) | Speakers & Scale | Content / Format | Exact License | Suitability for 30-FPS MediaPipe + `gemini-4-neon` |
| --- | --- | --- | --- | --- | --- |
| **`CREMA-D`** | `https://github.com/CheyneyComputerScience/CREMA-D` (Git LFS); HF `myleslinder/crema-d`; TFDS | **91 actors** (48M, 43F; ages 20–74); **7,442 clips** | 12 sentences x 6 emotions x 4 levels, AV | **ODbL v1.0** + **DbCL v1.0** (attribution; commercial-safe) | **Best demo-safe AV benchmark** under synthetic ICU-alarm SNR sweeps / whisper-band filtering |
| **`GRID` Audio-Visual** | Zenodo `3625687`: `https://doi.org/10.5281/zenodo.3625687` | **34 speakers** (18M, 16F; 1 video missing); **34,000 utterances** | `"put [color] at [letter] [digit] now"`, 25 kHz WAV + word alignments + `.jpg` frames | **CC BY 4.0** (verify Zenodo badge on download) | Strong for controlled **minimal-pair lip reading** with exact word alignments under noise |
| **`RAVDESS`** | Zenodo `1188976`: `https://doi.org/10.5281/zenodo.1188976` | **24 actors** (12M, 12F); **7,356 files (~24.8 GB)** | Speech & song AV `.mp4` / `.wav` (Livingstone & Russo 2018) | **CC BY-NC-SA 4.0** (non-commercial) | Good non-commercial frontal-face MediaPipe + noise eval (2 fixed sentences) |

**Other checked corpora:** `TCD-TIMIT` is **email-gated**; `changelinglab/easycall-dysarthria` & HF `ua-speech` mirrors lack verified upstream redistribution clearance (skip unless confirmed).

**Recommended two-track benchmark:**
- **Track A (Clinical dysarthria + ground-truth articulator kinematics, offline only):** `TORGO` (8 dysarthric CP/ALS speakers + 7 controls).
- **Track B (Public RGB face + ICU-noise / degradation stress test):** `CREMA-D` (demo-safe!) + `GRID` minimal pairs + `RAVDESS` (non-commercial eval) + consented self-recorded adult bedside minimal-pair clips for the public logged-out demo.

---

## 3. Zero-Leakage Evaluation Protocol (4-Arm Held-Out-Speaker Ablation)

### 3.1 Anti-Leakage Controls
1. **Deduplicate `TORGO` across microphones:** Group strictly by `(speaker_id, session_id, utterance_id)`. Primary eval = `head-mounted` mic only; secondary sensitivity = `array-mic` only (far-field ICU proxy). Never split mics of one utterance across folds.
2. **Held-out speaker splits:** **8-fold Leave-One-Speaker-Out (LOSO)** across TORGO dysarthric speakers (7 controls run separately as sanity floor). Disjoint speaker-grouped splits on `CREMA-D`/`GRID`/`RAVDESS` (0% speaker overlap).
3. **Out-of-fold calibration:** Fit Decision-gate thresholds/temperature scaling strictly on the `N-1` training speakers inside each fold.
4. **Zero-shot generic prompts:** Never leak test-set sentence lists into prompts.
5. **Deterministic ICU-alarm mixing:** Seed noise per `(utterance_id, snr_db)` (`clean`, `+5`, `0`, `-5`, `-10 dB`) so all 4 arms receive bit-identical waveforms.
6. **Pre-registered slices:** Tag negation utterances (`no, not, don't, never, can't, won't, without, stop`) and Kent (1989) minimal pairs before inference; apply one shared text normalizer across all arms.

### 3.2 The 4 Experimental Arms
Shared output schema: `{top_3_candidates, selected_best, confidence_p, action: accept | clarify | confirm_before_send}`.

| Arm | Pipeline | Scientific Question Answered |
| --- | --- | --- |
| **Arm 1 (Baseline)** | `Whisper large-v3-turbo` top-1 | Strong modern ASR floor on dysarthric / noisy speech |
| **Arm 2 (Text Repair)** | `Whisper top-1 text -> Gemini text repair` | Proves text-only LLMs cannot recover destroyed acoustics |
| **Arm 3 (Native Audio)** | `Raw Audio -> Gemini native audio repair` | Measures end-to-end multimodal audio recovery |
| **Arm 4 (Audio + Lip Kinematics + Gate)** | `Raw Audio + Lip Kinematics (TORGO UL/LL/LI EMA offline; 30-FPS MediaPipe blendshapes on AV clips) -> Gemini multimodal repair + Decision calibrated gate` | Quantifies lip-kinematics disambiguation + calibrated abstention/negation safety |

### 3.3 Metrics
1. **Speaker-Macro WER:** Unweighted mean WER across speakers (plus severity-stratified WER).
2. **Top-3 Intended-Meaning Recall (`Recall@3`):** Exact normalized match in top 3 candidates (token F1 ≥ 0.90 secondary for longer sentences).
3. **Negation-Preservation Rate (`NPR`):** Fraction of pre-tagged negation utterances preserving polarity (`k/n` + Wilson 95% CI).
4. **Unconfirmed Silent-Overwrite Rate (`USOR`):** Fraction where `action == accept` **and** a meaning-changing error occurred.
5. **Calibration (`ECE` & Brier Score):** Computed strictly out-of-fold (`B = 10` bins).
6. **Repair-Loop Latency (`p50`, `p95`):** Wall-clock ms split into local extraction (`Whisper`/`MediaPipe`) + API round-trip.

---

## 4. Unresolved / Gaps (Verify on Day 1 Download)
1. Per-speaker CP vs. ALS label & numeric 0–8 FDA subscale scores from Table 1/2 of Rudzicz et al. (2012).
2. Exact `.pos` presence per session, actual sample rate (200 Hz vs. 100 Hz), and `CoilLocations.pdf` channel indices.
3. Exact stimulus counts & natural negation count `n` (add a clearly labeled minimal-pair negation slice if `n` is small).
4. `GRID` missing video speaker ID and Zenodo `3625687` license badge confirmation; `CREMA-D` native FPS check.
5. `RAVDESS` whispered-speech absence (treat as emotional speech/song unless confirmed otherwise).
