# Track-B Real Audio-Visual 4-Arm Benchmark Report (`Say It My Way`)

- **Generated at:** `2027-01-01T10:27:37.386318+00:00`
- **Corpora:** `Real RGB Audio-Visual Corpora: CREMA-D (ODbL v1.0, actors 1001-1004) + GRID (CC BY 4.0, Zenodo 3625687, speakers s2-s5)`
- **Validation Scheme:** `8-Fold Leave-One-Speaker-Out (LOSO) Cross-Validation across 8 verified disjoint speaker IDs (0.0% speaker overlap)`
- **Verified Speaker Overlap:** `0.0%` across `8` disjoint speakers (`n=48` real video utterances: `24` CREMA-D + `24` GRID)
- **MediaPipe FaceLandmarker Detection Rate:** `100.00%` of video frames
- **Acoustic Condition:** Deterministic speech-band room/babble noise at `SNR = +0.5 dB` + `1750 Hz` high-frequency consonant roll-off
- **Standalone Raw Media Files Committed to Git:** `0` (`5` licensed `CREMA-D` / `GRID` excerpts embedded as base64 in `backend/real_demo_assets.json` for Click-1 replay)

## 1. Paired 4-Arm Audio-Visual Results (`n=48`, 8-Fold LOSO)

| Arm | Speaker-Macro WER | Exact Top-1 | Recall@3 | Negation Preservation (95% CI) | USOR (95% CI) | Auto-Accept Coverage | Out-of-Fold ECE | p50 / p95 Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Arm B1: Audio-only ASR top-1 baseline (gemini-transcribe-1, 0 visual frames)** | `0.604` | `12.5%` | `16.7%` | `75.0% (6/8; [40.9%, 92.8%])` | `87.5% (42/48; [75.3%, 94.1%])` | `100.0% (48/48)` | `—` | `3291 / 7989 ms` |
| **Arm B2: Audio-only multimodal top-3 (gemini-3.5-flash-lite, 0 visual frames)** | `0.448` | `8.3%` | `14.6%` | `75.0% (6/8; [40.9%, 92.8%])` | `91.7% (44/48; [80.5%, 96.7%])` | `100.0% (48/48)` | `—` | `7522 / 10107 ms` |
| **Arm B3: Audio + real 6-frame mouth-ROI strip + 25-30 FPS MediaPipe kinematics (gemini-3.5-flash-lite)** | `0.486` | `6.2%` | `20.8%` | `75.0% (6/8; [40.9%, 92.8%])` | `93.8% (45/48; [83.2%, 97.9%])` | `100.0% (48/48)` | `—` | `7659 / 9079 ms` |
| **Arm B4: Say It My Way (Arm B3 audio-visual + gemini-decision-2 8-fold LOSO OOF gate)** | `0.486` | `6.2%` | `20.8%` | `75.0% (6/8; [40.9%, 92.8%])` | `4.2% (2/48; [1.1%, 14.0%])` | `8.3% (4/48)` | `0.460` | `8779 / 49204 ms` |

## 2. Controlled Modality Comparison (`Arm B2 Audio-Only` vs `Arm B3 Audio + Mouth Strip + 25-30 FPS Kinematics`, Exact Same `gemini-3.5-flash-lite` Model)

| Stratum | Utterances (`n`) | Arm B2 Audio-Only WER | Arm B3 Audio-Visual WER | WER Change (`B3 - B2`) | Arm B2 Recall@3 | Arm B3 Recall@3 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| CREMA-D Everyday Sentences (`ODbL v1.0`) | `24` | `0.535` | `0.590` | `+0.056` | `25.0%` | `20.8%` |
| GRID Structured Minimal-Pair Commands (`CC BY 4.0`) | `24` | `0.361` | `0.382` | `+0.021` | `4.2%` | `20.8%` |
| Visually Distinct Inter-Viseme Utterances | `40` | `0.455` | `0.498` | `+0.043` | `15.0%` | `20.0%` |
| Intra-Viseme `/b, p, m/` Bilabial Controls (Honesty Limit) | `8` | `0.333` | `0.333` | `+0.000` | `12.5%` | `25.0%` |

## 3. Articulatory Honesty Boundary (`/b, p, m/` Bilabial Homophenes)

Controlled paired modality check (exact same gemini-3.5-flash-lite model & domain prompt, zero corpus example words): on CREMA-D everyday sentences (n=24, 29.97 FPS), adding the 6-frame mouth-ROI strip + MediaPipe kinematics changes WER from 0.535 to 0.590 and Recall@3 from 25.0% to 20.8%; on fast 25-FPS GRID commands (n=24), WER shifts from 0.361 to 0.382 (and 0.333 to 0.333 on n=8 intra-viseme /b, p, m/ bilabial controls where external lip seals are identical). Arm B4's out-of-fold gemini-decision-2 gate reduces Unconfirmed Silent-Overwrite Rate (USOR) to 4.2% (2/48) at 8.3% (4/48) auto-accept coverage by routing 44/48 ambiguous items to speaker confirmation; of the 4 auto-accepted clips, 2 were wrong (50%), so the USOR drop comes from sending 44/48 clips to confirmation rather than better recognition.

## 4. Citations & Licenses

- **CREMA-D:** Cao, H., Cooper, D. G., Keutmann, M. K., Gur, R. C., Nenkova, A., & Verma, R. (2014). CREMA-D: Crowd-sourced Emotional Multimodal Actors Dataset. IEEE Transactions on Affective Computing, 5(4), 377-390. License: ODbL v1.0 / DbCL v1.0.
- **GRID:** Cooke, M., Barker, J., Cunningham, S., & Shao, X. (2006). An audio-visual corpus for speech perception and automatic speech recognition. The Journal of the Acoustical Society of America, 120(5), 2421-2424. Zenodo Record 3625687. License: CC BY 4.0.
- **TORGO (Supplementary Track-A):** Rudzicz, F., Namasivayam, A. K., & Wolff, T. (2012). The TORGO database of acoustic and articulatory speech from speakers with dysarthria. Language Resources and Evaluation, 46(4), 523-541.
