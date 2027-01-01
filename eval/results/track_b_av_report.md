# Track-B Real Audio-Visual 4-Arm Benchmark Report (`Say It My Way`)

- **Generated at:** `2027-01-01T09:30:37.855469+00:00`
- **Corpora:** `Real RGB Audio-Visual Corpora: CREMA-D (ODbL v1.0, actors 1001-1004) + GRID (CC BY 4.0, Zenodo 3625687, speakers s2-s5)`
- **Validation Scheme:** `8-Fold Leave-One-Speaker-Out (LOSO) Cross-Validation across 8 verified disjoint speaker IDs (0.0% speaker overlap)`
- **Verified Speaker Overlap:** `0.0%` across `8` disjoint speakers (`n=48` real video utterances: `24` CREMA-D + `24` GRID)
- **MediaPipe FaceLandmarker Detection Rate:** `100.00%` of video frames
- **Acoustic Condition:** Deterministic speech-band room/babble noise at `SNR = +0.5 dB` + `1750 Hz` high-frequency consonant roll-off
- **Raw Participant Video/Audio Committed to Git:** `0`

## 1. Paired 4-Arm Audio-Visual Results (`n=48`, 8-Fold LOSO)

| Arm | Speaker-Macro WER | Exact Top-1 | Recall@3 | Negation Preservation (95% CI) | USOR (95% CI) | Auto-Accept Coverage | Out-of-Fold ECE | p50 / p95 Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Arm B1: Audio-only ASR top-1 baseline (gemini-transcribe-1, 0 visual frames)** | `0.604` | `12.5%` | `16.7%` | `75.0% (6/8; [40.9%, 92.8%])` | `87.5% (42/48; [75.3%, 94.1%])` | `100.0% (48/48)` | `—` | `3291 / 7989 ms` |
| **Arm B2: Audio-only multimodal top-3 (gemini-3.5-flash-lite, 0 visual frames)** | `0.538` | `6.2%` | `12.5%` | `75.0% (6/8; [40.9%, 92.8%])` | `93.8% (45/48; [83.2%, 97.9%])` | `100.0% (48/48)` | `—` | `7673 / 19478 ms` |
| **Arm B3: Audio + real 6-frame mouth-ROI strip + 30-FPS MediaPipe kinematics (gemini-3.5-flash-lite)** | `0.587` | `8.3%` | `14.6%` | `87.5% (7/8; [52.9%, 97.8%])` | `91.7% (44/48; [80.5%, 96.7%])` | `100.0% (48/48)` | `—` | `8048 / 19848 ms` |
| **Arm B4: Say It My Way (Arm B3 audio-visual + gemini-decision-2 8-fold LOSO OOF gate)** | `0.587` | `8.3%` | `14.6%` | `87.5% (7/8; [52.9%, 97.8%])` | `4.2% (2/48; [1.1%, 14.0%])` | `8.3% (4/48)` | `0.397` | `9474 / 66145 ms` |

## 2. Controlled Visual Lip-Cue Gain (`Arm B2 Audio-Only` vs `Arm B3 Audio + Mouth Strip + 30-FPS Kinematics`, Exact Same `gemini-3.5-flash-lite` Model)

| Stratum | Utterances (`n`) | Arm B2 Audio-Only WER | Arm B3 Audio-Visual WER | WER Change (`B3 - B2`) | Arm B2 Recall@3 | Arm B3 Recall@3 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| CREMA-D Everyday Sentences (`ODbL v1.0`) | `24` | `0.507` | `0.514` | `+0.007` | `20.8%` | `29.2%` |
| GRID Structured Minimal-Pair Commands (`CC BY 4.0`) | `24` | `0.569` | `0.660` | `+0.090` | `4.2%` | `0.0%` |
| Visually Distinct Inter-Viseme Utterances | `40` | `0.524` | `0.564` | `+0.040` | `15.0%` | `17.5%` |
| Intra-Viseme `/b, p, m/` Bilabial Controls (Honesty Limit) | `8` | `0.625` | `0.750` | `+0.125` | `0.0%` | `0.0%` |

## 3. Articulatory Honesty Boundary (`/b, p, m/` Bilabial Homophenes)

Across 8 real GRID intra-viseme /b, p, m/ bilabial homophone controls (where /b/, /p/, and /m/ share identical external 30-FPS lip closure), paired visual input yields 0.750 WER vs 0.625 audio-only WER, whereas across 40 visually distinct inter-viseme utterances visual lip fusion changes WER from 0.524 to 0.564 and Recall@3 from 15.0% to 17.5%. Arm B4's out-of-fold gemini-decision-2 gate routes ambiguous bilabial items to explicit speaker confirmation.

## 4. Citations & Licenses

- **CREMA-D:** Cao, H., Cooper, D. G., Keutmann, M. K., Gur, R. C., Nenkova, A., & Verma, R. (2014). CREMA-D: Crowd-sourced Emotional Multimodal Actors Dataset. IEEE Transactions on Affective Computing, 5(4), 377-390. License: ODbL v1.0 / DbCL v1.0.
- **GRID:** Cooke, M., Barker, J., Cunningham, S., & Shao, X. (2006). An audio-visual corpus for speech perception and automatic speech recognition. The Journal of the Acoustical Society of America, 120(5), 2421-2424. Zenodo Record 3625687. License: CC BY 4.0.
- **TORGO (Supplementary Track-A):** Rudzicz, F., Namasivayam, A. K., & Wolff, T. (2012). The TORGO database of acoustic and articulatory speech from speakers with dysarthria. Language Resources and Evaluation, 46(4), 523-541.
