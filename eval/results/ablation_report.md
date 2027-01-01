# Say It My Way — Target-Blind Stratified 4-Arm Offline Ablation Report

**Generated:** 2027-01-01T00:22:53.955111+00:00  
**Corpus Slice:** `abnerh/TORGO-database` (`24` utterances: `18` dysarthria + `6` control across `9` offset strata, `SNR = +0.0 dB` deterministic room+alarm mix)  
**Validation Scheme:** 9-Block Severity-by-Gender Stratified Cross-Validation (abnerh/TORGO-database HF mirror omits raw F01..M05 speaker IDs and .pos files; distinct (speech_status, severity, gender) strata are disjoint, while the two severe-male offset blocks are disclosed as unverified speaker-disjoint)  
**Calibration & Artifacts:** Pure out-of-fold `gemini-decision-2` threshold fitting using production `DECISION_QUESTIONS`; `0` raw `.wav`/`.pos` files committed.

## 1. 4-Arm Comparison Results

| Arm | Stratum-Macro WER | Recall@3 | NPR (`k/n`, 95% Wilson CI) | USOR (`k/n`, 95% Wilson CI) | Auto-Accept Coverage | OOF ECE | OOF Brier | p50 / p95 Latency (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Arm 1: Audio-only ASR top-1 baseline (gemini-transcribe-1) | 0.5149 | 0.3750 | 0.889 (8/9, [0.565, 0.980]) | 0.6250 (15/24, [0.427, 0.788]) | 1.000 (24/24) | — | — | 498 / 612 |
| Arm 2: ASR top-1 -> text-only repair (gemini-helium) | 0.4655 | 0.5417 | 0.889 (8/9, [0.565, 0.980]) | 0.5417 (13/24, [0.351, 0.721]) | 1.000 (24/24) | — | — | 3352 / 5330 |
| Arm 3: Raw audio -> multimodal top-3 (gemini-3.5-flash-lite) | 0.4502 | 0.5417 | 0.889 (8/9, [0.565, 0.980]) | 0.5000 (12/24, [0.314, 0.686]) | 1.000 (24/24) | — | — | 1629 / 50835 |
| Arm 4: Target-blind selective abstention gate (Arm 3 audio + acoustic cues -> gemini-decision-2 OOF gate) | 0.4502 | 0.5417 | 0.889 (8/9, [0.565, 0.980]) | 0.0833 (2/24, [0.023, 0.259]) | 0.167 (4/24) | 0.1875 | 0.2663 | 1981 / 51329 |

## 2. Scientific Provenance & Honest Limitations

- **TORGO Citation:** Rudzicz, F., Namasivayam, A. K., & Wolff, T. (2012). The TORGO database of acoustic and articulatory speech from speakers with dysarthria. Language Resources and Evaluation, 46(4), 523-541.
- **CREMA-D Citation (Track B demo-safe AV):** Cao, H., Cooper, D. G., Keutmann, M. K., Gur, R. C., Nenkova, A., & Verma, R. (2014). CREMA-D: Crowd-sourced Emotional Multimodal Actors Dataset (ODbL v1.0).
- **Baseline Context (`arXiv:2512.17474v2`, `arXiv:2411.00980v2`):** Commercial ASR and default MLLMs exceed `51%` WER on severe dysarthric speech, and prompt overlap across TORGO speakers inflates scores unless prompts and strata are tracked explicitly (`prompt_overlap_across_folds_count = 10`).
- **HF Mirror Limitations (Audio-Only & Unverified Speaker IDs):** The Hugging Face `abnerh/TORGO-database` mirror strips original `F01..M05` speaker IDs, `micType` labels, and UofT `.pos` articulatory files. Accordingly, Arm 4 evaluates **target-blind audio selective abstention** (`Arm 3` audio candidates + PCM waveform envelope cues -> production `DECISION_QUESTIONS` on `gemini-decision-2` -> pure out-of-fold `tau`), leaving physical 30-FPS lip-movement fusion to the live browser MediaPipe pipeline (not fabricated on audio-only TORGO).
- **Accepted-Set Error vs. Abstention Honesty Note:** Among Arm 4's `4` auto-accepted utterances (`16.7%` coverage), `2` had word errors (`2/4 = 50.0%` accepted-set error rate vs. `12/24 = 50.0%` ungated in Arm 3). On audio-only `TORGO` without visual lip video, the USOR reduction (`0.6250 -> 0.0833`) stems from conservative abstention (`83.3%` routed to confirmation) rather than discriminative audio-only separation — directly motivating our production invariant (`auto_voice_allowed = False`) that requires explicit speaker confirmation on 100% of utterances.
- **Free-Tier Quota & Latency Note:** `gemini-helium` enforces a 20 RPD Free-Tier cap (exhausted during Arm 2/3 probing), so Arms 3 and 4 were executed uniformly on Free-Tier `gemini-3.5-flash-lite` + `gemini-decision-2`. Observed `p95` latencies include 15-RPM `429` backoff sleeps during parallel bursts; warm median latency (`p50`) is ~`1.6 s`.

## 3. Post-Hoc Intra-Viseme `/p, b, m/` Slice Analysis

Bilabial homophenes (/p, b, m/, e.g. 'pat' vs 'bat' vs 'mat') share an identical lip seal at 30 FPS and in EMA lip aperture, requiring residual acoustic voicing or explicit speaker confirmation.

| Utterance | Stratum (Severity) | Reference | Arm 1 Top-1 | Arm 4 Candidates | Risk / OOF Tau | Arm 4 Policy |
| --- | --- | --- | --- | --- | ---: | --- |
| `torgo_16` | `torgo_ctl_f` (typical) | `Don't ask me to carry an oily rag like that` | `Don't ask me to carry an oily rag like that.` | `don't ask me to carry an oily rag like that`, `don't ask me to carry an oily rag like that.`, `don't ask me to carry a newly red like that` | 0.658 / 0.588 | `confirm` |
| `torgo_25` | `torgo_ctl_f` (typical) | `When he speaks his voice is just a bit cracked and quivers a trifle` | `When he speaks, his voice is just a bit cracked and quivers a trifle.` | `when he speaks his voice is just a bit cracked and quivers a trifle`, `when he speaks his voice is just a bit cracked and quivers a trifle.`, `when he speaks his voice is just a bit crack and quivers a trifle` | 0.353 / 0.588 | `accept` |
| `torgo_15623` | `torgo_dys_mod_f` (moderate) | `I expect we'll bounce back this week` | `Ice truck will bounce back this week.` | `I bet you'll bounce back this week.`, `I bet you'll bounce back this week`, `I bet you will bounce back this week.` | 0.489 / 0.588 | `accept` |
| `torgo_11416` | `torgo_dys_modsev_m` (moderate-severe) | `bat` | `bad` | `bad`, `bat`, `that` | 0.614 / 0.430 | `confirm` |
| `torgo_11420` | `torgo_dys_modsev_m` (moderate-severe) | `You wished to know all about my grandfather` | `You will all of you` | `you will part of your dress`, `you will part of your dread`, `you will part of your death` | 0.672 / 0.430 | `confirm` |
| `torgo_13801` | `torgo_dys_sev_f` (severe) | `When he speaks his voice is just a bit cracked and quivers a trifle` | `` | `What is this?`, `What is it?`, `What is this? This is` | 0.706 / 0.430 | `confirm` |
| `torgo_13802` | `torgo_dys_sev_f` (severe) | `bit` | `で` | `bit`, `fit`, `pit` | 0.622 / 0.430 | `confirm` |
| `torgo_11802` | `torgo_dys_sev_m_a` (severe) | `pit` | `que` | `turn`, `turn it`, `tone` | 0.656 / 0.430 | `confirm` |
| `torgo_11816` | `torgo_dys_sev_m_a` (severe) | `My sister made the flowered curtains` | `` | `What shift`, `What is that`, `What a shift` | 0.764 / 0.430 | `confirm` |
| `torgo_12605` | `torgo_dys_sev_m_b` (severe) | `pat` | `bat` | `bath`, `bath.`, `past` | 0.659 / 0.430 | `confirm` |
| `torgo_12609` | `torgo_dys_sev_m_b` (severe) | `They carried me off on the stretcher` | `` | `take me out`, `take me out to`, `take me out to the ball game` | 0.712 / 0.430 | `confirm` |
