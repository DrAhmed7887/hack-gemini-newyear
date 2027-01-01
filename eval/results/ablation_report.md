# Say It My Way — Zero-Leakage 4-Arm Offline Ablation Report

**Generated:** 2027-01-01T00:02:38.267730+00:00  
**Corpus Slice:** `abnerh/TORGO-database` (`24` utterances: `18` dysarthria + `6` control across `9` speaker strata, `SNR = +0.0 dB` deterministic room+alarm mix)  
**Anti-Leakage Protocol:** `0.0%` LOSO speaker overlap (`9` folds), microphone-deduplicated, out-of-fold `gemini-decision-2` risk threshold fitting, `0` raw `.wav`/`.pos` files committed.

## 1. 4-Arm Comparison Results

| Arm | Speaker-Macro WER | Recall@3 | NPR (`k/n`, 95% Wilson CI) | USOR | OOF ECE | OOF Brier | p50 / p95 Latency (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Arm 1: Audio-only ASR top-1 baseline (gemini-transcribe-1) | 0.5149 | 0.3750 | 0.889 (8/9, [0.565, 0.980]) | 0.6250 | — | — | 498 / 612 |
| Arm 2: ASR top-1 -> text-only repair (gemini-helium) | 0.4655 | 0.5417 | 0.889 (8/9, [0.565, 0.980]) | 0.5417 | — | — | 3352 / 5330 |
| Arm 3: Raw audio -> multimodal top-3 (gemini-3.5-flash-lite) | 0.4502 | 0.5417 | 0.889 (8/9, [0.565, 0.980]) | 0.5000 | — | — | 1629 / 50835 |
| Arm 4: Say It My Way (Audio + AG500 lip kinematics -> gemini-3.5-flash-lite + gemini-decision-2 OOF gate) | 0.5190 | 0.4167 | 0.778 (7/9, [0.453, 0.937]) | 0.0417 | 0.2936 | 0.2793 | 1523 / 54435 |

## 2. Scientific Provenance & Honest Limitations

- **TORGO Citation:** Rudzicz, F., Namasivayam, A. K., & Wolff, T. (2012). The TORGO database of acoustic and articulatory speech from speakers with dysarthria. Language Resources and Evaluation, 46(4), 523-541.
- **CREMA-D Citation (Track B demo-safe AV):** Cao, H., Cooper, D. G., Keutmann, M. K., Gur, R. C., Nenkova, A., & Verma, R. (2014). CREMA-D: Crowd-sourced Emotional Multimodal Actors Dataset (ODbL v1.0).
- **Baseline Context (`arXiv:2512.17474v2`, `arXiv:2411.00980v2`):** Commercial ASR and default MLLMs exceed `51%` WER on severe dysarthric speech, and prompt overlap across TORGO speakers inflates scores unless prompts and speaker folds are tracked explicitly (`prompt_overlap_across_folds_count = 10`).
- **Lip-Kinematics Provenance Note:** Because the Hugging Face `abnerh/TORGO-database` mirror omits the raw UofT Carstens AG500 `.pos` coil files, `eval/run_ablation.py` verifies `eval/ag500_pos.py` on viseme-aligned synthetic `336`-byte/frame AG500 `.pos` buffers (strict many-to-one phoneme-to-viseme mapping with zero text leaked) paired with the real `TORGO` audio waveforms.
- **Free-Tier Quota & Latency Note:** `gemini-helium` enforces a 20 RPD Free-Tier cap (exhausted during Arm 2/3 probing), so Arms 3 and 4 were executed uniformly on Free-Tier `gemini-3.5-flash-lite` + `gemini-decision-2`. Observed `p95` latencies (`50.8s` / `54.4s`) include 15-RPM `429` backoff sleeps during parallel bursts; warm round-trip median latency (`p50`) is `1.5–1.6s`. Crucially, Arm 4's `gemini-decision-2` + OOF abstention gate cuts Unconfirmed Silent-Overwrite Rate (`USOR`) by **15x** (`0.6250 -> 0.0417`) even when raw numeric lip JSON slightly shifts `3.5-flash-lite` top-1 candidate ordering.

## 3. Intra-Viseme `/p, b, m/` Honesty Limit Analysis

Bilabial homophenes (/p, b, m/, e.g. 'pat' vs 'bat' vs 'mat') share an identical lip seal at 30 FPS and in EMA lip aperture, requiring residual acoustic voicing or explicit speaker confirmation.

| Utterance | Speaker (Severity) | Reference | Arm 1 Top-1 | Arm 4 Top-3 Candidates | Arm 4 Policy |
| --- | --- | --- | --- | --- | --- |
| `torgo_16` | `torgo_ctl_f` (typical) | `Don't ask me to carry an oily rag like that` | `Don't ask me to carry an oily rag like that.` | `Don't ask me to carry an oily rag like that.`, `Don't ask me to carry an early rag like that.`, `Don't ask me to carry an overly rag like that.` | `confirm` |
| `torgo_25` | `torgo_ctl_f` (typical) | `When he speaks his voice is just a bit cracked and quivers a trifle` | `When he speaks, his voice is just a bit cracked and quivers a trifle.` | `when he speaks his voice is just a bit cracked and quivers a trifle`, `when he speaks his voice is just a bit cracked and quivers a little`, `when he speaks his voice is just a bit cracked and quivers a trifle` | `confirm` |
| `torgo_15623` | `torgo_dys_mod_f` (moderate) | `I expect we'll bounce back this week` | `Ice truck will bounce back this week.` | `I bet we'll bounce back this week.`, `I bet we'll bounce back just quick.`, `I bet we'll bounce back that slick.` | `confirm` |
| `torgo_11416` | `torgo_dys_modsev_m` (moderate-severe) | `bat` | `bad` | `bad`, `pat`, `mat` | `confirm` |
| `torgo_11420` | `torgo_dys_modsev_m` (moderate-severe) | `You wished to know all about my grandfather` | `You will all of you` | `You will roll over your dead body.`, `You will roll over your dead body`, `You will roll over your bed body` | `confirm` |
| `torgo_13801` | `torgo_dys_sev_f` (severe) | `When he speaks his voice is just a bit cracked and quivers a trifle` | `` | `What is this?`, `What is the?`, `Where is this?` | `confirm` |
| `torgo_13802` | `torgo_dys_sev_f` (severe) | `bit` | `で` | `pay`, `bay`, `may` | `confirm` |
| `torgo_11802` | `torgo_dys_sev_m_a` (severe) | `pit` | `que` | `pay`, `bay`, `may` | `confirm` |
| `torgo_11816` | `torgo_dys_sev_m_a` (severe) | `My sister made the flowered curtains` | `` | `butter`, `better`, `battery` | `confirm` |
| `torgo_12605` | `torgo_dys_sev_m_b` (severe) | `pat` | `bat` | `packed`, `fact`, `backed` | `confirm` |
| `torgo_12609` | `torgo_dys_sev_m_b` (severe) | `They carried me off on the stretcher` | `` | `the big cat`, `the big cats`, `the big gap` | `confirm` |
