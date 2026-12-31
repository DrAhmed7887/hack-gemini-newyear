# Research Dossier: selective prediction calibrated abstention speech recognition dysarthria augmentative alternative communication confirmation repair
Date: 2027-01-01 | Generated: 2027-01-01T00:39:49+01:00
Source: cc-research (Tavily + WoS Starter v2 + OpenAlex/EuropePMC + Crossref/Unpaywall)

## Summary
- **Stage 1 Web/Guideline hits (Tavily):** 5
- **Stage 2 Peer-reviewed hits:** 11 deduplicated (WoS total=25)
- **Stage 3 Verified DOIs:** 9 OA · 0 Paywalled (RWTH VPN/Scopus) · 0 Retracted (Blocked)
- **BibTeX:** `2027-01-01_selective-prediction-calibrated-abstention-aac.bib`

## Stage 3A: Open-Access Verified Papers (Pull Off-VPN)
- DOI: 10.1503/cmaj.070690 | 2008 | *Canadian Medical Association Journal* — Impact of patient communication problems on the risk of preventable adverse events in acute care settings -> https://www.cmaj.ca/content/cmaj/178/12/1555.full.pdf
- DOI: 10.1016/j.hrtlng.2013.11.010 | 2014 | *Heart & Lung* — Effect of a multi-level intervention on nurse–patient communication in the intensive care unit: Results of the SPEACS trial -> https://pmc.ncbi.nlm.nih.gov/articles/PMC4053558/pdf/nihms-564504.pdf
- DOI: 10.4037/ajcc2011433 | 2011 | *American Journal of Critical Care* — Nurse-Patient Communication Interactions in the Intensive Care Unit -> https://pmc.ncbi.nlm.nih.gov/articles/PMC3222584/pdf/nihms332696.pdf
- DOI: 10.3390/make8060151 | 2026 | *Machine Learning and Knowledge Extraction* — BRAG: Bayesian Retrieval-Augmented Generation; A Methodological Framework for Evidence-Governed Decision Support -> https://www.mdpi.com/2504-4990/8/6/151/pdf?version=1780646154
- DOI: 10.3390/app16168333 | 2026 | *Applied Sciences* — How Reliable Is Automatic Emotion Classification in Children’s Drawings? A Reproducible Benchmark on a Public Corpus with Calibration and Selective Prediction -> https://doi.org/10.3390/app16168333
- DOI: 10.3390/computation14050105 | 2026 | *Computation* — Risk-Aware Downlink Throughput Prediction in High-Density 5G Networks -> https://www.mdpi.com/2079-3197/14/5/105/pdf?version=1777714736
- DOI: 10.1038/s41598-026-66049-4 | 2026 | *Scientific Reports* — Robust PV fault diagnosis under data constraints using a hybrid vision transformer with cross-attention fusion and uncertainty-aware explainability -> https://www.nature.com/articles/s41598-026-66049-4.pdf
- DOI: 10.1109/ACCESS.2026.3762467 | 2026 | *IEEE Access* — Training-Calibrated Applicability Screening for Lithium-Ion Battery State-of-Health Prediction Under Distribution Shift -> https://doi.org/10.1109/access.2026.3762467
- DOI: 10.3390/jimaging12120632 | 2026 | *Journal of Imaging* — Intervention-Conditioned Counterfactual Chest X-Ray Generation with Candidate Selection and Calibrated Abstention -> https://doi.org/10.3390/jimaging12120632

## Stage 3B / 4B: Paywalled Papers (Pull on Cisco RWTH VPN -> NotebookLM -> Disconnect VPN)
- None.

## Stage 1: Web & Guideline Leads (Tavily)
- [GitHub - panavinsingh/calibrated-dysarthric-asr: Offline, uncertainty-aware communication-support ASR for adults with dysarthric speech: active low-burden calibration, selective prediction with calibrated abstention, per-user LoRA adapters on a CTC backbone (research code; empirically unvalidated). · GitHub](https://github.com/panavinsingh/calibrated-dysarthric-asr) — - WER, CER, exact-match accuracy, and per-speaker WER from raw top-1;
- ECE, adaptive ECE, Brier score, AURC, E-AURC, and coverage at risk from raw top-1 correctness;
- repair burden from the policy output;
- confident exact-match error amo
- [Leveraging synthetic speech: TTS-driven data augmentation for effective dysarthric speech recognition - R Discovery](https://discovery.researcher.life/article/leveraging-synthetic-speech-tts-driven-data-augmentation-for-effective-dysarthric-speech-recognition/ece88a2893e13dab97abec32c293e410) — # Leveraging synthetic speech: TTS-driven data augmentation for effective dysarthric speech recognition
Speakers with dysarthria often struggle to accurately pronounce words and effectively communicate with others. Automatic speech recognit
- [Selective Prediction](https://eightmm.github.io/concepts/evaluation/selective-prediction) — # Selective Prediction
Selective prediction evaluates a model that can abstain instead of always returning an answer. It connects Uncertainty estimation, Calibration, Threshold selection, and human review workflows.

A selective predictor h
- [https://lsm.media.mit.edu/papers/00b4951e58d82f2ea6000000.pdf](https://lsm.media.mit.edu/papers/00b4951e58d82f2ea6000000.pdf) — This paper begins with a brief review of the field of augmentative and alternative communication (AAC) including previous work on using automatic speech recognition for individuals with dysarthria. In Section 4 we present results of our pil
- [https://rerc-aac.psu.edu/files/2015/06/Fager-Jakobs-2015-Voice-Recognition-ATIA-pdf-.pdf](https://rerc-aac.psu.edu/files/2015/06/Fager-Jakobs-2015-Voice-Recognition-ATIA-pdf-.pdf) — technology tends to serve as a “replacement” for speech Prototype description • Speech recognition based on models of dysarthric speech • SSR (Supplemented Speech Recognition) • Incorporates speech, first letters of spoken words are typed, 

## Stage 1B: Perplexity Sonar Synthesis (`sonar`)
Research on this topic points to a connected design space: **selective prediction / abstention** for unreliable ASR outputs, **calibration** to make confidence scores meaningful, and **repair or confirmation mechanisms** to support downstream use in **dysarthric speech recognition** and **AAC** workflows.[1][6][9] In dysarthric speech, the practical idea is not just to transcribe, but to decide *when to commit, when to abstain, and when to ask for confirmation or repair*.[3][10]

- **Selective prediction / abstention**: Recent ASR work introduces abstention-aware transcription so a model can **selectively abstain on uncertain segments** instead of rejecting an entire utterance, which is especially relevant when only parts of dysarthric speech are hard to recognize.[1][6]
- **Calibration**: Confidence calibration matters, but it does **not automatically improve selective prediction**; one recent analysis notes that calibration methods can have limited or mixed effects on ranking hard vs. easy examples, so better abstention usually needs score functions that explicitly separate easy from hard cases.[9]
- **Dysarthria-specific evidence**: Studies on dysarthric ASR show that performance is sensitive to speaker variability and representation choice, and that development-calibrated routing or speaker-specific adaptation can improve results while only applying the model’s stronger processing to selected cases.[3][5][7][10]
- **AAC relevance**: For augmentative and alternative communication, the most relevant implication is a **human-in-the-loop confirmation repair loop**: the system should surface uncertain hypotheses, abstain on ambiguous spans, and let the user or partner confirm/correct them, rather than silently forcing a full transcript.[1][6]

A concise way to frame the topic is:

**Selective prediction + calibrated abstention + confirmation repair = safer, more usable dysarthric ASR for AAC.**

What the current evidence supports most strongly is:
- **segment-level abstention** rather than all-or-nothing rejection[1][6]
- **development- or human-preference-calibrated thresholds** rather than raw confidence cutoffs[1][6][9]
- **conditional routing / repair** for uncertain outputs[3][7]
- **speaker-adaptive or personalized modeling** for dysarthric speech, since speaker variability is large[5][10]

If you want, I can turn this into:
- a **literature review para

## Stage 1C: Firecrawl Full-Text Excerpts
### [GitHub - panavinsingh/calibrated-dysarthric-asr: Offline, uncertainty-aware communication-support ASR for adults with dysarthric speech: active low-burden calibration, selective prediction with calibrated abstention, per-user LoRA adapters on a CTC backbone (research code; empirically unvalidated). · GitHub](https://github.com/panavinsingh/calibrated-dysarthric-asr)
# Calibrated dysarthric-speech ASR research code

[Permalink: Calibrated dysarthric-speech ASR research code](https://github.com/panavinsingh/calibrated-dysarthric-asr#calibrated-dysarthric-speech-asr-research-code)

This repository implements a research pipeline for character-CTC speech
recognition with:

- a Wav2Vec2 or WavLM CTC baseline;
- a per-user LoRA adapter;
- sequential calibration-phrase selection;
- confidence calibration and selective prediction; and
- an evaluation harness that separates raw recognition from policy outcomes.

The code is implemented and unit-tested. It is **empirically unvalidated** on a
dysarthric-speech study: no experimental results or performance claims are
reported here.

## Scope

[Permalink: Scope](https://github.com/panavinsingh/calibrated-dysarthric-asr#scope)

The working model contract is deliberately narrow:

- Hugging Face `wav2vec2` or `wavlm` CTC architectures;
- a single-character tokenizer;
- `|` as the word delimiter; and
- an English ARPAbet pronunciation backend for phoneme observations.

BPE, mixed-case, and unsupported multilingual tokenizers are rejected. The
LoRA target modules are architecture-specific, so the code does not c
### [https://discovery.researcher.life/article/leveraging-synthetic-speech-tts-driven-data-augmentation-for-effective-dysarthric-speech-recognition/ece88a2893e13dab97abec32c293e410](https://discovery.researcher.life/article/leveraging-synthetic-speech-tts-driven-data-augmentation-for-effective-dysarthric-speech-recognition/ece88a2893e13dab97abec32c293e410)
<html><head><meta http-equiv="Content-Type" content="text/html; charset=windows-1252"><meta name="color-scheme" content="light dark"></head><body><pre style="word-wrap: break-word; white-space: pre-wrap;">Blocked by WAF</pre></body></html>

## Stages 4-6 Execution Checklist
- **Stage 4 (Grounding):** Run `evidence.py extract` -> `evidence.py verify --strict` on OA PDFs off-VPN; for paywalled PDFs use Cisco RWTH VPN + NotebookLM (`nlm`) and export only `DOI + verified quote + URL`.
- **Stage 5 (Data Placement):** Keep `MIMIC-IV` / `MIETIC` strictly Mac-only; public `KTAS` / `NHAMCS` / `NHANES` are eligible for Cloud GPUs (Colab -> Kaggle -> Modal $15 floor).
- **Stage 6 (Audit & Gate):** Run `citation-checker` + `journal-pre-submit-gate` before any submission.
