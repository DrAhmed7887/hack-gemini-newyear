# Research Dossier: open access multimodal medical dataset video audio image clinical error rehabilitation patient safety benchmark
Date: 2026-12-31 | Generated: 2026-12-31T20:05:33+01:00
Source: cc-research (Tavily + WoS Starter v2 + OpenAlex/EuropePMC + Crossref/Unpaywall)

## Summary
- **Stage 1 Web/Guideline hits (Tavily):** 5
- **Stage 2 Peer-reviewed hits:** 13 deduplicated (WoS total=223)
- **Stage 3 Verified DOIs:** 9 OA · 1 Paywalled (RWTH VPN/Scopus) · 0 Retracted (Blocked)
- **BibTeX:** `2026-12-31_gemini-hack-open-multimodal-datasets.bib`

## Stage 3A: Open-Access Verified Papers (Pull Off-VPN)
- DOI: 10.1007/s12559-020-09773-x | 2021 | *Cognitive Computation* — Deep Learning in Mining Biological Data -> https://link.springer.com/content/pdf/10.1007/s12559-020-09773-x.pdf
- DOI: 10.1073/pnas.2016388117 | 2020 | *Proceedings of the National Academy of Sciences* — Reconfigurable multifunctional ferrofluid droplet robots -> https://www.pnas.org/content/pnas/117/45/27916.full.pdf
- DOI: 10.1016/j.csbj.2024.07.005 | 2024 | *Computational and Structural Biotechnology Journal* — Synthetic data generation methods in healthcare: A review on open-source tools and methods -> http://www.csbj.org/article/S2001037024002393/pdf
- DOI: 10.1136/bmjopen-2018-025077 | 2019 | *BMJ Open* — Cohort profile: design and methods in the eye and vision consortium of UK Biobank -> https://doi.org/10.1136/bmjopen-2018-025077
- DOI: 10.1016/j.media.2013.03.008 | 2013 | *Medical Image Analysis* — Benchmarking framework for myocardial tracking and deformation algorithms: An open access database -> https://inria.hal.science/hal-00855928/file/tobon-gomez12a_v2.0.pdf
- DOI: 10.1016/j.crad.2022.08.149 | 2023 | *Clinical Radiology* — Introduction to radiomics for a clinical audience -> https://doi.org/10.1016/j.crad.2022.08.149
- DOI: 10.1016/j.clnu.2023.06.023 | 2023 | *Clinical Nutrition* — ESPEN guideline on nutritional support for polymorbid medical inpatients -> https://www.clinicalnutritionjournal.com/article/S026156142300208X/pdf
- DOI: 10.1145/3580305.3599825 | 2023 | *ACM SIGKDD Conference on Knowledge Discovery and Data Mining (KDD)* — FedMultimodal: A Benchmark for Multimodal Federated Learning -> https://dl.acm.org/doi/pdf/10.1145/3580305.3599825
- DOI: 10.1109/thms.2025.3585165 | 2025 | *IEEE Transactions on Human-Machine Systems* — AVE Speech: A Comprehensive Multimodal Dataset for Speech Recognition Integrating Audio, Visual, and Electromyographic Signals -> https://arxiv.org/pdf/2501.16780

## Stage 3B / 4B: Paywalled Papers (Pull on Cisco RWTH VPN -> NotebookLM -> Disconnect VPN)
- DOI: 10.1007/978-3-030-01364-6_20 | 2018 | *Lecture Notes in Computer Science* — Radiology Objects in COntext (ROCO): A Multimodal Image Dataset

## Stage 1: Web & Guideline Leads (Tavily)
- [Systematic benchmarking of evaluation paradigms, safety boundaries, and clinical reasoning gaps for multimodal large language models in rehabilitation | Scientific Reports](https://www.nature.com/articles/s41598-026-71999-w) — # Abstract
This study aimed to develop a multidimensional video benchmark, ActionEval-MedBench, to systematically evaluate the clinical reasoning capability, safety boundaries, and failure modes of MLLMs in motor rehabilitation and clinical
- [Open-PMC-18M: A High-Fidelity Large Scale Medical Dataset for Multimodal Representation Learning | MICCAI 2026 - Open Access](https://papers.miccai.org/miccai-2026/0733-Paper2639.html) — # Abstract
We train vision-language models on our dataset and perform extensive evaluation on 6 retrieval and 19 zero-shot classification tasks across three major modalities. The models trained on our dataset establish new state-of-the-art 
- [YouTubePD: A Multimodal Benchmark for Parkinson’s Disease Analysis](https://proceedings.neurips.cc/paper_files/paper/2023/file/acffd5024f52c3a9ecc8ccb4b75b4e5c-Paper-Datasets_and_Benchmarks.pdf) — # YouTubePD: A Multimodal Benchmark for Parkinson’s Disease Analysis
## 2 Related Work
|Dataset|# Videos|# Images|# PD Subjects|# Healthy Controls|Open Access|Modality|
|---|---|---|---|---|---|---|
|Abrami et al. |107|−|68|−|✗|Video|
|Band
- [MedRealMM: A Real-World Multimodal Benchmark for Chinese Online Medical Consultation - Paper Insights - GptGet](https://gptget.net/papers/2607.09142?lang=en) — # MedRealMM: A Real-World Multimodal Benchmark for Chinese Online Medical Consultation
## Key Findings
#### Key Results
* Image information is crucial for reliable clinical performance, and current frontier models still face significant bot
- [Large Language Model Benchmarks in Medical Tasks - Yan - 2026 - Medicine Advances - Wiley Online Library](https://onlinelibrary.wiley.com/doi/10.1002/med4.70085) — # Large Language Model Benchmarks in Medical Tasks
## 3 Overview of Benchmark Datasets
Details are in the caption following the image

FIGURE 1

Overview of the medical LLM benchmark landscape. The survey covers benchmark datasets organized

## Stage 1B: Perplexity Sonar Synthesis (`sonar`)
If you want an **open-access multimodal medical dataset/baseline** that combines **video** with **audio**, **images**, and a focus on **clinical errors, rehabilitation, or patient safety**, the closest matches in the results are **MM-OR**, **UCOPhyRehab++**, **ActionEval-MedBench**, **MedSceneBench**, and **MiDAS**.[1][2][4][7][8]

- **Best match for rehabilitation + safety/clinical annotations:** **UCOPhyRehab++** is an open-access multimodal and multi-view rehabilitation dataset with RGB recordings, derived visual modalities such as silhouettes, optical flow, and semantic segmentation, plus demographic metadata and *clinical annotations*; the authors explicitly describe it as a benchmark for rehabilitation algorithms and note that unsupervised exercises can lead to incorrect execution, secondary injuries, or slower recovery.[1]
- **Best match for patient safety in dynamic rehab video understanding:** **ActionEval-MedBench** is a video benchmark designed to evaluate clinical reasoning, *safety boundaries*, and failure modes of multimodal models in motor rehabilitation and clinical biomechanics, using 522 screened and de-identified videos.[2]
- **Best match for clinical issue/error discovery with audio/video:** **MedSceneBench** is a clinician-annotated benchmark built from 306 clips and 795 clinical issues in medical drama episodes, and it explicitly supports both video-only and video-plus-audio settings via “V+A.” It is aimed at clinical issue discovery, temporal localization, and explanation.[4]
- **Best match for operating-room patient safety + rich multimodal sensing:** **MM-OR** is a large multimodal operating-room dataset with RGB-D data, audio, speech transcripts, robotic logs, and tracking data, and it is framed around situational awareness and patient safety.[7]
- **Best match for surgical error detection:** **MiDAS** provides synchronized multimodal data for robot-assisted minimally invasive surgery, including stereo video, robot kinematics, and interaction events, and the authors say it supports research on *error detection* and skill transfer.[8]

For a broader **public clinical multimodal benchmark** rather than a single rehabilitation/safety dataset, **CLIMB** is the largest and most diverse public multimodal clinical benchmark in the results, spanning imaging, language, temporal data, graphs, and multimodal samples, but it is not specifically

## Stage 1C: Firecrawl Full-Text Excerpts
### [Systematic benchmarking of evaluation paradigms, safety boundaries, and clinical reasoning gaps for multimodal large language models in rehabilitation | Scientific Reports](https://www.nature.com/articles/s41598-026-71999-w)
[Download PDF](https://www.nature.com/articles/s41598-026-71999-w.pdf)

- Article
- [Open access](https://www.springernature.com/gp/open-science/about/the-fundamentals-of-open-access-and-open-research)
- Published: 19 September 2026

# Systematic benchmarking of evaluation paradigms, safety boundaries, and clinical reasoning gaps for multimodal large language models in rehabilitation

- [Ping Ye](https://www.nature.com/articles/s41598-026-71999-w#auth-Ping-Ye-Aff2) [2](https://www.nature.com/articles/s41598-026-71999-w#Aff2),
- [Yu Li](https://www.nature.com/articles/s41598-026-71999-w#auth-Yu-Li-Aff1) [1](https://www.nature.com/articles/s41598-026-71999-w#Aff1),
- [Mengjian Qu](https://www.nature.com/articles/s41598-026-71999-w#auth-Mengjian-Qu-Aff1-Aff3) [1](https://www.nature.com/articles/s41598-026-71999-w#Aff1), [3](https://www.nature.com/articles/s41598-026-71999-w#Aff3),
- [Xuan Zhang](https://www.nature.com/articles/s41598-026-71999-w#auth-Xuan-Zhang-Aff1) [1](https://www.nature.com/articles/s41598-026-71999-w#Aff1),
- [Jing Liu](https://www.nature.com/articles/s41598-026-71999-w#auth-Jing-Liu-Aff1) [1](https://www.nature.com/articles/s41598-026-71999-w#Aff1),
- [Tao Zhu](h
### [Open-PMC-18M: A High-Fidelity Large Scale Medical Dataset for Multimodal Representation Learning | MICCAI 2026 - Open Access](https://papers.miccai.org/miccai-2026/0733-Paper2639.html)
# **Open-PMC-18M: A High-Fidelity Large Scale Medical Dataset for Multimodal Representation Learning**

Kitty K. Wong

**## Author(s):**[Baghbanzadeh, Negin](https://papers.miccai.org/miccai-2026/tags#Baghbanzadeh,%20Negin) \|

[Islam, Mohammed Saidul](https://papers.miccai.org/miccai-2026/tags#Islam,%20Mohammed%20Saidul) \|

[Ashkezari, Sajad](https://papers.miccai.org/miccai-2026/tags#Ashkezari,%20Sajad) \|

[Dolatabadi, Elham](https://papers.miccai.org/miccai-2026/tags#Dolatabadi,%20Elham) \|

[Afkanpour, Arash](https://papers.miccai.org/miccai-2026/tags#Afkanpour,%20Arash) \|



* * *

[Paper Info](https://papers.miccai.org/miccai-2026/0733-Paper2639.html#abstract-id) [Reviews](https://papers.miccai.org/miccai-2026/0733-Paper2639.html#review-id) [Author Feedback](https://papers.miccai.org/miccai-2026/0733-Paper2639.html#authorFeedback-id) [Meta-Review](https://papers.miccai.org/miccai-2026/0733-Paper2639.html#metareview-id) [Back to top](https://papers.miccai.org/miccai-2026/0733-Paper2639.html)

* * *

[List of Papers](https://papers.miccai.org/miccai-2026/) [Browse by Subject Areas](https://papers.miccai.org/miccai-2026/categories) [Author List](https://papers.miccai.org/micc

## Stages 4-6 Execution Checklist
- **Stage 4 (Grounding):** Run `evidence.py extract` -> `evidence.py verify --strict` on OA PDFs off-VPN; for paywalled PDFs use Cisco RWTH VPN + NotebookLM (`nlm`) and export only `DOI + verified quote + URL`.
- **Stage 5 (Data Placement):** Keep `MIMIC-IV` / `MIETIC` strictly Mac-only; public `KTAS` / `NHAMCS` / `NHANES` are eligible for Cloud GPUs (Colab -> Kaggle -> Modal $15 floor).
- **Stage 6 (Audit & Gate):** Run `citation-checker` + `journal-pre-submit-gate` before any submission.
