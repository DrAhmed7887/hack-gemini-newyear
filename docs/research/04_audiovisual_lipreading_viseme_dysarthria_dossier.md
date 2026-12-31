# Research Dossier: audio-visual speech recognition dysarthria lip movement viseme articulatory kinematics noisy speech recognition
Date: 2026-12-31 | Generated: 2026-12-31T20:56:36+01:00
Source: cc-research (Tavily + WoS Starter v2 + OpenAlex/EuropePMC + Crossref/Unpaywall)

## Summary
- **Stage 1 Web/Guideline hits (Tavily):** 5
- **Stage 2 Peer-reviewed hits:** 14 deduplicated (WoS total=9)
- **Stage 3 Verified DOIs:** 6 OA · 4 Paywalled (RWTH VPN/Scopus) · 0 Retracted (Blocked)
- **BibTeX:** `2026-12-31_gemini-sayitmyway-audiovisual-lip-visemes.bib`

## Stage 3A: Open-Access Verified Papers (Pull Off-VPN)
- DOI: 10.1109/TNSRE.2023.3262001 | 2023 | *IEEE Transactions on Neural Systems and Rehabilitation Engineering* — Multi-Stage Audio-Visual Fusion for Dysarthric Speech Recognition With Pre-Trained Models -> https://ieeexplore.ieee.org/ielx7/7333/4359219/10081405.pdf
- DOI: 10.1186/s13636-023-00318-2 | 2023 | *EURASIP Journal on Audio, Speech, and Music Processing* — A survey of technologies for automatic Dysarthric speech recognition -> https://asmp-eurasipjournals.springeropen.com/counter/pdf/10.1186/s13636-023-00318-2
- DOI: 10.1371/journal.pone.0287971 | 2023 | *PLoS ONE* — The Dysarthric Expressed Emotional Database (DEED): An audio-visual database in British English -> https://journals.plos.org/plosone/article/file?id=10.1371/journal.pone.0287971&type=printable
- DOI: 10.1109/ACCESS.2026.3737868 | 2026 | *IEEE Access* — From Single Modality to Multimodality in Dysarthric Speech Recognition: A Systematic Scoping Review -> https://doi.org/10.1109/access.2026.3737868
- DOI: 10.1016/j.knosys.2025.114609 | 2025 | *Knowledge-Based Systems* — KGMV-net: Knowledge-guided multi-view network for audio-visual dysarthria severity assessment -> https://doi.org/10.2139/ssrn.5332691
- DOI: 10.1250/ast.36.467 | 2015 | *Nippon Onkyo Gakkaishi/Acoustical science and technology/Nihon Onkyo Gakkaishi* — The use of articulatory movement data in speech synthesis applications: An overview — Application of articulatory movements using machine learning algorithms — -> https://www.jstage.jst.go.jp/article/ast/36/6/36_E156001/_pdf

## Stage 3B / 4B: Paywalled Papers (Pull on Cisco RWTH VPN -> NotebookLM -> Disconnect VPN)
- DOI: 10.1007/s11227-024-06015-x | 2024 | *The Journal of Supercomputing* — A deep learning approach to dysarthric utterance classification with BiLSTM-GRU, speech cue filtering, and log mel spectrograms
- DOI: 10.21437/Interspeech.2019-1536 | 2019 | *Interspeech (USB)* — Exploiting Visual Features Using Bayesian Gated Neural Networks for Disordered Speech Recognition
- DOI: 10.1109/ISCSLP63861.2024.10799983 | 2024 | *International Symposium on Chinese Spoken Language Processing (ISCSLP)* — The Open-Access Mandarin Subacute Stroke Dysarthria Multimodal (MSDM) Database for Intelligent Assessment
- DOI: 10.1109/IC2EM63689.2025.11101176 | 2025 | *International Conference on Electronics, Energy and Measurement (IC2EM)* — Enhancing Dysarthric Speech Intelligibility: A Review of Techniques

## Stage 1: Web & Guideline Leads (Tavily)
- [Close this dialog](https://ieeexplore.ieee.org/document/10081405) — # Introduction
further improve the accuracy of dysarthric speech recognition; 2) in the MAV-HuBERT framework, two fusion stages including the visual information fusion and the audio-visual fusion are as follows: During the first stage the c
- [A survey of technologies for automatic Dysarthric speech recognition | Journal on Audio, Speech, and Music Processing | Springer Nature Link](https://link.springer.com/article/10.1186/s13636-023-00318-2) — # Abstract
Our survey discussed the systems encompassed acoustic modality processing, articulatory movements processing and audio-visual modality fusion processing in the application of recognizing dysarthric speech. Contrary to previous su
- [Advancing Sentence-Level Dysarthric Audio-Visual Speech Recognition via Test-Time Adaptation | 音频研究门户](https://nanless.github.io/audio-research-portal/posts/2026-10-19-advancing-sentence-level-dysarthric-audio-visual-2610-23117) — # 📌 核心摘要
## 👥 作者与机构#

## 📌 核心摘要#

构音障碍句子识别受发音含糊、异常停顿和唇动幅度小影响，单靠音频在未见说话人上退化明显，论文研究无目标说话人标注时如何用音视频互补与测试期无标注样本缓解失配。输入为待识别说话人的同步语音与唇部画面，输出为汉字转写序列，难点是年龄、病因与严重程度差异大且同步句子语料稀缺。论文先以源语音搜索-切分构建句子语料：单调约束保证时序对齐，用滤波器组特征滑动窗算欧氏距离取最小匹配，再经四人一致人工核验，不合格重搜至多三次否
- [Audio-Visual Keyword Spotting for Access Technology in Children with Cerebral Palsy and Speech Impairment](https://www.resna.org/sites/default/files/conference/2019/ACT/Orlandi.html) — # INTRODUCTION
[Recent studies applied lips movement analysis to provide robust and accurate speech recognition methods that can facilitate the use of communication devices based on speech recognition in dysarthric speakers who have a neuro
- [https://www.researchgate.net/publication/369579835_Multi-stage_Audio-Visual_Fusion_for_Dysarthric_Speech_Recognition_with_Pre-trained_Models/download](https://www.researchgate.net/publication/369579835_Multi-stage_Audio-Visual_Fusion_for_Dysarthric_Speech_Recognition_with_Pre-trained_Models/download) — To further improve the accuracy of dysarthric speech recognition, we proposed a Multi-stage AV-HuBERT (MAV-HuBERT) framework by fusing the visual information and acoustic information of the dysarthric speech. During the first stage, we prop

## Stage 1B: Perplexity Sonar Synthesis (`sonar`)
Research on **audio-visual speech recognition for dysarthria** shows that combining **lip movement / visual speech cues** with audio can improve recognition, especially when speech is degraded by articulatory imprecision and noisy or hard-to-understand pronunciation.[1][2][3][4]

Key findings from the literature:

- **Audio-visual fusion helps dysarthric ASR** because visual cues such as **lip movements** provide complementary information when the acoustic signal is unclear.[3][4][5][7]
- A recent review reports that **audio-visual fusion technologies perform better than traditional ASR** for dysarthric speech, though they require more computation and are limited by small datasets.[3]
- The 2024 DAVSR work frames dysarthric audio-visual speech recognition as using **audio plus visual data such as lip movements** to improve robustness when articulatory impairments reduce audio clarity.[4]
- A 2023 IEEE paper on **MAV-HuBERT** found that multi-stage fusion of audio and visual information improved dysarthric speech recognition, with the best results coming from pretraining on mixed data from **LRS3 and UASpeech**.[2]
- A 2025 framework, **ACCESS**, combined multimodal fusion, GAN-based visual augmentation, and semantic correction; it reported up to **48.5% relative WER reduction** for mild dysarthria on UASpeech and a **2.88 percentage point** WER reduction in noisy conditions with its language-model correction setup.[1]
- Visual speech perception studies also show that listeners can benefit from **visual speech information** in dysarthric speech, improving phoneme and word recognition.[7]

On your specific terms:
- **Viseme**: the visual equivalent of a phoneme; in this area, models try to learn how mouth shapes and lip dynamics map to speech units.[3][4][5]
- **Articulatory kinematics**: movement dynamics of the speech articulators; this is relevant because dysarthria affects timing, coordination, and precision of movements, which visual models can partially capture.[3][4][5]
- **Noisy speech recognition**: dysarthric speech is often treated as a noisy/uncertain recognition problem, and multimodal systems are used to improve robustness under degraded conditions.[1][4]

If you want, I can also turn this into:
- a **literature review paragraph**,
- a **search strategy / keyword list**,
- or a **table comparing AV-HuBERT, MAV-HuBERT, ACCESS, and VocalPlan-AV**.


## Stage 1C: Firecrawl Full-Text Excerpts
### [Multi-Stage Audio-Visual Fusion for Dysarthric Speech Recognition With Pre-Trained Models](https://ieeexplore.ieee.org/document/10081405)
# Multi-Stage Audio-Visual Fusion for Dysarthric Speech Recognition With Pre-Trained Models

[PDF](https://ieeexplore.ieee.org/stamp/stamp.jsp?tp=&arnumber=10081405)

DatasetsAvailable

[Chongchong Yu](https://ieeexplore.ieee.org/author/37404661900)[Open Researcher and Contributor Identifier (ORCID)](https://orcid.org/0000-0003-4234-1260); [Xiaosu Su](https://ieeexplore.ieee.org/author/37089796580)[Open Researcher and Contributor Identifier (ORCID)](https://orcid.org/0000-0002-6015-3389); [Zhaopeng Qian](https://ieeexplore.ieee.org/author/37088877767)[Open Researcher and Contributor Identifier (ORCID)](https://orcid.org/0000-0003-0743-0700)

All Authors

Open Access

- Alerts



# Alerts



[Manage Content Alerts](https://ieeexplore.ieee.org/alerts/citation)



Add to Citation Alerts


Under a [Creative Commons License](https://creativecommons.org/licenses/by-nc-nd/4.0/)

* * *

- [Download PDF](https://ieeexplore.ieee.org/stamp/stamp.jsp?tp=&arnumber=10081405)

- Download References
- Request Permissions
- Save to
- Alerts

## Abstract:

Dysarthric speech recognition helps speakers with dysarthria to enjoy better communication. However, collecting dysarthric speech is difficult. T
### [A survey of technologies for automatic Dysarthric speech recognition | Journal on Audio, Speech, and Music Processing | Springer Nature Link](https://link.springer.com/article/10.1186/s13636-023-00318-2)
# A survey of technologies for automatic Dysarthric speech recognition

- Review
- [Open access](https://www.springernature.com/gp/open-science/about/the-fundamentals-of-open-access-and-open-research)
- Published: 11 November 2023

- Volume 2023, article number 48 (2023)

- [Cite this article](https://link.springer.com/article/10.1186/s13636-023-00318-2#citeas)


You have full access to this open access article

[Download PDF](https://link.springer.com/content/pdf/10.1186/s13636-023-00318-2.pdf)

[View saved research](https://link.springer.com/saved-research)

[![](https://media.springernature.com/w72/springer-static/cover-hires/journal/13636?as=webp)EURASIP Journal on Audio, Speech, and Music Processing](https://link.springer.com/journal/13636) [Aims and scope](https://link.springer.com/journal/13636/aims-and-scope) [Submit manuscript](https://submission.springernature.com/new-submission/13636/3)

- [Zhaopeng Qian](https://link.springer.com/article/10.1186/s13636-023-00318-2#auth-Zhaopeng-Qian-Aff1)[ORCID: orcid.org/0000-0003-0743-0700](https://orcid.org/0000-0003-0743-0700)[1](https://link.springer.com/article/10.1186/s13636-023-00318-2#Aff1),
- [Kejing Xiao](https://link.springe

## Stages 4-6 Execution Checklist
- **Stage 4 (Grounding):** Run `evidence.py extract` -> `evidence.py verify --strict` on OA PDFs off-VPN; for paywalled PDFs use Cisco RWTH VPN + NotebookLM (`nlm`) and export only `DOI + verified quote + URL`.
- **Stage 5 (Data Placement):** Keep `MIMIC-IV` / `MIETIC` strictly Mac-only; public `KTAS` / `NHAMCS` / `NHANES` are eligible for Cloud GPUs (Colab -> Kaggle -> Modal $15 floor).
- **Stage 6 (Audit & Gate):** Run `citation-checker` + `journal-pre-submit-gate` before any submission.
