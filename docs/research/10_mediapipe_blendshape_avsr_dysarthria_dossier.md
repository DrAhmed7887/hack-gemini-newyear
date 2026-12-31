# Research Dossier: MediaPipe FaceLandmarker blendshapes audio-visual speech recognition dysarthria lip kinematics viseme disambiguation
Date: 2027-01-01 | Generated: 2027-01-01T00:39:01+01:00
Source: cc-research (Tavily + WoS Starter v2 + OpenAlex/EuropePMC + Crossref/Unpaywall)

## Summary
- **Stage 1 Web/Guideline hits (Tavily):** 5
- **Stage 2 Peer-reviewed hits:** 0 deduplicated (WoS total=0)
- **Stage 3 Verified DOIs:** 4 OA · 6 Paywalled (RWTH VPN/Scopus) · 0 Retracted (Blocked)
- **BibTeX:** `2027-01-01_mediapipe-blendshape-avsr-dysarthria.bib`

## Stage 3A: Open-Access Verified Papers (Pull Off-VPN)
- DOI: 10.1016/j.specom.2017.07.001 | 2017 | *Speech Communication* — Phoneme-to-viseme mappings: the good, the bad, and the ugly -> https://ueaeprints.uea.ac.uk/id/eprint/64350/1/Accepted_manuscript.pdf
- DOI: 10.1109/access.2020.3026579 | 2020 | *IEEE Access* — Silent Speech Interfaces for Speech Restoration: A Review -> https://ieeexplore.ieee.org/ielx7/6287639/8948470/09205294.pdf
- DOI: 10.1109/tnsre.2021.3076778 | 2021 | *IEEE Transactions on Neural Systems and Rehabilitation Engineering* — Speech Vision: An End-to-End Deep Learning-Based Dysarthric Automatic Speech Recognition System -> https://ieeexplore.ieee.org/ielx7/7333/9363468/09419963.pdf
- DOI: 10.1109/tnsre.2022.3169814 | 2022 | *IEEE Transactions on Neural Systems and Rehabilitation Engineering* — Automated Dysarthria Severity Classification: A Study on Acoustic Features and Deep Learning Techniques -> https://ieeexplore.ieee.org/ielx7/7333/9695946/09762324.pdf

## Stage 3B / 4B: Paywalled Papers (Pull on Cisco RWTH VPN -> NotebookLM -> Disconnect VPN)
- DOI: 10.1007/s10579-011-9145-0 | 2011 | *Language Resources and Evaluation* — The TORGO database of acoustic and articulatory speech from speakers with dysarthria
- DOI: 10.1044/jshd.5404.482 | 1989 | *Journal of Speech and Hearing Disorders* — Toward Phonetic Intelligibility Testing in Dysarthria
- DOI: 10.1109/jra.1987.1087109 | 1987 | *IEEE Journal on Robotics and Automation* — A versatile camera calibration technique for high-accuracy 3D machine vision metrology using off-the-shelf TV cameras and lenses
- DOI: 10.1109/tassp.1985.1164550 | 1985 | *IEEE Transactions on Acoustics, Speech, and Signal Processing* — Speech enhancement using a minimum mean-square error log-spectral amplitude estimator
- DOI: 10.1109/89.928915 | 2001 | *IEEE Transactions on Speech and Audio Processing* — Noise power spectral density estimation based on optimal smoothing and minimum statistics
- DOI: 10.1109/34.927467 | 2001 | *IEEE Transactions on Pattern Analysis and Machine Intelligence* — Active appearance models

## Stage 1: Web & Guideline Leads (Tavily)
- [litert-community/MediaPipe-FaceLandmarker · Hugging Face](https://huggingface.co/litert-community/MediaPipe-FaceLandmarker) — # MediaPipe Face Landmarker
1. `face_detector.tflite`: BlazeFace short-range detector (`[1, 128, 128, 3]` RGB input).
2. `face_landmarks_detector.tflite`: FaceMesh V2 model (`[-1, 256, 256, 3]` RGB input) outputting 478 3D face/iris landmar
- [10.2 얼굴 인식과 얼굴 메시 - 안드로이드 온디바이스 AI 실전 가이드](https://wikidocs.net/336128) — # 10.2 얼굴 인식과 얼굴 메시
## Face Detection vs Face Landmarker 차이
MediaPipe는 얼굴 관련 두 가지 태스크를 제공합니다.
| 구분 | Face Detection | Face Landmarker |
|---|---|---|
| 기능 | 얼굴 위치(바운딩 박스) + 6개 키포인트 | 478개 랜드마크 + Blendshapes |
| 속도 | 빠름 | 상대적으로 느림 |
| 모델 크기 
- [FaceLandmarker — 478 face points + blendshapes in your browser · Web AI Showcase](https://paulkinlan.github.io/web-ai-showcase/models/face-landmarker) — face-landmark-detection · vision · MediaPipe · ~4 MB

MediaPipe's FaceLandmarker finds a face in an image or video and returns a dense 478-point mesh, plus 52 blendshape coefficients — ARKit-style expression channels like `jawOpen`, `mouthS
- [What is MediaPipe Face Mesh? Face detection, pose, and how MediaPipe works](https://pranjulrathour.github.io/mediapipe-face-mesh-pose) — # What is MediaPipe Face Landmarker?
Face Landmarker is the current MediaPipe task for face landmarks. It outputs 478 3D landmarks per face, including iris points, plus optional blendshape scores describing expressions, such as smiles or ey
- [FaceLandmarker in mediapipe - Rust](https://docs.rs/mediapipe/latest/mediapipe/struct.FaceLandmarker.html) — # Implementations§
## More examples
24 b.top(), 25 b.width(), 26 b.height(), 27 face.keypoints.len(), 28 ); 29 // Keypoints are normalized; the box is in pixels. The type system makes 30 // you convert rather than silently comparing the two

## Stage 1B: Perplexity Sonar Synthesis (`sonar`)
MediaPipe **FaceLandmarker** provides the core visual signal you would use for **lip kinematics** and **viseme disambiguation** because it returns **478 3D face landmarks** plus optional **52 blendshape scores** that encode facial expression and mouth/jaw movement.[1][3][7] It is *not* a speech recognizer by itself; for **audio-visual speech recognition (AVSR)**, the usual setup is to combine these visual features with an audio ASR model or use a task such as **Audio Transcriber** for the speech side.[2]

How the pieces fit together:

- **FaceLandmarker landmarks**: useful for measuring mouth shape over time, including lip aperture, corner spread, jaw opening, and related geometric cues.[1][3]
- **FaceLandmarker blendshapes**: useful as compact expression features; Google documents them as 52 facial expression coefficients, with examples like `jawOpen` and blink-related channels.[1][7]
- **Lip kinematics**: you can derive temporal trajectories from landmark motion or use blendshape time series as a higher-level proxy for articulation dynamics.[1][3]
- **Viseme disambiguation**: the visual stream helps separate acoustically similar phonemes that look different on the lips, but the provided sources do not claim that FaceLandmarker alone performs viseme classification or AVSR end-to-end.[1][2][3]
- **Dysarthria**: I found no source here showing a validated dysarthria-specific FaceLandmarker pipeline; any use for dysarthric speech would be an application-level inference rather than a documented built-in capability. **unknown**.[1][2][3]

Practical interpretation of your keyword cluster:

- If you want **facial motion features**, FaceLandmarker is directly relevant.[1][3]
- If you want **speech recognition**, you need an audio model or AVSR system in addition to FaceLandmarker.[2]
- If you want **speech production analysis** for dysarthria, FaceLandmarker can supply mouth-motion measurements, but the evidence provided does not show clinical validation for that use. **unknown**.[1][3][6]

Sources:
- Google MediaPipe Face Landmarker documentation: 478 landmarks, optional 52 blendshapes, facial transformation matrices.[1][3][7]
- Google MediaPipe agents guidance: Face Landmarker for gesture/head-pose navigation and expression-driven characters; Audio Transcriber for speech-to-text tasks.[2]

## Stage 1C: Firecrawl Full-Text Excerpts
### [litert-community/MediaPipe-FaceLandmarker · Hugging Face](https://huggingface.co/litert-community/MediaPipe-FaceLandmarker)
# [![](https://cdn-avatars.huggingface.co/v1/production/uploads/5ee800f4464d0272c8b245aa/kCoKIA8B5X17eorOJkeAf.webp)](https://huggingface.co/litert-community)  [litert-community](https://huggingface.co/litert-community)  /      [MediaPipe-FaceLandmarker](https://huggingface.co/litert-community/MediaPipe-FaceLandmarker)

[Keypoint Detection](https://huggingface.co/models?pipeline_tag=keypoint-detection) [MediaPipe](https://huggingface.co/models?library=mediapipe) [LiteRT](https://huggingface.co/models?library=litert) [LiteRT](https://huggingface.co/models?library=tflite) [on-device](https://huggingface.co/models?other=on-device) [android](https://huggingface.co/models?other=android) [ios](https://huggingface.co/models?other=ios) [web](https://huggingface.co/models?other=web) [python](https://huggingface.co/models?other=python) [flutter](https://huggingface.co/models?other=flutter) [face-landmarks](https://huggingface.co/models?other=face-landmarks) [face-mesh](ht
### [
            
    10.2 얼굴 인식과 얼굴 메시 - 안드로이드 온디바이스 AI 실전 가이드

        ](https://wikidocs.net/336128)
# 10.2 얼굴 인식과 얼굴 메시

## 10.2 얼굴 인식과 얼굴 메시

이 절에서는 MediaPipe FaceLandmarker를 사용하여 실시간으로 얼굴의 478개 랜드마크를 감지하고 화면에 메시 형태로 시각화하는 앱을 구현합니다. AR 필터, 졸음 감지, 표정 인식 등 다양한 응용에 활용할 수 있습니다.

### Face Detection vs Face Landmarker 차이

MediaPipe는 얼굴 관련 두 가지 태스크를 제공합니다.

| 구분 | Face Detection | Face Landmarker |
| --- | --- | --- |
| 기능 | 얼굴 위치(바운딩 박스) \+ 6개 키포인트 | 478개 랜드마크 + Blendshapes |
| 속도 | 빠름 | 상대적으로 느림 |
| 모델 크기 | 작음 | 큼 |
| 사용 목적 | 얼굴 유무 확인, 추적 | AR 필터, 표정 분석, 3D 얼굴 모델링 |

단순히 얼굴이 있는지 감지하거나 얼굴 위치만 필요하면 Face Detection을, 얼굴의 세밀한 형태가 필요하면 Face Landmarker를 사용합니다.

### 478개 얼굴 랜드마크

MediaPipe FaceLandmarker는 얼굴의 478개 지점을 3D 좌표(x, y, z)로 추적합니다.

```diff
주요 랜드마크 구역:
- 0~16:   얼굴 윤곽 (Oval)
- 17~21:  왼쪽 눈썹
- 22~26:  오른쪽 눈썹
- 27~35:  코 다리
- 36~41:  왼쪽 눈
- 42~47:  오른쪽 눈
- 48~67:  입술 외곽
- 68~87:  입술 내곽
- 88~477: 얼굴 메시 내부 포인트
```

x, y는 이미지 너비/높이에 대한 정규화 좌표(0.0~1.0)이고, z는 깊이(카메라로부터의 상대 거리)입니다.

### Blendshapes

Blendshapes는 52개의 얼굴 표정 계수입니다. 각 값이 0.0(표정 없음)~1.0(최대 표정) 사이로, 눈 깜빡임, 미소, 눈썹 움직임 등을 수치로 표현합니다.

```diff
주요 Blendshape 예시:
- eyeBlinkLeft / eyeBlinkRight: 눈 깜빡임 (졸음 감지에 활용)
- mouthSmileLeft / mouthSmileRight: 미소
- browDownLeft / browDownRight: 눈썹 찌푸림
- jawOpen: 입 벌림
- cheekPuff: 볼 부풀리기
```

### 모

## Stages 4-6 Execution Checklist
- **Stage 4 (Grounding):** Run `evidence.py extract` -> `evidence.py verify --strict` on OA PDFs off-VPN; for paywalled PDFs use Cisco RWTH VPN + NotebookLM (`nlm`) and export only `DOI + verified quote + URL`.
- **Stage 5 (Data Placement):** Keep `MIMIC-IV` / `MIETIC` strictly Mac-only; public `KTAS` / `NHAMCS` / `NHANES` are eligible for Cloud GPUs (Colab -> Kaggle -> Modal $15 floor).
- **Stage 6 (Audit & Gate):** Run `citation-checker` + `journal-pre-submit-gate` before any submission.


---

## Addendum: Peer-Reviewed Audio-Visual Dysarthria Literature (WoS + OpenAlex + Crossref)

# Research Dossier: audio-visual speech recognition dysarthria lip reading
Date: 2027-01-01 | Generated: 2027-01-01T00:41:00+01:00
Source: cc-research (Tavily + WoS Starter v2 + OpenAlex/EuropePMC + Crossref/Unpaywall)

## Summary
- **Stage 1 Web/Guideline hits (Tavily):** 5
- **Stage 2 Peer-reviewed hits:** 14 deduplicated (WoS total=9)
- **Stage 3 Verified DOIs:** 5 OA · 5 Paywalled (RWTH VPN/Scopus) · 0 Retracted (Blocked)
- **BibTeX:** `2027-01-01_audiovisual-speech-recognition-dysarthria-lip.bib`

## Stage 3A: Open-Access Verified Papers (Pull Off-VPN)
- DOI: 10.1016/j.specom.2017.07.001 | 2017 | *Speech Communication* — Phoneme-to-viseme mappings: the good, the bad, and the ugly -> https://ueaeprints.uea.ac.uk/id/eprint/64350/1/Accepted_manuscript.pdf
- DOI: 10.1109/TNSRE.2023.3262001 | 2023 | *IEEE Transactions on Neural Systems and Rehabilitation Engineering* — Multi-Stage Audio-Visual Fusion for Dysarthric Speech Recognition With Pre-Trained Models -> https://ieeexplore.ieee.org/ielx7/7333/4359219/10081405.pdf
- DOI: 10.1186/s13636-023-00318-2 | 2023 | *EURASIP Journal on Audio, Speech, and Music Processing* — A survey of technologies for automatic Dysarthric speech recognition -> https://asmp-eurasipjournals.springeropen.com/counter/pdf/10.1186/s13636-023-00318-2
- DOI: 10.1371/journal.pone.0287971 | 2023 | *PLoS ONE* — The Dysarthric Expressed Emotional Database (DEED): An audio-visual database in British English -> https://journals.plos.org/plosone/article/file?id=10.1371/journal.pone.0287971&type=printable
- DOI: 10.1109/ACCESS.2026.3737868 | 2026 | *IEEE Access* — From Single Modality to Multimodality in Dysarthric Speech Recognition: A Systematic Scoping Review -> https://doi.org/10.1109/access.2026.3737868

## Stage 3B / 4B: Paywalled Papers (Pull on Cisco RWTH VPN -> NotebookLM -> Disconnect VPN)
- DOI: 10.1007/s10579-011-9145-0 | 2011 | *Language Resources and Evaluation* — The TORGO database of acoustic and articulatory speech from speakers with dysarthria
- DOI: 10.1044/jshd.5404.482 | 1989 | *Journal of Speech and Hearing Disorders* — Toward Phonetic Intelligibility Testing in Dysarthria
- DOI: 10.1007/s11227-024-06015-x | 2024 | *The Journal of Supercomputing* — A deep learning approach to dysarthric utterance classification with BiLSTM-GRU, speech cue filtering, and log mel spectrograms
- DOI: 10.21437/Interspeech.2019-1536 | 2019 | *Interspeech (USB)* — Exploiting Visual Features Using Bayesian Gated Neural Networks for Disordered Speech Recognition
- DOI: 10.1109/ISCSLP63861.2024.10799983 | 2024 | *International Symposium on Chinese Spoken Language Processing (ISCSLP)* — The Open-Access Mandarin Subacute Stroke Dysarthria Multimodal (MSDM) Database for Intelligent Assessment

## Stage 1: Web & Guideline Leads (Tavily)
- [Audio-Visual Keyword Spotting for Access Technology in Children with Cerebral Palsy and Speech Impairment](https://www.resna.org/sites/default/files/conference/2019/ACT/Orlandi.html) — # INTRODUCTION
[Recent studies applied lips movement analysis to provide robust and accurate speech recognition methods that can facilitate the use of communication devices based on speech recognition in dysarthric speakers who have a neuro
- [Evaluating VLMs for Lip Reading Under Dysarthric Speech and Facial Illumination Changes](https://vilama-workshop.github.io/ViLaMA%20CRS/18_VLMs_Dysarthric_Lip_Reading.pdf) — # Evaluating VLMs for Lip Reading Under Dysarthric Speech and Facial Illumination Changes
## Hardik Agrawal
### Frontier VLMs
84.71% 71.98%
Multi-frame Visual-language WER WER sequence Transformer logic Low Light, abnormal lip motion

Figur
- [Close this dialog](https://ieeexplore.ieee.org/document/10081405) — # Introduction
The pre-trained audio-visual fusion models based on self-supervised learning put forward in recent years, for instance AV-HuBERT (javascript:void()), substantially improve the accuracy of lip reading and acoustic fusion. In t
- [A Robust and Integrated Speech Recognition Tool for Dysarthria Patients Using Lip Movement Recognition | Engineering, Technology & Applied Science Research](https://etasr.com/index.php/ETASR/article/view/17799) — # A Robust and Integrated Speech Recognition Tool for Dysarthria Patients Using Lip Movement Recognition
## Abstract
Dysarthria speech is intelligible and poses an arduous challenge for voice recognition systems developed based on speech si
- [ETASR_V16_N3_pp-35660-35669](https://pdfs.semanticscholar.org/08bc/37cefa190e7f1940c5ab46b22f0aca6fa1aa.pdf) — # Movement Recognition
## ABSTRACT
This study presents a model based on lip movement recognition and transfer learning to develop a robust speech recognition tool for patients with dysarthria. Lip recognition is based on a 3D Convolutional 

## Stage 1B: Perplexity Sonar Synthesis (`sonar`)
Audio-visual speech recognition for **dysarthria** uses **lip reading / visual speech cues** alongside audio to improve recognition when articulation is impaired; the literature consistently frames visual information as a complementary signal that can help overcome unclear acoustics.[2][3][4] Studies and surveys report that **audio-visual fusion generally outperforms traditional audio-only ASR** for dysarthric speech, although it is limited by the scarcity of synchronized audio-visual data and the extra compute needed to train these models.[3]

- A recent survey reports that audio-visual fusion technologies perform better than traditional ASR for dysarthric speech, while noting data and compute limitations.[3]
- A 2023-style AV-HuBERT fusion approach for dysarthric speech recognition showed that multi-stage fusion can improve results, and the best model was pretrained on mixed LRS3 and UASpeech data.[2]
- A newer framework combined **Whisper + AV-HuBERT**, GAN-based visual augmentation, and LLM semantic correction, reducing word error rate substantially on UASpeech in the reported experiments.[1]
- Another recent paper on sentence-level dysarthric AVSR found that **test-time adaptation** improved character error rate for unseen pathological speakers.[4]
- Experimental perceptual work also found that adding visual speech information improved recognition of dysarthric speech in both phoneme and word recognition tasks.[7]

If you mean **“what is the state of the art?”**, the current direction is toward **multimodal fusion**, **visual data augmentation**, and **robust adaptation methods** such as test-time adaptation or semantic correction layers.[1][4][5]

If you mean **“what should I look for in papers?”**, the key terms are **DAVSR** (dysarthric audio-visual speech recognition), **AV-HuBERT**, **lip reading**, **multimodal fusion**, **speaker-independent evaluation**, and **cross-dataset generalization**.[2][3][4]

Sources:
- [1] https://pubmed-d.ncbi.nlm.nih.gov/43204554/
- [2] https://ieeexplore.ieee.org/document/10081405/
- [3] https://d-nb.info/1317646975/34
- [4] https://arxiv.org/html/2610.23117
- [5] https://doi.org/10.1007/978-3-032-37867-5_19
- [7] https://pubmed.ncbi.nlm.nih.gov/25786958/

## Stage 1C: Firecrawl Full-Text Excerpts
### [Audio-Visual Keyword Spotting for Access Technology in Children with Cerebral Palsy and Speech Impairment](https://www.resna.org/sites/default/files/conference/2019/ACT/Orlandi.html)
Audio-Visual Keyword Spotting for Access Technology in Children with Cerebral Palsy and Speech Impairment



Silvia Orlandi1,Jiaqi Huang\*1,2, Josh McGillivray\*1,3, Fanny Hotzé1, Leslie Mumford1, Tom Chau1,2

1 _Holland Bloorview Kids Rehabilitation Hospital,_ 2 _University of Toronto, 3McMaster University,_\* _These authors equally contributed_

# INTRODUCTION

Cerebral palsy (CP) is the most common cause of physical disability in children with a prevalence estimated between 2 and 3.5 per 1000 live births \[1\]. CP is a range of non‐progressive movement and posture disorders resulting from an injury to the developing brain occurring before, during or up to two years after birth \[2\].

Children with CP and complex communication needs (CCN) may have difficulty manipulating common interface devices due to limited voluntary muscle control and reduced muscle tone \[3\]. One way to help these children to interact meaningfully with their environment is by providing them with an access technology (AT) that improves their communication ability and promotes meaningful participation and engagement. An AT is a form of assistive technology whose key purpose is to translate a user's intention
### [Evaluating VLMs for Lip Reading Under Dysarthric Speech and Facial Illumination Changes](https://vilama-workshop.github.io/ViLaMA%20CRS/18_VLMs_Dysarthric_Lip_Reading.pdf)
# Evaluating VLMs for Lip Reading Under Dysarthric Speech and Facial Illumination Changes

Dilip Parmar<sup>†</sup>
Aniket Saha<sup>†</sup>
Perception and Intelligence Lab
Department of Electrical Engineering
Indian Institute of Technology Kanpur

India

Vivek Kumar
Alok Sharma
Chirag Bhatia
Hardik Agrawal
Samsung Research Institute Noida
India

Anisha Raj
Tushar Sandhan
Perception and Intelligence Lab
Department of Electrical Engineering
Indian Institute of Technology Kanpur

{pdilip25, aniketsa21, anisharaj25, sandhan}@iitk.ac.in
{vivek.k2, sharma.alok, c.bhatia, h4.agrawal}@samsung.com

India

Healthy & Normal
Studio-grad Lighting

Standard Mouth ROI

**Specialized VSR**
**Auto-AVSR**
**3D-ResNet**
visual front-end
**Conformer**
sequence encoder

**CORE FINDINGS & ERROR SCALE**
**Healthy: LRS-3 Benchmark**
**19.1% WER**

**Frontier VLMs**
**Gemini (Hydrogen / Neon)**
**Multi-frame** sequence
**Visual-language** Transformer logic

**Clinical: UASpeech Benchmark**
**Gemini Hydrogen**
**Gemini Neon**
**84.71%**
WER
**71.98%**
**WER**

Dysartric and Adverse
Low Light, abnormal lip motion

Figure 1: Visual speech breakdown. Published visual-only Auto-AVSR results report 19.1% WER on 

## Stages 4-6 Execution Checklist
- **Stage 4 (Grounding):** Run `evidence.py extract` -> `evidence.py verify --strict` on OA PDFs off-VPN; for paywalled PDFs use Cisco RWTH VPN + NotebookLM (`nlm`) and export only `DOI + verified quote + URL`.
- **Stage 5 (Data Placement):** Keep `MIMIC-IV` / `MIETIC` strictly Mac-only; public `KTAS` / `NHAMCS` / `NHANES` are eligible for Cloud GPUs (Colab -> Kaggle -> Modal $15 floor).
- **Stage 6 (Audit & Gate):** Run `citation-checker` + `journal-pre-submit-gate` before any submission.
