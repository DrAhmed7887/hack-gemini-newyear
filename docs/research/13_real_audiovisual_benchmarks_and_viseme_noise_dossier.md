# Research Dossier: audio-visual speech recognition noise lipreading viseme CREMA-D GRID benchmark
Date: 2027-01-01 | Generated: 2027-01-01T10:04:16+01:00
Source: cc-research (Tavily + WoS Starter v2 + OpenAlex/EuropePMC + Crossref/Unpaywall)

## Summary
- **Stage 1 Web/Guideline hits (Tavily):** 5
- **Stage 2 Peer-reviewed hits:** 14 deduplicated (WoS total=416)
- **Stage 3 Verified DOIs:** 4 OA · 5 Paywalled (RWTH VPN/Scopus) · 0 Retracted (Blocked)
- **BibTeX:** `2027-01-01_audiovisual-speech-noise-cremad-grid-viseme.bib`

## Stage 3A: Open-Access Verified Papers (Pull Off-VPN)
- DOI: 10.1109/TAFFC.2014.2336244 | 2014 | *IEEE Transactions on Affective Computing* — CREMA-D: Crowd-Sourced Emotional Multimodal Actors Dataset -> https://pmc.ncbi.nlm.nih.gov/articles/PMC4313618/pdf/nihms-596618.pdf
- DOI: 10.1007/s10489-014-0629-7 | 2014 | *Applied Intelligence* — Audio-visual speech recognition using deep learning -> https://link.springer.com/content/pdf/10.1007/s10489-014-0629-7.pdf
- DOI: 10.3390/s20010183 | 2019 | *Sensors* — A CNN-Assisted Enhanced Audio Signal Processing for Speech Emotion Recognition -> https://www.mdpi.com/1424-8220/20/1/183/pdf?version=1577527402
- DOI: 10.1109/TETCI.2017.2784878 | 2018 | *IEEE Transactions on Emerging Topics in Computational Intelligence* — Audio-Visual Speech Enhancement Using Multimodal Deep Convolutional Neural Networks -> https://arxiv.org/pdf/1703.10893

## Stage 3B / 4B: Paywalled Papers (Pull on Cisco RWTH VPN -> NotebookLM -> Disconnect VPN)
- DOI: 10.1121/1.2229005 | 2006 | *The Journal of the Acoustical Society of America* — An audio-visual corpus for speech perception and automatic speech recognition
- DOI: 10.1121/1.1907309 | 1954 | *The Journal of the Acoustical Society of America* — Visual Contribution to Speech Intelligibility in Noise
- DOI: 10.1038/264746a0 | 1976 | *Nature* — Hearing lips and seeing voices
- DOI: 10.1109/6046.865479 | 2000 | *IEEE Transactions on Multimedia* — Audio-visual speech modeling for continuous speech recognition
- DOI: 10.1080/14992020500057244 | 2005 | *International Journal of Audiology* — Cognitive performance and perceived effort in speech processing tasks: effects of different noise backgrounds in normal-hearing and hearing-impaired subjects Desempeño cognitivo y percepción del esfuerzo en tareas de procesamiento del lenguaje: Efectos de las diferentes condiciones de fondo en sujetos normales e hipoacúsicos

## Stage 1: Web & Guideline Leads (Tavily)
- [576-4176-4182](https://thegrenze.com/download/eyJpdiI6ImR5NU15SDB5Tkg1L0FYSkZZNFJRZUE9PSIsInZhbHVlIjoiN0dGeThtRkgxTE5lRW15SDZNSWdDT2xzbG1zb0ZsRTl2dEJvRmRlREV3VU5KQnVhdEhpd1FqeVNGS1BEdDNRL01WQ08wTDJ1MnZoMVVYeUw3S3hnUnc9PSIsIm1hYyI6ImNhOGU4ZDQ1YjIwOGJhYzExOGViNjY4NTZhMWJjNTAzNzIwMGFkZDExYjIxYzYxYzEyYmZmYTQ2ODFjMTU1NjgiLCJ0YWciOiIifQ==) — # Multimodal Speech Recognition: Enhancing Real-Time Lip Reading with Audio-Visual Fusion
The system’s potential for real-time deployment is validated through experiments on benchmark datasets Grammar-based Recognition of Isolated Digits (G
- [Viseme](https://viseme.github.io) — # Viseme Improving the accuracy of speech to text recognition through the use of lip reading
## Inspiration
Our main goal for Viseme is to assist those who are deaf or hearing impaired to better understand and communicate with those around 
- [[1803.04840] Resource Aware Design of a Deep Convolutional-Recurrent Neural Network for Speech Recognition Through Audio-Visual Sensor Fusion](https://ar5iv.labs.arxiv.org/html/1803.04840) — # 1 Introduction
A common approach is to first generate feature vectors from video frames, which are then processed by a Hidden Markov Model (HMM). Lan et al \ take this approach and compare several feature extraction techniques, such as Ac
- [matbee/whisper-to-vad · Hugging Face](https://huggingface.co/matbee/whisper-to-vad) — # Whisper → V/A/D Regressor
## ⭐ New: `ridge_l12_neutral`, cross-corpus model (2026-10-15)
`ridge.onnx` was trained and tested on CREMA-D only. On speech from other corpora it gets arousal roughly right, but scores everything, including hap
- [A Shared Data Processing Workflow for Benchmarking Audio-Visual Speech Recognition Beyond LRS Datasets](https://www.isca-archive.org/avsp_2026/jain26_avsp.pdf) — # A Shared Data Processing Workflow for Benchmarking Audio-Visual Speech Recognition Beyond LRS Datasets
## 1. Introduction
This includes LRS2  and LRS3  for English broadcast and TED-style sentences, GRID  and TCD-TIMIT  for controlled lab

## Stage 1B: Perplexity Sonar Synthesis (`sonar`)
If your query is about **audio-visual speech recognition (AVSR)**, **noise-robust lipreading**, **visemes**, and whether **CREMA-D** or **GRID** are used as benchmarks, the short answer is: **GRID is a standard lipreading/VSR benchmark, while CREMA-D is more often used for emotion recognition than as a primary AVSR benchmark**.[9][10] AVSR combines audio and visual cues to improve recognition in noisy conditions, and several recent papers emphasize that visual speech information can compensate when audio is degraded or unavailable.[1][4][9]

**Key points**
- **Visemes** are the visual units of speech, roughly the visual counterparts of phonemes; recent AVSR work uses viseme-phoneme mapping to improve robustness under noise.[1][2]
- **Noise-robust AVSR** is a well-studied setting, with strong recent results on datasets such as **LRS2** and **LRS3**, and earlier benchmark work also used datasets like **NTCD-TIMIT** and **TCD-TIMIT** for audio-visual phoneme/viseme recognition.[1][3][5]
- **GRID** is explicitly described as one of the popular benchmark datasets for visual speech recognition and lipreading, alongside LRS2 and LRS3.[9][10]
- **CREMA-D** does not appear in the provided results as a core AVSR benchmark; the evidence here is thin for using it as a standard dataset for lipreading or viseme-based AVSR, so the safest classification is **primarily emotion-recognition-oriented**, not a canonical AVSR benchmark.

**How these terms fit together**
- **Lipreading / visual speech recognition (VSR)** focuses on recognizing speech from mouth movements alone.[6][8][9]
- **Audio-visual speech recognition (AVSR)** fuses video and audio to improve recognition, especially in noise.[1][4][7][9]
- **Viseme-based methods** try to map visual mouth shapes to speech units, addressing ambiguity in visual speech perception.[1][8]
- **Benchmark datasets** commonly used in this area include **GRID**, **LRS2**, **LRS3**, **TCD-TIMIT**, and **NTCD-TIMIT**.[3][5][9][10]

**If you want to position a paper or project**
- Use **GRID** if you need a well-known benchmark for controlled lipreading/VSR.[9][10]
- Use **LRS2/LRS3** if you need large-scale, in-the-wild sentence-level AVSR/VSR evaluation.[1][9]
- Use **CREMA-D** only if your task is emotion-related audiovisual analysis or if you have a specific reason to treat it as a speech-visual dataset; based on the provided evidence, 

## Stage 1C: Firecrawl Full-Text Excerpts
### [Microsoft Word - 576-4176-4182](https://thegrenze.com/download/eyJpdiI6ImR5NU15SDB5Tkg1L0FYSkZZNFJRZUE9PSIsInZhbHVlIjoiN0dGeThtRkgxTE5lRW15SDZNSWdDT2xzbG1zb0ZsRTl2dEJvRmRlREV3VU5KQnVhdEhpd1FqeVNGS1BEdDNRL01WQ08wTDJ1MnZoMVVYeUw3S3hnUnc9PSIsIm1hYyI6ImNhOGU4ZDQ1YjIwOGJhYzExOGViNjY4NTZhMWJjNTAzNzIwMGFkZDExYjIxYzYxYzEyYmZmYTQ2ODFjMTU1NjgiLCJ0YWciOiIifQ==)
*Grenze International Journal of Engineering and Technology, January Issue*

# Multimodal Speech Recognition: Enhancing Real-Time Lip Reading with Audio-Visual Fusion

S. Sangeetha Mariammal, S. Saranya, K. Harsida, M. Rashmika, K. Shiyamala Devi, and Chime Tsomo Khamba — Coimbatore Institute of Technology

***Abstract*— Lip-reading systems, or Visual Speech Recognition (VSR), have become an essential** **area of research in the context of automatic speech recognition, particularly in noisy** **environments or when audio is unavailable. However, traditional visual-only lip-reading models** **face significant challenges due to viseme confusion, where similar-looking mouth shapes lead to** **difficulties in distinguishing between phonemes. Additional factors, such as v
### [Viseme](https://viseme.github.io)
# Viseme   Improving the accuracy of speech to text recognition through the use of lip reading

### Inspiration

Our main goal for Viseme is to assist those who are deaf or hearing impaired to better understand and communicate with those around them. Although speech-to-text recognition software already exists, its inability to recognize speech in loud noise conditions limits its effectiveness. By augmenting existing speech recognition systems with lip reading, Viseme transcends these constraints and provides more accurate predictions than ordinary speech-to-text solutions.


### What it does

Viseme uses the standard HTML5 Voice Recognition API for basic speech-to-text functionality. When ambient noise exceeds the threshold where voice recognition becomes no longer accurate, Viseme switches to device camera for lip reading. The video is streamed to Viseme machine learning engine running a neural network; recognized text is sent back to the frontend to be displayed as subtitles. Once the noise level drops, the system reverts back to audio-only speech-to-text recognition.


### How we built it

The machine learning engine driving Viseme is trained on speakers pronouncing sets of most

## Benchmark Corpus Licensing & Grounding Notes
- **CREMA-D (`Cao et al., IEEE TAC 2014`, DOI `10.1109/TAFFC.2014.2336244`, PMC4313618):** Open Database License (`ODbL v1.0`) + Database Contents License (`DbCL v1.0`); 91 adult actors speaking 12 everyday English sentences with synchronized 30-FPS RGB video and audio.
- **GRID Audio-Visual Corpus (`Cooke et al., JASA 2006`, DOI `10.1121/1.2229005`, Zenodo `3625687`):** Creative Commons Attribution 4.0 (`CC BY 4.0`); 34 adult speakers, 1,000 structured 6-word command utterances per speaker (`command + color + preposition + letter + digit + adverb`) enabling controlled inter-viseme vs. intra-viseme (`/b, p, m/`) minimal-pair evaluation.
- **Foundational AVSR & Viseme Theory:** `Sumby & Pollack (1954)` (`10.1121/1.1907309`) established visual lip contribution to speech intelligibility in noise; `McGurk & MacDonald (1976)` (`10.1038/264746a0`) demonstrated cross-modal audio-visual phonetic conflict.
