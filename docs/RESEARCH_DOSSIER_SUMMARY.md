# Research dossier summary (cc-research, December 31, 2026)

This summary distills two live `cc-research` runs (Tavily, Perplexity Sonar,
Firecrawl, Web of Science Starter v2, OpenAlex/EuropePMC, and Crossref/Unpaywall)
with **zero retracted papers**.

- **Dossier 1:** `2026-12-31_gemini-hack-health-intended-use-harms.md`
  (38 WoS hits, 13 deduplicated peer-reviewed hits, 7 OA DOIs, 3 paywalled, 0 retracted)
- **Dossier 2:** `2026-12-31_gemini-hack-open-multimodal-datasets.md`
  (223 WoS hits, 13 deduplicated peer-reviewed hits, 9 OA DOIs, 1 paywalled, 0 retracted)

## Key clinical and human-factors evidence (intended use vs. real human use)

1. **AI-enabled medical devices introduce unique human-factors hazards:**
   Probabilistic outputs, limited explainability, and off-label use without
   adequate training drive real-world harm (*NEJM AI* 2026,
   `10.1056/AIpc2501297`; *Journal of Law and the Biosciences* 2024,
   `10.1093/jlb/lsae007`).
2. **Intended user and environment shifts break safety assumptions:** Moving a tool
   from a supervised clinical desk to home patients or caregivers changes how
   errors happen and their clinical consequences (FDA eSTAR / IEC 62366 human
   factors guidance; *Int J Qual Health Care* 2020, `10.1093/intqhc/mzaa103`).
3. **Physical device technique errors persist in routine care:** Poor provider
   demonstration and assessment of device technique (for example, pediatric asthma
   inhalers/spacers) leaves patients using life-saving devices incorrectly
   (*PEDIATRICS* 2011, `10.1542/peds.2010-1206`, PMC3065074).
4. **Foreseeable off-label and out-of-population use:** Regulatory analyses note
   that off-label use and use in vulnerable or unvalidated populations elevate risk
   when evidence is limited (`PMC9998554`, `PMC4165130`, FDA 510(k) intended-use
   guidance).

## Candidate open-access multimodal benchmarks discovered

These datasets surfaced directly from Stage 1 research leads. Verify exact
download availability and license terms before committing a build.

| Dataset / benchmark | Modalities | Core task and safety angle | Source lead |
| --- | --- | --- | --- |
| `ActionEval-MedBench` | 522 screened, de-identified videos | Motor rehabilitation, clinical biomechanics, safety boundaries, and MLLM failure modes | *Scientific Reports* (Sep 19, 2026), `10.1038/s41598-026-71999-w` |
| `UCOPhyRehab++` | Multi-view RGB video, silhouettes, optical flow, segmentation, clinical annotations | Unsupervised rehab exercise errors and secondary-injury risk | Stage 1B Perplexity lead (license/URL to verify) |
| `MedSceneBench` | 306 clips, 795 clinician-annotated clinical issues (video + audio) | Clinical issue discovery, temporal localization, and explanation | Stage 1B Perplexity lead (license/URL to verify) |
| `MM-OR` | RGB-D, audio, speech transcripts, robotic logs, tracking | Operating-room situational awareness and patient safety | Stage 1B Perplexity lead (license/URL to verify) |
| `MiDAS` | Stereo video, robot kinematics, interaction events | Robot-assisted surgical error detection and skill transfer | Stage 1B Perplexity lead (license/URL to verify) |
| `YouTubePD` | Video + images (PD subjects vs healthy controls) | Multimodal Parkinson's disease analysis | NeurIPS 2023 Datasets & Benchmarks |
| `Open-PMC-18M` | Large-scale medical image-text pairs | Medical multimodal retrieval and zero-shot tasks | MICCAI 2026 Open Access |
| `AVE Speech` | Audio + visual + EMG | Multimodal speech recognition benchmark | `10.1109/thms.2025.3585165` (arXiv `2501.16780`) |
| `FedMultimodal` | Multimodal benchmark suite | Robustness / missing-modality evaluation | `10.1145/3580305.3599825` |

## Additional public non-DUA sources

- `openFDA` (`device/event` MAUDE, `device/510k`, `drug/label`, `drug/event` FAERS)
- `ClinicalTrials.gov` API v2
- `PubMed` / `Europe PMC` OA XML
- `WHO` public clinical guidance and `NICE` / `AHA` / `ERC` public technique checklists
