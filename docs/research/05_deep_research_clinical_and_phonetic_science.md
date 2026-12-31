# 05 · Deep Research — Clinical Epidemiology & Phonetic / Viseme Science

**Project:** Say It My Way (Audio + 30-FPS Lip-Movement Edition)  
**Scope:** Primary-source clinical harm data, articulatory phonetics & 30-FPS viseme science, and competitive differentiation matrix. Every statistic, DOI, and PMID comes from primary sources checked December 31, 2026; unverified details are explicitly flagged in **Section 4**.

---

## 1. Clinical Epidemiology & Bedside Harm of Communication Breakdown

Cognitively intact patients with motor speech impairment face both high prevalence across neurological and critical-care cohorts and elevated, preventable bedside harm when care teams cannot parse their intended message.

### 1.1 Prevalence Across Target Motor Speech Populations

| Condition / Setting | Prevalence / Progression Estimate | Primary / Systematic Source |
| --- | --- | --- |
| Post-stroke dysarthria (acute) | **12%–50%** (up to **52%** in large national inpatient SSNAP audit, often co-occurring with aphasia) | Mitchell et al., *Aphasiology*, [DOI: 10.1080/02687038.2020.1759772](https://doi.org/10.1080/02687038.2020.1759772) |
| Post-stroke dysarthria (persistent, 3–6 mo) | **20%–27%** residual dysarthria | Chiaramonte & Vecchio, [PMID: 32818305](https://pubmed.ncbi.nlm.nih.gov/32818305/) / [DOI: 10.1002/pmrj.12469](https://doi.org/10.1002/pmrj.12469); [PMID: 32519528](https://pubmed.ncbi.nlm.nih.gov/32519528/) |
| Parkinson's disease (hypokinetic dysarthria) | **70%–90%** over disease course | Yuan et al., *Eur J Neurol*, [PMID: 32808703](https://pubmed.ncbi.nlm.nih.gov/32808703/); Muñoz-Vigueras et al., *Clin Rehabil*, [PMID: 33233932](https://pubmed.ncbi.nlm.nih.gov/33233932/) |
| ALS | **80%–100%** eventually develop significant mixed spastic-flaccid dysarthria progressing toward anarthria | Green et al. (2013), *ALS & FTD*, [PMID: 23898888](https://pubmed.ncbi.nlm.nih.gov/23898888/) |
| Cerebral palsy (developmental dysarthria) | **30%–75%** depending on subtype | Clinical review range (meta-analysis DOI flagged in Section 4) |
| ICU ventilated / post-extubation / voiceless | Awake patients temporarily voiceless due to airway hardware | Happ (2001), [PMID: 11759552](https://pubmed.ncbi.nlm.nih.gov/11759552/); Happ et al. (2015), [PMID: 25455613](https://pubmed.ncbi.nlm.nih.gov/25455613/) |

### 1.2 Documented Patient Safety Harms

- **3x higher risk of preventable adverse events:** Bartlett et al. (2008), *CMAJ*, 178(12):1555–1562, found hospital patients with communication problems faced an **adjusted OR = 3.00** for preventable adverse events ([PMID: 18519903](https://pubmed.ncbi.nlm.nih.gov/18519903/), [DOI: 10.1503/cmaj.070690](https://doi.org/10.1503/cmaj.070690)).
- **Failed pain communication:** Happ et al. (2011), *Am J Crit Care*, found **over one-third of nurse-patient communications about pain were unsuccessful** ([PMID: 21364051](https://pubmed.ncbi.nlm.nih.gov/21364051/), [DOI: 10.4037/ajcc2011433](https://doi.org/10.4037/ajcc2011433)).
- **Structured AAC reduces failure:** SPEACS trial — Happ et al. (2014), *Heart & Lung*, 43(2):89–98 ([DOI: 10.1016/j.hrtlng.2013.11.010](https://doi.org/10.1016/j.hrtlng.2013.11.010)); follow-up quality analysis ([PMID: 26384313](https://pubmed.ncbi.nlm.nih.gov/26384313/)).
- **Acute distress & trauma:** Patak et al. (2004), [PMID: 15356535](https://pubmed.ncbi.nlm.nih.gov/15356535/); Khalaila et al. (2011), [PMID: 22045558](https://pubmed.ncbi.nlm.nih.gov/22045558/); Guttormson et al. (2015), *"Not being able to talk was horrid"*, [PMID: 25579951](https://pubmed.ncbi.nlm.nih.gov/25579951/).

---

## 2. Articulatory Phonetics & Viseme Science

### 2.1 Published Audio-Only ASR Failure Modes

| Benchmark / Setup | Corpus / Severity | Reported WER (CER) | Source |
| --- | --- | --- | --- |
| Baseline `Whisper` vs. older CTC | `TORGO`, `UASpeech` | **~38%–40% WER** (vs. >=50% CTC) | *Bridging ASR and LLMs for DSR* (arXiv, Aug 2025) |
| Cross-etiology speaker-independent `Whisper` | `SAP-1005` (PD) vs. `TORGO` (CP/ALS) | **10.71%** vs. **39.56% WER** | *Robust Cross-Etiology DSR* (arXiv, Jan 2025) |
| `Whisper` + LLM decoder (`Whisper-Vicuna`) | `TORGO`, `UASpeech` | **~21% WER** (`TORGO`), **~26%** (`UASpeech`) | *Bridging ASR and LLMs for DSR* (arXiv, Aug 2025) |
| Medium `Whisper` (best continuous subset) | `TORGO` continuous | **3.16% WER** (`1.34% CER`) | ICONIP / Springer CCIS Vol. 2286 ([DOI: 10.1007/978-981-96-6960-8_6](https://doi.org/10.1007/978-981-96-6960-8_6)) |
| Severe / "very low" intelligibility | `UASpeech` very low | **~45% to >50% WER** | 2024–2025 arXiv DSR literature |

### 2.2 What 30-FPS Lip Movement Disambiguates (and Cannot)

A **viseme** groups phonemes sharing visible mouth shapes (Bear & Harvey, 2017, *Speech Communication*, [DOI: 10.1016/j.specom.2017.07.001](https://doi.org/10.1016/j.specom.2017.07.001)). At **30 FPS (`33.3 ms/frame`)**, standard RGB video resolves macroscopic labial/head kinematics even with zero voicing:

| Feature | Visible Signature (30 FPS) | Separable From | Still Ambiguous Without Audio |
| --- | --- | --- | --- |
| **Bilabial closure** (`/p, b, m/`) | Full upper-lower lip seal and release | Open-lip `/t, d, n, k, g/` and `/f, v/` | `/p/` vs. `/b/` vs. `/m/` (voicing/nasality) |
| **Labiodental** (`/f, v/`) | Upper teeth contacting lower lip | Bilabial seal and open-lip stops | `/f/` vs. `/v/` (voicing) |
| **Open-lip alveolar/velar** (`/t, d, n, k, g/`) | Lips parted; internal constriction | Bilabials and labiodentals | Internal place, voicing, nasality |
| **Lip rounding vs. spread** (`/w, u, o/` vs. `/i, e/`) | Labial protrusion vs. horizontal spread | Rounded vs. unrounded vowels/glides | Exact vowel height/tenseness |
| **Negation / head-shake** | Lateral yaw oscillation (~200–500 ms = 6–15 frames), brow furrow | Affirmative nod / neutral | Specific negated clause without prompt anchor |

> **Clinical occlusion constraint:** Endotracheal tubes, fixation tape, and facial edema physically obscure lips in intubated patients — lip fusion shines in **post-extubation, tracheostomy-collar, stroke, PD, ALS, and CP**, and degrades gracefully when oral hardware occludes the face. Sub-20 ms cues (VOT, stop bursts) remain audio-dependent.

### 2.3 Kent et al. (1989) Contrast Framework (19 Contrasts — Correction)

Primary source check: **Kent, Weismer, Kent, & Rosenbek (1989)**, *J Speech Hear Disord*, 54(4):482–499 ([PMID: 2811329](https://pubmed.ncbi.nlm.nih.gov/2811329/), [DOI: 10.1044/jshd.5404.482](https://doi.org/10.1044/jshd.5404.482)) defines **19 acoustic-phonetic contrasts** (not 18), adopted in `TORGO` (Rudzicz et al., 2012, [DOI: 10.1007/s10579-011-9145-0](https://doi.org/10.1007/s10579-011-9145-0)).

### 2.4 Concrete Bedside Disambiguation Pairs

| Pair | Phonemic Difference | What 30-FPS Video Resolves | Clinical Stakes |
| --- | --- | --- | --- |
| **`"pain"` vs. `"turn"`** | `/p/` bilabial vs. `/t/` alveolar | Lip seal vs. open-lip onset | Missing `"pain"` -> untreated distress |
| **`"water"` vs. `"heel"`** | `/w, ɔː/` rounded vs. `/h, iː/` spread | Protrusion vs. horizontal spread | Hydration vs. pressure-injury complaint |
| **`"more"` vs. `"no"`** | `/m/` bilabial vs. `/n/` alveolar | Lip seal vs. open-lip (+ head shake) | Polarity reversal |
| **`"pat"` vs. `"tat"` vs. `"fat"`** | `/p/` vs. `/t/` vs. `/f/` | 3 distinct visemes | Clean benchmark separation test |
| **`"pat"` vs. `"bat"` vs. `"mat"`** | Same bilabial viseme | **Not separable by lips alone** | Honest limit test |

---

## 3. Competitive Differentiation Matrix

| Dimension | Google *Project Euphonia / Relate* | `Whisper` + Text LLM Repair | Traditional AAC / Eye-Gaze | ***Say It My Way* (Audio + 30-FPS Lip)** |
| --- | --- | --- | --- | --- |
| Mechanism | Personalized fine-tuned ASR | Audio ASR -> text LLM rewrite | Pre-coded symbol grids / letter boards | **Zero-enrollment** multimodal repair + **speaker confirmation** |
| Enrollment | **~500 recorded phrases** (MacDonald et al., *Interspeech 2021*) | Zero (off-the-shelf) | Eye-gaze calibration | **Zero enrollment** (works Day 1) |
| Access / Platform | Android-only; restricted new sign-ups (2024–2026) | Multilingual weights | Dedicated tablets/hardware | Standard web phone/tablet camera + mic |
| Failure Mode | Infeasible for acute/fatigued bedside onset | **38%–40% WER** baseline; text LLM cannot recover discarded acoustics | Slower than natural speech (`120–150 WPM`); mounting/fatigue friction | Preserves lip + audio evidence; graceful fallback if lips occluded |
| Agency | High for chronic enrolled users | Low if silent wrong guesses ship | Basic choices; reduced nuance | High: patient's own speech + mandatory confirm before voicing |

---

## 4. Unresolved / Gaps
1. Verbatim list of all 19 Kent et al. (1989) contrast labels (read original *JSHD* full text).
2. PMID reconciliation for Happ et al. (2014) SPEACS (`DOI: 10.1016/j.hrtlng.2013.11.010`).
3. Exact `arXiv:25XX.XXXXX` IDs and per-severity `UASpeech` tables for the 2025 DSR papers.
4. Peer-reviewed CP dysarthria prevalence meta-analysis DOI & ICU WPM comparisons (Tobii eye-gaze vs. letter boards).
5. Direct published WER benchmark of commercial ambient clinical scribes on dysarthric/voiceless ICU speech.
