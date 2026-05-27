# Thesis Context

> Shared context document for AI tools (Claude, Gemini, ChatGPT, NotebookLM).
> Paste this at the start of any new AI conversation to align it with the project.

## Working Title
Machine Learning-Based English Pronunciation Evaluation and Learning Support System for Hearing-Impaired Speakers

## Student
Aash — Tokyo University of Information Sciences (TUIS), undergraduate

## Supervisor
Topic proposed by supervisor. Requirements:
- Target language: English (chosen for global relevance)
- Working demo required (mobile-deployable)
- Both publication and demo expected
- Freedom in implementation approach
- Previous student (Ryu Geito) worked on Japanese vowel 「あ」 classification using STFT + CNN; supervisor wants this thesis to start fresh, not just extend

## Timeline
- Total: 22 months
- Currently: Phase 0 (Week 1) — setup, foundational reading
- Phase 1: Literature review + dataset pipeline (Months 1–4)
- Phase 2: Baseline classifier (Months 5–9)
- Phase 3: Phoneme-level scoring (Months 10–14)
- Phase 4: Server API + mobile web app (Months 15–18)
- Phase 5: Evaluation, writing, paper submission (Months 19–22)

## Research Questions
1. Can spectrogram-based CNNs reliably classify English vowel and consonant pronunciations as acceptable or non-acceptable using proxy data (dysarthric and non-native speech)?
2. Can the system go beyond binary classification to provide phoneme-level scoring that identifies *which* sounds need work?
3. How effective is visual feedback (spectrogram comparison, color-coded phoneme display) as a learning aid?
4. How does the system generalize from proxy datasets to representative deaf speech samples?

## Methodology Overview
- **Feature extraction**: STFT spectrograms (primary), MFCC, wav2vec2 embeddings
- **Models**: CNN baseline (extending lab's previous approach), GOP-style scoring layer
- **Forced alignment**: Montreal Forced Aligner or wav2vec2-CTC for phoneme-level scores
- **Frontend**: Streamlit / mobile-friendly web app (Stage 4 onward)
- **Backend**: FastAPI on Hugging Face Spaces or Render.com (free tier)
- **Architecture**: Phone records → server runs model → results return to phone

## Datasets (Path A + B combined)
- **L2-Arctic** (primary proxy) — non-native English speakers, openly available
- **TORGO** (secondary) — dysarthric English speech
- **CMU ARCTIC** — clean native English reference
- **Speech Accessibility Project** — atypical speech, application required
- **Self-recorded supplement** — student reads English wordlists, standard + intentionally degraded

Note: No access to real deaf English speakers. Proxy data only. Thesis must frame this honestly as a limitation and recommend future user validation.

## Constraints
- **Compute**: Free tier only — Kaggle (30 hr/week GPU), Google Colab free, laptop CPU. No paid services.
- **Storage**: No external SSD. Datasets stored on Kaggle private datasets (100 GB free) and laptop's internal drive.
- **Hardware**: Standard laptop, no dedicated GPU
- **Mobile**: Phone-accessible web app (PWA/Streamlit), not native iOS/Android
- **Ethics**: Public datasets only, no human subjects data collection
- **Language**: Thesis written in English first, Japanese version after

## Tools
- **Code**: VS Code (local) + Kaggle (GPU) + Colab (backup/sharing)
- **Version control**: GitHub (private repo, will be public at submission)
- **Reference management**: Zotero + Better BibTeX
- **Literature review**: NotebookLM
- **Writing**: Overleaf (LaTeX) for final thesis, Markdown for drafts and notes
- **Experiment tracking**: Weights & Biases (academic free tier)
- **Audio**: librosa, torchaudio, sounddevice
- **ML**: PyTorch, timm, transformers (Hugging Face)
- **Alignment**: Montreal Forced Aligner
- **Deployment**: FastAPI + Streamlit + Hugging Face Spaces

## Current Status (Week 1)
- Tools set up: Kaggle account, GitHub repo, Zotero (with Connector), NotebookLM project
- Currently reading: Witt, S.M. & Young, S.J. (2000). *Phone-Level Pronunciation Scoring and Assessment for Interactive Language Learning*. Speech Communication, 30, 95–108.
- Supervisor meeting (detailed scope discussion): not yet scheduled

## Expected Contributions
1. Multi-language extension of lab's previous single-vowel Japanese work to English phonemes
2. Multi-speaker generalization using public proxy datasets instead of single-speaker training
3. Phoneme-level scoring (GOP-style) instead of binary classification only
4. Visual feedback system (spectrogram comparison + phoneme-level color coding)
5. Phone-accessible deployment via lightweight server API + mobile web UI
6. Honest evaluation framework documenting proxy-data limitations and generalization gaps

## Honest Limitations
- No real deaf English speaker validation possible
- Proxy datasets (dysarthric, non-native) only approximate deaf-speech characteristics
- Free-tier compute limits experimental scale
- No prior expertise in speech ML (learning from scratch alongside the work)
- Single-author project, no team to delegate to

## Decisions Already Locked
- Target language: English
- Dataset path: A + B (public + self-recorded), not C (real users)
- Architecture: Phone-as-client, server-as-model (not on-device inference)
- App type: Web app first (mobile-friendly), native app only as stretch goal
- Scope: Classification + phoneme scoring (NO speech recognition adapted for deaf users — out of scope)

## Decisions Pending
- Specific CNN backbone (EfficientNet-B0 vs MobileNetV3 vs custom)
- Whether to use wav2vec2 embeddings or stick to STFT/MFCC
- Whether to attempt native Flutter app in Phase 5 stretch goal
- Specific publication venue (SLPAT, Interspeech workshops, MIRU, ASJ)

## Reading List (Tier 1 — Foundational)
- ✅ Witt & Young 2000 — GOP foundational paper (reading now)
- ⬜ Recent (2022–2025) CAPT (Computer-Assisted Pronunciation Training) survey
- ⬜ wav2vec2 paper (Baevski et al. 2020)
- ⬜ Whisper paper (Radford et al. 2022)
- ⬜ L2-Arctic dataset paper (Zhao et al. 2018)
- ⬜ TORGO dataset paper (Rudzicz et al. 2012)
- ⬜ Deaf speech recognition recent survey
- ⬜ Atypical pronunciation assessment 2024 paper (allophony / GOP extensions)

---

## Decision Log

Tracks major scope and methodology decisions over time.
Each entry: date, decision, reasoning, alternatives considered.

### 2026-05-27 — Topic finalized: English pronunciation evaluation for deaf learners
- **Decision**: Pivoted from face detection security thesis to pronunciation evaluation
- **Reasoning**: Supervisor proposed the topic; previous lab work exists to build on (Ryu Geito's Japanese vowel classifier)
- **Alternatives considered**: Face detection attacks/defenses (dropped after supervisor proposed new topic)

### 2026-05-27 — Target language: English (not Japanese)
- **Decision**: Build the system for English pronunciation, not Japanese
- **Reasoning**: Supervisor stated English has broader global relevance than Japanese
- **Alternatives considered**: Japanese (easier given previous lab work), bilingual system (too ambitious)

### 2026-05-27 — Dataset path: A + B (public + self-recorded)
- **Decision**: Use public proxy datasets (L2-Arctic, TORGO) plus self-recorded supplement
- **Reasoning**: No access to real deaf English speakers; proxy data is the only realistic path
- **Alternatives considered**: Path C (collect from real deaf users) — rejected due to ethics paperwork, recruitment difficulty, timeline risk

### 2026-05-27 — Scope: Classification + phoneme scoring (NOT speech recognition)
- **Decision**: System covers binary correctness classification and GOP-style phoneme scoring
- **Reasoning**: Three combined tasks (classification + scoring + ASR) is PhD-level scope; need to focus
- **Alternatives considered**: Adding ASR adapted for deaf speakers — dropped as out of scope

### 2026-05-27 — Architecture: Phone-as-client, server-as-model
- **Decision**: Phone records audio and shows UI; server runs the model
- **Reasoning**: Simpler engineering than on-device inference; no model conversion needed
- **Alternatives considered**: On-device inference (too much engineering risk), hybrid (overcomplicated for a thesis)

### 2026-05-27 — App type: Web app first, native app as stretch goal
- **Decision**: Build mobile-friendly Streamlit / PWA web app for primary deliverable
- **Reasoning**: Lowest engineering risk; satisfies supervisor's "deployable on phones" requirement
- **Alternatives considered**: Flutter native app (added to Phase 5 stretch goal only), iOS/Android native (rejected — too much new stack)

---

### Template for future entries

### YYYY-MM-DD — [Short decision title]
- **Decision**: [What you decided]
- **Reasoning**: [Why]
- **Alternatives considered**: [What you didn't pick and why]
---

*Last updated: 2026-05-27*
*This file is the single source of truth for AI tool context. Update it when scope changes.*

<!--
Template for future Decision Log entries — copy and fill in:

### YYYY-MM-DD — [Short decision title]
- **Decision**: [What you decided]
- **Reasoning**: [Why]
- **Alternatives considered**: [What you didn't pick and why]
-->
*Last updated: [add date when you commit]*
*This file is the single source of truth for AI tool context. Update it when scope changes.*
