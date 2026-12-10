# CivicLens — Hindi Public Grievance Intelligence Platform

CivicLens is an end-to-end Hindi (Devanagari) Natural Language Processing and municipal grievance intelligence platform. It combines a corpus-level linguistic analysis pipeline (**Phase 1**), trained representation, language, and sequence-labeling models (**Phase 2**), entity-aware duplicate complaint detection, and a local web portal for municipal operators and administrators.

---

## Architecture Overview

```
┌─────────────────────────────────────────────────────────────────────────┐
│                      CivicLens Operational Web Portal                    │
│   Starlette + Uvicorn (dashboard/server.py) · Glassmorphic SPA UI       │
│   HS256 JWT Auth & RBAC (dashboard/auth.py) · SQLite (dashboard/db.py)  │
└───────────────────────────────┬─────────────────────────────────────────┘
                                │
        ┌───────────────────────┴───────────────────────┐
        ▼                                               ▼
┌───────────────────────────────┐       ┌─────────────────────────────────┐
│    Phase 1: Corpus & Audit    │       │  Phase 2: Models & Intelligence │
│  • IndicCorp / Wiki / PIB     │       │  • Word2Vec, GloVe, FastText    │
│  • Devanagari normalization   │       │  • N-gram & RNN/LSTM/GRU LMs    │
│  • Sentence segmentation      │       │  • CRF / BiLSTM / BiLSTM-CRF NER│
│  • Zipf, Heaps & domain stats │       │  • Entity-aware Duplicate Search│
└───────────────────────────────┘       └─────────────────────────────────┘
```

### Core Capabilities
- **Unicode-Aware Hindi Preprocessing (`src/preprocessing.py`, `src/sentence_segmentation.py`)**: NFC normalization, Devanagari script validation, numeral normalization (Hindi/Devanagari digits and number words such as `पाँच` ↔ `5`), punctuation/noise filtering, and sentence boundary segmentation.
- **Word Embeddings (`src/phase2/embeddings/`)**: Custom-trained Skip-gram, CBOW, GloVe, and subword FastText embeddings (`models/embeddings/`) evaluated on semantic similarity, analogy, and civic-vs-general domain shifts.
- **Language Modeling (`src/phase2/language_models/`)**: Interpolated 1/2/3-gram statistical models alongside PyTorch RNN, LSTM (random & Skip-gram initialized), and GRU language models (`models/language_models/`).
- **Hindi Named Entity Recognition (`src/phase2/ner/`)**: CRF (`sklearn-crfsuite`), BiLSTM, and BiLSTM-CRF models trained on WikiAnn Hindi (`PER`, `LOC`, `ORG`) (`models/ner/`).
- **Entity-Aware Duplicate Intelligence (`src/phase2/similarity/entity_aware.py`)**: Combines TF-IDF / FastText / Skip-gram representations with Hindi numeral normalization, location compatibility, department/category compatibility, and issue-state comparison to surface genuine duplicate incidents while suppressing cross-department false positives.
- **Municipal Operator & Admin Portal (`dashboard/`)**:
  - **Operator Views**: Single complaint analysis, batch CSV/JSONL analysis, NLP pipeline explorer, duplicate intelligence search, emerging issues (including department-wise breakdown), and human review queue with export.
  - **Admin View**: Role-gated (`role === "admin"`) analytics view demonstrating all Phase 1 and Phase 2 tables, metrics, and generated figures.
  - **Authentication**: Email-based HS256 JWT authentication (`POST /api/login`, `POST /api/register`, `GET /api/me`).

---

## Repository Structure

```text
.
├── config.yaml                 # Phase 1 pipeline configuration
├── configs/
│   └── phase2.yaml             # Phase 2 training, evaluation & model hyperparameters
├── dashboard/
│   ├── auth.py                 # Password hashing (PBKDF2), HS256 JWT & RBAC user store
│   ├── db.py                   # SQLite complaint storage, clustering & review queue
│   ├── index.html              # Single-page web UI (Operator & Admin views)
│   └── server.py               # Starlette ASGI API & static asset server
├── data/
│   ├── annotations/            # Grievance schema & annotation guidelines
│   └── supervised/             # WikiAnn Hindi & XNLI Hindi splits + registry
├── models/
│   ├── vocab_20k.json          # Shared 20k Hindi vocabulary
│   ├── embeddings/             # Skip-gram, CBOW, GloVe, FastText artifacts
│   ├── language_models/        # N-gram (.pkl) & RNN/LSTM/GRU (.pt) checkpoints
│   ├── ner/                    # CRF (.pkl), BiLSTM & BiLSTM-CRF (.pt) checkpoints
│   └── classification/         # TF-IDF LogReg & BiLSTM source classifiers
├── report/
│   ├── Phase_1_Report.md
│   ├── Phase_2_Report.md
│   ├── Phase_2_Report.pdf
│   ├── Phase_2_Readiness_Report.md
│   └── Phase_2_Validation_Report.md
├── results/
│   ├── json/ & figures/        # Phase 1 empirical metrics & plots
│   └── phase2/                 # Phase 2 JSON evaluations & plots
├── scripts/
│   ├── run_pipeline.py         # End-to-end Phase 1 runner
│   ├── prepare_phase2_data.py  # Prepare supervised Phase 2 datasets
│   ├── train_embeddings.py     # Train Skip-gram, CBOW, GloVe, FastText
│   ├── train_language_models.py# Train N-gram, RNN, LSTM, GRU LMs
│   ├── train_ner.py            # Train CRF, BiLSTM, BiLSTM-CRF NER
│   ├── train_classifier.py     # Train source/domain classifiers
│   ├── evaluate_phase2.py      # Run Phase 2 evaluation suite
│   ├── generate_phase2_reports.py
│   └── run_phase2.py           # End-to-end Phase 2 orchestrator
├── src/
│   ├── *.py                    # Phase 1 corpus, preprocessing & linguistic analysis
│   └── phase2/                 # Phase 2 models, similarity, topic modelling, explainability
└── tests/
    └── phase2/test_phase2.py   # Phase 2 unit & integration tests
```

---

## Quickstart

### 1. Environment Setup (Python 3.10+)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Launch the Web Portal

```bash
.venv/bin/python dashboard/server.py
```

The server starts on `http://127.0.0.1:8888`.

Optional environment variables for local configuration:
- `CIVICLENS_PORT` — Server port (default: `8888`)
- `CIVICLENS_JWT_SECRET` — Secret key used for HS256 JWT signing
- `CIVICLENS_AUTH_PASS` / `CIVICLENS_ADMIN_PASS` — Seed initial Authority / Admin portal passwords

### 3. Run with Docker

```bash
# Build and start with Docker Compose (persists SQLite DB in a named volume)
CIVICLENS_ADMIN_PASS="YourStrongPass" docker compose up --build
```

Or build and run directly with Docker:

```bash
docker build -t civiclens .
docker run -p 8888:8888 -e CIVICLENS_ADMIN_PASS="YourStrongPass" -v civiclens_db:/app/db civiclens
```

---

## Reproducing the NLP Pipelines

### Phase 1 — Corpus Collection & Linguistic Analysis

```bash
python scripts/download_datasets.py
./scripts/verify_corpus.sh
python scripts/run_pipeline.py
```

### Phase 2 — Model Training & Evaluation

```bash
python scripts/prepare_phase2_data.py
python scripts/run_phase2.py
```

Individual training scripts (`train_embeddings.py`, `train_language_models.py`, `train_ner.py`, `train_classifier.py`, `evaluate_phase2.py`) can also be executed standalone.

---

## Testing

Run the test suites after changes:

```bash
.venv/bin/pytest tests/ -v
.venv/bin/pytest tests/phase2/test_phase2.py -v
```

---

## Empirical Highlights (Saved Artifacts)

| Task | Model / Configuration | Key Result | Source |
| :--- | :--- | :--- | :--- |
| **Hindi NER** (WikiAnn `PER`, `LOC`, `ORG`) | CRF Baseline | F1: **0.8457** (P: 0.8595, R: 0.8322) | `results/phase2/json/ner_evaluation.json` |
| **Statistical LM** (50k eval tokens) | 1-gram → 2-gram (Interpolated) | Perplexity: 879.39 → **360.66** | `results/phase2/json/language_model_evaluation.json` |
| **3-Way Domain Classification** | Multinomial NB (Word+Char TF-IDF) | Accuracy: **0.8869**, Macro-F1: **0.8726** | `results/phase2/json/classification_evaluation.json` |

Full breakdowns, confusion matrices, Zipf/Heaps curves, and topic modeling outputs are stored in `results/json/`, `results/phase2/json/`, and documented in `report/Phase_2_Report.md`.
