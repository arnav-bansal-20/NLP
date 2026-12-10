<div align="center">

# CivicLens

**Context-Aware Hindi Public Grievance Intelligence Platform**

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Starlette](https://img.shields.io/badge/API-Starlette%20%2B%20Uvicorn-05998B)](https://www.starlette.io/)
[![PyTorch](https://img.shields.io/badge/NLP-PyTorch%20%2B%20scikit--learn-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Docker Ready](https://img.shields.io/badge/Docker-Ready-2496ED?logo=docker&logoColor=white)](./Dockerfile)

*End-to-end Devanagari NLP pipeline, entity-aware duplicate complaint intelligence, urgency decision support, and a role-gated municipal operator web portal.*

</div>

---

## Overview

CivicLens processes Hindi (Devanagari) citizen grievances locally without external LLM APIs. It combines:

- **Phase 1 — Corpus & Linguistic Foundation**: Real Hindi corpus ingestion (IndicCorp v2, Hindi Wikipedia, Hindi Wikisource, Hindi News, PIB Civic), Unicode NFC normalization, Devanagari validation, sentence segmentation, and Zipf/Heaps/coverage statistical auditing.
- **Phase 2 — Representation, Sequence & Intelligence Models**: Custom-trained Skip-gram, CBOW, GloVe, and FastText embeddings; statistical N-gram and PyTorch RNN/LSTM/GRU language models; CRF, BiLSTM, and BiLSTM-CRF Hindi NER; topic modeling; negation-aware urgency scoring; and entity-aware duplicate complaint detection.
- **Operational Web Portal (`dashboard/`)**: Glassmorphic single-page app served by Starlette + Uvicorn with SQLite persistence, PBKDF2 password hashing, HS256 JWT authentication, and role-based access control (`municipal_authority` vs `admin`).

---

## Architecture

```text
  Hindi Complaint / Batch File
               │
               ▼
  ┌──────────────────────────┐
  │  Unicode & Hindi Preproc │  NFC · Numeral Norm (पाँच ↔ 5) · Stopwords
  └────────────┬─────────────┘
               │
       ┌───────┴───────────────────────────────────┐
       ▼                                           ▼
  ┌─────────────────────────┐       ┌──────────────────────────────┐
  │  NLP Analysis & Triage  │       │  Entity-Aware Duplicate Check│
  │  • CRF NER (PER/LOC/ORG)│       │  • SIF Skip-gram + TF-IDF    │
  │  • Civic Domain Routing │       │  • Char 3-gram Similarity    │
  │  • Negation-Aware       │       │  • Location & Sector Gate    │
  │    Urgency Scoring      │       │  • Category & State Gate     │
  └────────────┬────────────┘       └──────────────┬───────────────┘
               │                                   │
               └───────────────┬───────────────────┘
                               ▼
                SQLite Store + Starlette API + Web UI
```

---

## Key Features

### Municipal Operator Portal
- **Analyse Complaint**: Single-complaint triage returning predicted civic department, urgency level (`Low`, `Moderate`, `High`, `Critical`), negation/ambiguity flags, and extracted named entities.
- **Batch Analysis**: Upload CSV/JSONL/TXT complaint batches for bulk scoring and persistence.
- **NLP Pipeline Explorer**: Interactive Skip-gram nearest-neighbor lookup and LSTM next-word prediction.
- **Duplicate Intelligence**: Cross-form Hindi duplicate search over registered complaints with location compatibility, category gating, and issue-state checks.
- **Emerging Issues**: Cluster detection and department-wise issue breakdown across registered complaints.
- **Human Review Queue**: Operator review workflow for `High`/`Critical` and ambiguous complaints with JSON/CSV annotation export.

### Admin Portal (`role === "admin"`)
- Dedicated **Admin Results (P1 & P2)** view gated by JWT role checks (`GET /api/figure/...` returns `403` for non-admin accounts), displaying Phase 1 & Phase 2 empirical tables, metrics, and generated figures.

---

## Quickstart

### Option A: Local Python Setup (Python 3.10+)

```bash
git clone https://github.com/arnav-bansal-20/CivicLens-Context-Aware-Hindi-Public-Grievance-Intelligence-System.git
cd CivicLens-Context-Aware-Hindi-Public-Grievance-Intelligence-System

python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# Seed initial Admin account on first launch (optional if registering as Authority via UI)
CIVICLENS_ADMIN_PASS="YourStrongPass" python dashboard/server.py
```

Open `http://127.0.0.1:8888`.

### Option B: Docker & Docker Compose

```bash
CIVICLENS_ADMIN_PASS="YourStrongPass" docker compose up --build
```

Or run with `docker` directly:

```bash
docker build -t civiclens .
docker run -p 8888:8888 \
  -e CIVICLENS_ADMIN_PASS="YourStrongPass" \
  -v civiclens_db:/app/db \
  civiclens
```

### Environment Variables

| Variable | Default | Description |
| :--- | :--- | :--- |
| `CIVICLENS_HOST` | `127.0.0.1` (`0.0.0.0` in Docker) | Server bind host |
| `CIVICLENS_PORT` | `8888` | HTTP server port |
| `CIVICLENS_DB_PATH` | `data/civiclens_operator.db` | SQLite database file path |
| `CIVICLENS_JWT_SECRET` | Ephemeral random secret | Secret key for HS256 JWT signing |
| `CIVICLENS_AUTH_PASS` | *(unset)* | Optional password to seed `authority@civiclens.gov.in` |
| `CIVICLENS_ADMIN_PASS` | *(unset)* | Password to seed `admin@civiclens.gov.in` (`admin` role) |

---

## API Endpoints

| Method | Endpoint | Auth | Purpose |
| :--- | :--- | :--- | :--- |
| `GET` | `/api/health` | Public | Container & liveness healthcheck |
| `POST` | `/api/login` | Public | Authenticate email/password and issue HS256 JWT |
| `POST` | `/api/register` | Public | Register a new `municipal_authority` account |
| `GET` | `/api/me` | Bearer JWT | Return current authenticated user claims |
| `GET` | `/api/overview` | Bearer JWT | Return Phase 1 & Phase 2 summary payloads |
| `GET` | `/api/figure/{phase}/{fname}` | Admin JWT | Serve Phase 1 / Phase 2 evaluation plots |
| `POST` | `/api/analyse` | Bearer JWT | Analyse and store a single Hindi complaint |
| `POST` | `/api/upload` | Bearer JWT | Batch-analyse uploaded complaint files |
| `POST` | `/api/duplicate_search` | Bearer JWT | Entity-aware duplicate complaint retrieval |
| `GET` | `/api/emerging` | Bearer JWT | Emerging issue clusters & department breakdown |
| `GET` / `POST` | `/api/complaints` / `/api/review` | Bearer JWT | List complaints and submit human review labels |

---

## Empirical Results & Ablation Highlights

### Model Benchmarks (Saved Artifacts)

| Task | Best Model | Key Metric | Source |
| :--- | :--- | :--- | :--- |
| **Hindi NER** (WikiAnn `PER`/`LOC`/`ORG`) | CRF Baseline | **F1: 0.8457** (P: 0.8595, R: 0.8322) | `results/phase2/json/ner_evaluation.json` |
| **Statistical LM** (50k eval tokens) | 2-gram (Interpolated) | **Perplexity: 360.66** (vs 879.39 for 1-gram) | `results/phase2/json/language_model_evaluation.json` |
| **Domain Classification** (3-way) | Multinomial NB (Word+Char TF-IDF) | **Accuracy: 0.8869**, Macro-F1: **0.8726** | `results/phase2/json/classification_evaluation.json` |

### Duplicate Intelligence Ablation (`scripts/run_ablation_study.py`)

| Configuration | Precision | Recall | F1 | False Positives |
| :--- | :---: | :---: | :---: | :---: |
| **Full Entity-Aware System** | **1.0000** | **1.0000** | **1.0000** | **0** |
| w/o Category Gate | 0.6667 | 1.0000 | 0.8000 | 3 (cross-dept) |
| w/o Location / Zone Gate | 0.8000 | 0.6667 | 0.7273 | 1 (diff-loc) |
| w/o Hindi Number Norm (`पाँच` ↔ `5`) | 1.0000 | 0.5000 | 0.6667 | 0 |
| Raw Embedding Cosine Only (`>= 0.70`) | 0.4286 | 1.0000 | 0.6000 | 8 |

---

## Reproducing Pipelines & Tests

```bash
# Run test suites
.venv/bin/pytest tests/ -v

# Run Duplicate Intelligence & Phase 2 ablation study
.venv/bin/python scripts/run_ablation_study.py

# Re-run Phase 1 (downloads ~1.1 GB raw corpora)
.venv/bin/python scripts/download_datasets.py
./scripts/verify_corpus.sh
.venv/bin/python scripts/run_pipeline.py

# Re-run Phase 2 training & evaluation
.venv/bin/python scripts/prepare_phase2_data.py
.venv/bin/python scripts/run_phase2.py
```

---

## Project Structure

```text
├── config.yaml                  # Phase 1 pipeline configuration
├── configs/phase2.yaml          # Phase 2 training & evaluation config
├── Dockerfile                   # Container image definition
├── docker-compose.yml           # Compose service + persistent DB volume
├── dashboard/
│   ├── auth.py                  # PBKDF2 hashing, HS256 JWT & RBAC
│   ├── db.py                    # SQLite complaint & review persistence
│   ├── index.html               # Glassmorphic SPA UI
│   └── server.py                # Starlette ASGI server & REST API
├── data/
│   ├── annotations/             # Grievance schemas & annotation guides
│   └── supervised/              # WikiAnn Hindi & XNLI Hindi splits
├── models/                      # Vocab, embeddings, LMs, NER & classifiers
├── report/                      # Phase 1 & Phase 2 technical reports
├── results/                     # Saved JSON metrics & evaluation plots
├── scripts/                     # Training, evaluation & ablation scripts
├── src/                         # Phase 1 & Phase 2 core NLP modules
└── tests/                       # Unit & integration test suites
```
