# CivicLens: Context-Aware Hindi Public Grievance Intelligence System (Phase 1)

Phase 1 focuses exclusively on **real Hindi corpus collection, format & encoding verification, Unicode-aware Devanagari preprocessing, sentence segmentation, linguistic analysis (type-token, vocabulary coverage, word/sentence length, Zipf's Law, Heaps' Law, domain comparison), interactive exploration, and academic reporting**.

No neural networks, word embeddings, NER models, or classifiers are trained in Phase 1.

## Corpus Sources (Real Public Hindi Datasets)
1. **AI4Bharat IndicCorp v2 (`hin_Deva`)** — General Hindi web & news corpus
2. **Hindi Wikipedia (`wikimedia/wikipedia`, `20231101.hi`)** — General encyclopedic Hindi
3. **Hindi Wikisource (`hiwikisource-latest-pages-articles.xml.bz2`)** — Raw Wikimedia XML + MediaWiki markup dump
4. **Hindi News Articles (`ganeshjcs/hindi-headline-article-generation`)** — Real Hindi news articles (CSV)
5. **Press Information Bureau (PIB) Hindi (`shivam/hindi_pib_processed`)** — Civic & governance domain Hindi releases

## Quickstart (macOS Apple Silicon / Python 3.10+)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 1. Download real Hindi datasets
python scripts/download_datasets.py

# 2. Verify raw file formats & encodings via Unix tools
./scripts/verify_corpus.sh

# 3. Run the complete Phase 1 NLP pipeline
python scripts/run_pipeline.py

# 4. Run unit tests
pytest tests/ -v

# 5. Launch the interactive Streamlit dashboard
streamlit run dashboard/app.py
```

## Outputs
- **Processed Corpora:** `data/processed/cleaned_lm_corpus.jsonl`, `data/processed/cleaned_word_corpus.txt`, `data/processed/hindi_sentences.txt`, and document-level `data/processed/splits/{train,val,test}.jsonl`
- **Statistics & Audit Tables:** `results/csv/` and `results/json/`
- **Visualizations:** `results/figures/`
- **Academic Report:** `report/Phase_1_Report.md` and `report/Phase_1_Report.pdf`
