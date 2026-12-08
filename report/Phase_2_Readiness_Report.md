# CivicLens — Phase 2 Readiness Report

**Date:** 2026-12-08 | **Target Language:** Hindi (Devanagari) | **Hardware:** macOS Apple Silicon (`arm64`) with PyTorch `2.15.0` (MPS available: `True`)

---

## 1. Phase 1 Corpus & Split Verification

| Artifact | Path | Verified Status | Actual Size / Count |
|---|---|---|---|
| Raw Datasets | `data/raw/` | Preserved unmodified | 5 real Hindi sources (`11,124,423` raw tokens) |
| Extracted Corpus | `data/extracted/extracted_corpus.jsonl` | Valid UTF-8 | `171,908` documents |
| Linguistically Cleaned LM Corpus | `data/processed/cleaned_lm_corpus.jsonl` | Valid UTF-8, NFC, deduplicated | `10,245,283` LM tokens (`166,826` docs) |
| Word-Analysis Corpus | `data/processed/cleaned_word_corpus.txt` | Pure Devanagari words | `9,097,337` tokens, `210,092` types |
| Sentence-Segmented Corpus | `data/processed/hindi_sentences.txt` | One sentence per line | `481,017` sentences |
| Train Split (80%) | `data/processed/splits/train.jsonl` | Zero cross-split leakage | `133,460` docs (`8,194,660` LM tokens) |
| Validation Split (10%) | `data/processed/splits/val.jsonl` | Zero cross-split leakage | `16,682` docs (`1,015,544` LM tokens) |
| Test Split (10%) | `data/processed/splits/test.jsonl` | Zero cross-split leakage | `16,684` docs (`1,035,079` LM tokens) |

---

## 2. Phase 1 Linguistic Justification for Phase 2 Design

1. **Corpus Selection for Language Modelling:** Phase 2 uses `cleaned_lm_corpus.jsonl` (and its document-level `train`/`val`/`test` splits), preserving punctuation (`।`, `॥`, `?`, `!`, `.`), stopwords, numerals, and named entities, rather than `cleaned_word_corpus.txt`.
2. **Vocabulary Size Selection:** Phase 1 coverage analysis showed `20,516` word types cover **95.00%** of tokens and `2,592` types cover **80.00%**. We evaluate `5,000`, `10,000`, `20,000`, and `50,000` word vocabularies built strictly from the **training split** to prevent vocabulary leakage.
3. **Domain Separation:** General Hindi (`6.20M` word tokens) and Civic/Governance Hindi (`2.90M` word tokens) are distinguishable via the `domain` field (`general` vs `civic_governance`), enabling controlled domain-adaptive embedding experiments.

---

## 3. Dataset Availability & Scope Boundaries

- **Available Real Corpora:** General Hindi (`IndicCorpV2`, `Wikipedia`, `Wikisource`, `Hindi News`), Civic/Governance Hindi (`PIB Hindi`), and Hindi NER (`unimelb-nlp/wikiann` `hi` with `PER`, `LOC`, `ORG`).
- **Unavailable / Annotation-Required Datasets:** No public, authentically human-labelled Hindi municipal grievance classification dataset, Hindi grievance urgency dataset, or Hindi incident-level duplicate complaint dataset is publicly available without PII/access restrictions. Per project constraints, **no synthetic training data is generated as a substitute**; instead, annotation schemas, guidelines, and interactive/rule-assisted or baseline-verified modules are prepared alongside full honest documentation of blockers.
