# CivicLens — Phase 1 Completion Audit and Validation Report

**Audit Date:** 2026-12-06 | **Project:** CivicLens: Context-Aware Hindi Public Grievance Intelligence System Using NLP | **Status:** **PHASE 1 COMPLETE WITH DOCUMENTED LIMITATIONS**

---

## A. Executive Summary

Phase 1 of **CivicLens** was audited across all source modules, raw/extracted/processed datasets, statistical invariants, linguistic experiments, 9 Streamlit dashboard pages, Markdown/PDF academic reports, and unit tests.

- **23 of 24** official faculty requirements achieved **PASS**; **1** requirement (Sentence Segmentation independent human ground-truth validation) is **PARTIAL**, with a 220-passage real-corpus sample prepared for manual sign-off.
- **Zero** Phase 2 models (embeddings, neural networks, classifiers, NER) were implemented or trained, preserving strict Phase 1 scope.
- All **20/20** unit tests pass (`pytest tests/ -v`), all **9/9** Streamlit dashboard pages render without error, and all mathematical invariants (frequency sums, vocabulary sizes, monotonic coverage, 100% final coverage, zero split leakage) were independently verified.

---

## B. Faculty Requirement Compliance Matrix

| # | Requirement | Status | Evidence | Issue Identified | Corrective Action |
|---|---|---|---|---|---|
| 1 | Indian language other than English | **PASS** | `config.yaml` (`hi`, Devanagari) | None | None |
| 2 | Large Hindi text corpus | **PASS** | `data/raw/` (5 real sources, 11.12M raw tokens) | PIB is formal governance prose, not citizen complaints | Documented as limitation; no synthetic data |
| 3 | Plain text conversion | **PASS** | `src/text_extraction.py`, `data/extracted/extracted_corpus.jsonl` | CSV field limit exceeded on large news articles | Set `csv.field_size_limit(10_000_000)` |
| 4 | HTML/XML/header removal | **PASS** | `lxml`, `mwparserfromhell`, `BeautifulSoup`, `preprocessing.py` | None | None |
| 5 | Unix `file` verification | **PASS** | `scripts/verify_corpus.sh`, `format_verification_report.json` | None | None |
| 6 | UTF-8 verification & conversion | **PASS** | `src/format_verification.py` | `bom_stripped` flag missed `utf-8-sig` | Fixed BOM byte-prefix detection |
| 7 | CRLF-to-LF conversion | **PASS** | `data/intermediate/hindi_news.csv` | None | None |
| 8 | Initial type-token analysis | **PASS** | `results/json/raw_type_token_statistics.json` | None | None |
| 9 | Total tokens & unique types | **PASS** | Verified `sum(freq) == total_tokens` & `rows == unique_types` | None | None |
| 10 | Descending word frequency table | **PASS** | `raw_word_frequencies.csv`, `cleaned_word_frequencies.csv` | None | None |
| 11 | Coverage at 10–100% | **PASS** | `raw_coverage.csv`, `cleaned_coverage.csv` | None | None |
| 12 | Corpus noise identification | **PASS** | `raw_noise_breakdown.json` | None | None |
| 13 | Hindi-specific corpus cleaning | **PASS** | `cleaned_lm_corpus.jsonl` (10.25M) & `cleaned_word_corpus.txt` (9.10M) | None | None |
| 14 | Post-cleaning type-token & coverage | **PASS** | `cleaned_type_token_statistics.json`, `cleaned_coverage.json` | None | None |
| 15 | Raw vs cleaned comparison | **PASS** | `before_after_comparison.json`, `before_vs_after_cleaning.png` | None | None |
| 16 | Hindi sentence segmentation | **PARTIAL** | `F1=0.9982` on 271 crafted gold sentences | Gold set is author-crafted, not human-annotated corpus sample | Generated `sentence_annotation_sample_220.jsonl`; marked PARTIAL |
| 17 | One sentence per line | **PASS** | `data/processed/hindi_sentences.txt` (481,017 lines, UTF-8) | None | None |
| 18 | Sentence length analysis | **PASS** | `sentence_length_stats.json` & 4 figures | None | None |
| 19 | Word length analysis | **PASS** | `cleaned_word_length_stats.json` (code points vs graphemes) | None | None |
| 20 | Graphs and visualizations | **PASS** | 12 PNGs in `results/figures/` (Devanagari font verified) | None | None |
| 21 | Critical observations | **PASS** | `results/observations/observations_and_inferences.json` | None | None |
| 22 | Meaningful linguistic inferences | **PASS** | `observations_and_inferences.json` & `Phase_1_Report.md` | None | None |
| 23 | Phase 1 academic report (MD/PDF) | **PASS** | `report/Phase_1_Report.md` & `Phase_1_Report.pdf` (1,417.1 KB) | None | None |
| 24 | Processed corpus preservation | **PASS** | `data/processed/splits/{train,val,test}.jsonl` (0 leakage) | None | None |

---

## C. Actual Corpus Statistics

- **Extracted Documents:** 171,908
- **Raw Corpus:** 11,124,423 tokens | 258,557 unique types | TTR = 0.023242 | Hapax = 144,776 (55.99%)
- **Cleaned LM/NER Corpus:** 10,245,283 tokens (preserves punctuation, numerals, entities, stopwords)
- **Cleaned Word-Analysis Corpus:** 9,097,337 tokens | 210,092 unique types | TTR = 0.023094 | Hapax = 117,267 (55.82%)
- **Segmented Sentences:** 481,017 (Overall mean = 18.91 words, median = 16.0, P95 = 45.0)
- **Domain Breakdown:**
  - General Hindi: 6,200,161 word tokens, 182,213 types (TTR = 0.029388); mean sentence length = 16.95 words.
  - Civic/Governance Hindi (PIB): 2,897,176 word tokens, 61,018 types (TTR = 0.021061); mean sentence length = 25.13 words.
  - Size-Matched Comparison (2,500,000 tokens each): General TTR = 0.032619 (81,548 types) vs Civic TTR = 0.022449 (56,123 types); Jaccard overlap = 0.228909.

---

## D. Experimental Validation

All required experiments executed and verified against saved CSV/JSON outputs:
1. **Type-Token & Coverage (Raw & Cleaned)**: Verified exact frequency sums (`11,124,423` raw, `9,097,337` cleaned), descending order, relative frequency sums (`~1.0`), and monotonic coverage reaching `100.0%`.
2. **Word Length (Code Points vs Graphemes)**: Token mean `4.2222` code points vs `2.3582` graphemes (`1.79x`); Type mean `7.4206` vs `4.0289` (`1.84x`).
3. **Zipf's Law**: Log-log OLS slope = `-1.4666` (`R² = 0.9859`); mid-range (10–10k) slope = `-1.1812` (`R² = 0.9858`).
4. **Heaps' Law**: OLS log-log `K = 2.3538, β = 0.6983` (`R² = 0.9680`); NLS `K = 0.0499, β = 0.9479` (`R² = 0.9817`).
5. **Corpus Size Scaling**: Executed at 10k, 50k, 100k, 500k, 1M, 5M, and 9.1M tokens (`corpus_size_experiment.json`).
6. **Domain Comparison**: Executed on full domains and size-matched 2.5M-token subsets (`domain_comparison.json`, `domain_comparison_size_matched.json`).

---

## E. Testing Results

- **Unit Tests (`pytest tests/ -v`)**: **20 passed, 0 failed, 0 skipped** (0.06s).
- **Dashboard (`AppTest` across all 9 pages)**: **9/9 pages passed** with zero exceptions.

---

## F. Issues Identified and Fixed

1. **CSV Field Size Limit (`_csv.Error`)** *(High)*: Fixed in `src/text_extraction.py` by raising `csv.field_size_limit`.
2. **Inline Numbered List Splitting** *(Medium)*: Fixed in `src/sentence_segmentation.py` so inline `1. ... 2. ...` markers are protected.
3. **BOM Stripping Audit Flag** *(Low)*: Fixed in `src/format_verification.py` so `bom_stripped` accurately records UTF-8/UTF-16 BOM removal.
4. **Streamlit Deprecation Warnings** *(Low)*: Replaced `use_container_width=True` with `width="stretch"` in `dashboard/app.py`.
5. **Size-Matched Domain TTR Comparison** *(Medium)*: Added `results/json/domain_comparison_size_matched.json` at equal `N = 2,500,000` tokens.
6. **Human Sentence Boundary Sample** *(Medium)*: Generated `data/validation/sentence_annotation_sample_220.jsonl` from the real cleaned corpus.

---

## G. Remaining Limitations

1. Independent human verification of `data/validation/sentence_annotation_sample_220.jsonl` is pending manual annotation.
2. Civic-domain data consists of formal PIB India governance releases rather than raw citizen-submitted complaints.
3. Upstream PIB text contains hyphen-stripped compounds (e.g., `साथसाथ`), and surface-form tokenization does not conflate morphological inflections.

---

## H. Final Completion Status

**PHASE 1 COMPLETE WITH DOCUMENTED LIMITATIONS**

The project is ready for Phase 1 faculty evaluation. Phase 2 must await official faculty guidelines.
