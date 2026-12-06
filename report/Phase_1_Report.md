# CivicLens: Context-Aware Hindi Public Grievance Intelligence System Using NLP
## Phase 1 Technical & Research Report: Corpus Construction, Preprocessing, and Linguistic Analysis

**Language:** Hindi (Devanagari Script) | **Date:** December 2026 | **Phase:** 1 (Data & Linguistic Foundations)

---

## 2. Abstract
This Phase 1 report presents the design, execution, and empirical linguistic evaluation of a reproducible Hindi corpus pipeline for **CivicLens**, a context-aware public grievance intelligence system. Using five real, publicly available Hindi datasets spanning general-purpose text (AI4Bharat IndicCorp v2, Hindi Wikipedia, Hindi Wikisource XML dumps, Hindi News) and civic/governance releases (Press Information Bureau Hindi), we extracted **11,124,423** raw tokens (**258,557** types) across 171,908 documents. Through a five-stage Unicode-aware Devanagari preprocessing pipeline, we produced a **10,245,283-token** linguistically cleaned corpus for future language modeling and NER, alongside a **9,097,337-token** pure Hindi word-analysis corpus (**210,092** unique types; TTR = **0.02309**). We evaluate Hindi sentence segmentation (F1 = **0.9982** across 271 gold sentences), demonstrate an **80% overestimation** of Hindi word length when using Python `len()` versus Unicode grapheme clusters, verify Zipf's Law ($R^2 = 0.9859$) and Heaps' Law ($R^2 = 0.9817$), and quantify a **27,879-type** civic-specific vocabulary contribution.

## 3. Introduction
Public grievance redressal portals in India receive millions of citizen complaints annually in Hindi covering electricity outages, water supply disruption, sanitation, road damage, healthcare access, and administrative delays. Before training downstream classification, urgency prediction, or named entity recognition (NER) models, rigorous corpus engineering and empirical linguistic characterization are essential.

## 4. Problem Statement
Manual triage of Hindi public grievances is slow and error-prone. Automated NLP systems require a clean, de-duplicated, domain-balanced Hindi corpus that preserves Devanagari linguistic structure (matras, nukta, halant conjuncts, anusvara, chandrabindu, and sentence boundaries) while eliminating web/markup noise.

## 5. Societal Relevance
Accurate Hindi grievance intelligence enables municipal and state authorities to route urgent infrastructure failures (e.g., broken water pipelines, fallen power lines, hospital shortages) faster, improving civic accountability and service delivery.

## 6. Project Objectives
1. Collect a diverse >=5–10M token real Hindi corpus combining general and civic/governance domains.
2. Verify file formats, encodings (UTF-8/UTF-16), and line endings (CRLF/LF) using Unix and Python tooling.
3. Conduct initial and post-cleaning type-token, coverage, word-length, sentence-length, Zipf, Heaps, and domain analyses.
4. Prepare leakage-free, document-level train/validation/test splits for Phase 2+.

## 7. Scope of Phase 1
Phase 1 is strictly restricted to corpus collection, preprocessing, linguistic analysis, experimentation, observations, and reporting. No word embeddings, neural networks, NER models, or classifiers are trained in Phase 1.

## 8. Literature Review
Large-scale Indian language corpus initiatives such as AI4Bharat's IndicNLPSuite / IndicCorp (Kakwani et al., 2020) and the IndicNLP Library (Kunchukuttan, 2020) highlight the importance of script-aware normalization, deduplication, and morphological considerations for Indo-Aryan languages. Classical quantitative linguistics establishes power-law rank-frequency behavior (Zipf, 1949) and sub-linear vocabulary growth (Heaps, 1978), while Unicode Standard Annex #29 defines extended grapheme clusters for complex scripts like Devanagari.

## 9. Hindi Linguistic Characteristics
Hindi is written in the abugida **Devanagari** script (Unicode block `U+0900–U+097F`). Consonants carry an inherent schwa modified by dependent vowel signs (*matras* such as `ा, ि, ी, ु, ू, े, ै, ो, ौ`), nasalization (*anusvara* `ं`, *chandrabindu* `ँ`), *visarga* (`ः`), *nukta* (`़` for borrowed phonemes like `क़, ख़, ग़, ज़, फ़`), and *halant/virama* (`्`) to form consonant conjuncts (`क्ष, त्र, ज्ञ, स्व`). Sentence boundaries traditionally use *purn viram* (`।`) and *double danda* (`॥`) alongside `?`, `!`, and `.`.

## 10. Dataset Description and Source Information
| Dataset | License | Format | Size | Documents | Approx. Tokens | Domain | Encoding |
|---|---|---|---|---:|---:|---|---|
| AI4Bharat IndicCorp v2 (Hindi - hin_Deva) | CC0-1.0 / Public Web Crawl (AI4Bharat) | JSONL (streamed from Hugging Face) | 49.38 MB | 58013 | 3500013 | general | UTF-8 |
| Hindi Wikipedia (20231101.hi) | CC-BY-SA-3.0 / GFDL | JSONL (streamed from Wikimedia Parquet) | 33.62 MB | 2756 | 2500979 | general | UTF-8 |
| Hindi Wikisource Dump (hiwikisource) | CC-BY-SA-3.0 / Public Domain | XML + MediaWiki Markup (.xml.bz2) | 118.28 MB | 4682 | 63755 | general | UTF-8 (bzip2 compressed XML) |
| Hindi News Articles Corpus | CC-BY-SA-4.0 | CSV | 12.71 MB | 1396 | 1006459 | general | UTF-8 |
| Press Information Bureau (PIB) Hindi Governance Corpus | Government Open Data / Public Domain (PIB India) | JSONL | 50.96 MB | 105061 | 3000016 | civic_governance | UTF-8 |

## 11. Corpus Collection Methodology
All datasets were streamed/downloaded from verified public repositories (`wikimedia/wikipedia`, `ai4bharat/IndicCorpV2`, `dumps.wikimedia.org/hiwikisource`, `ganeshjcs/hindi-headline-article-generation`, and `shivam/hindi_pib_processed`) with raw files preserved unmodified under `data/raw/`. No synthetic data or paid APIs were used.

## 12. File Format and Encoding Verification
Each raw file was inspected with `file`, `file -I`, `du -h`, `wc -l`, `wc -w`, and `head`. Format conversion handled CSV (with CRLF line endings in `hindi_news.csv` converted to LF), JSONL, and bzip2-compressed Wikimedia XML + MediaWiki markup (`hiwikisource-latest-pages-articles.xml.bz2` parsed via `lxml` and `mwparserfromhell`). All extracted files were verified as strict UTF-8.

## 13. Initial Type-Token Analysis
Before aggressive cleaning, the extracted corpus contained **11,124,423** tokens, **258,557** unique types (TTR = **0.023242**), **144,776** hapax legomena (55.99% of vocab), and **35,005** dis legomena (13.54%). Raw token composition included **8.77%** punctuation, **2.28%** numerals, and **1.14%** non-Hindi tokens.

## 14. Initial Coverage Analysis
Coverage formula: $\text{Coverage}(\%) = \frac{\sum_{i=1}^{k} f_i}{N} \times 100$.

| Target Coverage (%) | Raw Min Types | Raw % of Vocab | Cleaned Min Types | Cleaned % of Vocab |
|---:|---:|---:|---:|---:|
| 10% | 3 | 0.0012% | 3 | 0.0014% |
| 20% | 9 | 0.0035% | 8 | 0.0038% |
| 25% | 13 | 0.0050% | 14 | 0.0067% |
| 50% | 173 | 0.0669% | 204 | 0.0971% |
| 75% | 1,619 | 0.6262% | 1,662 | 0.7911% |
| 80% | 2,604 | 1.0071% | 2,592 | 1.2337% |
| 90% | 8,657 | 3.3482% | 7,996 | 3.8060% |
| 95% | 23,797 | 9.2038% | 20,516 | 9.7652% |
| 99% | 147,313 | 56.9751% | 119,119 | 56.6985% |
| 100% | 258,557 | 100.0000% | 210,092 | 100.0000% |

## 15. Noise Identification
Initial inspection identified HTML tags (`</div>` in Wikipedia), CRLF line endings (`hindi_news.csv`), URLs, boilerplate news headers, zero-width characters, exact duplicate lines/documents, and hyphen-stripped joined compounds in PIB releases (e.g., `साथसाथ`, `विचारविमर्श`).

## 16. Preprocessing Methodology and Audit
| Cleaning Stage | Tokens Before | Tokens After | Tokens Removed | % Removed | Reason |
|---|---:|---:|---:|---:|---|
| 1. HTML/Unicode/Control Normalization | 11,124,423 | 10,954,153 | 170,270 | 1.53% | Strip HTML/XML tags, BOM, zero-width & control chars, apply NFC, fix orphaned Devanagari marks |
| 2. Web Noise, Emojis & Boilerplate Removal | 10,954,153 | 10,936,722 | 17,431 | 0.16% | Remove URLs, emails, @mentions, #hashtags, emojis, repeated punctuation, and boilerplate headers |
| 3. Language & Script Filtering | 10,936,722 | 10,927,706 | 9,016 | 0.08% | Filter out non-Hindi / low-Devanagari-ratio documents (<40% Devanagari) and ultra-short fragments |
| 4. Document & Sentence Deduplication | 10,927,706 | 10,245,283 | 682,423 | 6.24% | Remove exact duplicate documents and duplicate sentences within/across documents |
| 5. Word-Analysis Filtering (Non-Hindi, Numerals, Punctuation) | 10,245,283 | 9,097,337 | 1,147,946 | 11.20% | Exclude punctuation, Arabic/Devanagari numerals, and non-Hindi tokens for pure vocabulary analysis |

## 17. Cleaned Corpus Analysis
After cleaning, the pure Hindi word-analysis corpus contains **9,097,337** tokens and **210,092** unique types (TTR = **0.023094**; hapax legomena = **117,267**, 55.82%). The top 10 words (`के, में, है, की, और, को, से, का, पर, ने`) account for **22.44%** of all tokens.

![Before vs After Cleaning](../results/figures/before_vs_after_cleaning.png)

![Coverage Raw vs Cleaned](../results/figures/coverage_raw_vs_cleaned.png)

## 18. Sentence Segmentation
Rule-based Hindi sentence segmentation handles `।`, `॥`, `?`, `!`, and `.` while protecting abbreviations (`डॉ.`, `श्री.`, `प्रो.`), initials (`ए. पी. जे.`), decimals (`3.14`), URLs, ellipses, and numbered lists. On 271 manually verified gold sentences, it achieved **Precision = 1.0000**, **Recall = 0.9963**, and **F1 = 0.9982**.

## 19. Sentence Length Analysis
Across **481,017** segmented sentences: min = 1, max = 1115, **mean = 18.91 words**, **median = 16.0**, mode = 13, std dev = 16.32, P25 = 10.0, P75 = 24.0, P90 = 35.0, P95 = 45.0.

![Sentence Length Histogram](../results/figures/sentence_length_histogram.png)

![Domain Sentence Length](../results/figures/sentence_length_domain_comparison.png)

## 20. Word Length Analysis (Code Points vs Graphemes)
Python's `len()` measures Unicode code points, counting matras, halant, and nasalization marks separately. For tokens, mean code-point length is **4.2222** vs **2.3582** grapheme clusters (1.79x). For unique types, mean code-point length is **7.4206** vs **4.0289** graphemes (1.84x).

![Word Length Code Points vs Graphemes](../results/figures/word_length_cp_vs_grapheme.png)

## 21. Zipf's Law Analysis
Log-log OLS regression over the top 50,000 ranks yields slope $\alpha = -1.4666$ ($R^2 = 0.9859$); mid-range ranks (10–10,000) yield slope $= -1.1812$ ($R^2 = 0.9858$).

![Zipf's Law](../results/figures/zipf_law_cleaned.png)

## 22. Heaps' Law Analysis
Fitting $V = K \cdot N^\beta$ yields OLS log-log parameters $K = 2.3538, \beta = 0.6983$ ($R^2 = 0.9680$) and NLS parameters $K = 0.0499, \beta = 0.9479$ ($R^2 = 0.9817$), confirming sustained vocabulary growth at 9.1M tokens.

![Heaps' Law](../results/figures/heaps_law_cleaned.png)

## 23. Domain-Wise Linguistic Comparison (General vs Civic-Governance)
General Hindi (6,200,161 tokens, 182,213 types, mean sentence length 16.95 words) vs Civic/Governance Hindi (2,897,176 tokens, 61,018 types, mean sentence length 25.13 words) share a Jaccard similarity of **0.1577**, with **27,879** civic-only word types.

![Domain Civic Keywords](../results/figures/domain_civic_keywords.png)

## 24. Comparative Corpus Size Scaling Experiments
| Sample Size | Unique Types | TTR | Hapax (%) | Top-100 Cov (%) | Types for 80% Cov |
|---|---:|---:|---:|---:|---:|
| 10,000 | 2,425 | 0.24250 | 54.02% | 49.51% | 770 |
| 50,000 | 6,838 | 0.13676 | 48.27% | 47.58% | 1,237 |
| 100,000 | 10,245 | 0.10245 | 46.02% | 47.10% | 1,409 |
| 500,000 | 25,129 | 0.05026 | 43.11% | 46.14% | 1,612 |
| 1,000,000 | 36,761 | 0.03676 | 44.80% | 45.30% | 1,623 |
| 5,000,000 | 108,207 | 0.02164 | 50.88% | 44.17% | 1,899 |
| Full Corpus | 210,092 | 0.02309 | 55.82% | 42.80% | 2,592 |

## 25. Results and Visualizations
All tabular results are archived in `results/csv/` and `results/json/`, and all 300-DPI figures in `results/figures/`.

## 26. Critical Observations & 27. Meaningful Inferences
### 1. Initial vs Cleaned Type-Token & Vocabulary Analysis
- **Actual Result:** Raw corpus: 11,124,423 tokens, 258,557 types (TTR=0.02324, hapax=144,776 or 55.99%). Cleaned word corpus: 9,097,337 tokens, 210,092 types (TTR=0.02309, hapax=117,267 or 55.82%).
- **Observation:** Over 55.8% of unique Hindi word types occur only once (hapax legomena), and 80.9% occur at most 5 times, even after removing 48,465 noisy/non-Hindi/punctuation types.
- **Inference:** Hindi's rich inflectional and derivational morphology (gender, number, case postpositions, and compound forms) creates a heavy long tail of valid low-frequency word types alongside named entities.
- **Limitation:** Surface-form tokenization treats inflected variants (e.g., सड़क, सड़कें, सड़कों) as distinct types; lemmatization or subword tokenization is deferred to Phase 2.
- **Implication:** Frequency-based pruning in Phase 2 must be conservative (or use subword/FastText models) so rare civic-domain terms and local place names are not lost.

### 2. Vocabulary Coverage Analysis
- **Actual Result:** In the cleaned corpus, 204 types (0.097% of vocabulary) cover 50% of tokens; 2,592 types (1.23%) cover 80%; 20,516 types (9.77%) cover 95%; 119,119 types (56.70%) are required for 99% coverage.
- **Observation:** A tiny core of Hindi postpositions, auxiliary verbs, and conjunctions (के, में, है, की, और, को, से, का) dominates token volume, while reaching 99% coverage demands nearly 6x the vocabulary of 95%.
- **Inference:** A compact vocabulary (~20k-25k words) captures 95% of general grammatical structure, but the remaining 5% carries high semantic specificity (domain nouns, infrastructure terms, proper nouns).
- **Limitation:** Coverage is measured on unlemmatized word types; subword units (BPE/Unigram) in later phases would shift this curve.
- **Implication:** Do not remove stopwords from the LM corpus, and pair a ~25k-50k word vocabulary with subword or character n-gram representations (FastText) in Phase 2.

### 3. Multi-Stage Preprocessing & Audit
- **Actual Result:** Stage 1 (HTML/Unicode/Control) removed 170,270 tokens (1.53%); Stage 2 (Web/Emojis/Boilerplate) removed 17,431 (0.16%); Stage 3 (Script filter) removed 9,016 (0.08%); Stage 4 (Deduplication) removed 682,423 (6.24%); Stage 5 (Word-only filter) removed 1,147,946 punctuation/numeral/non-Hindi tokens (11.20%).
- **Observation:** Deduplication (6.24%) and punctuation/numeral separation (11.20%) account for the largest token reductions, while preserving 10,245,283 tokens in the LM/NER corpus.
- **Inference:** Maintaining dual variants (LM/NER corpus with punctuation & numerals vs Word-Analysis corpus) prevents destructive information loss for future NER and grievance urgency detection.
- **Limitation:** Exact SHA-256 deduplication catches identical documents/lines but not fuzzy near-duplicates; near-duplicate MinHash/semantic deduplication belongs to Phase 2.
- **Implication:** Document-level train/val/test splits created after deduplication prevent cross-split leakage.

### 4. Hindi Sentence Segmentation & Length Analysis
- **Actual Result:** Segmented 481,017 sentences (gold F1=0.9982, P=1.0000, R=0.9963). Overall mean=18.91 words, median=16.0, mode=13, p95=45.0. Civic sentences average 25.13 words (median 22.0) vs 16.95 (median 14.0) for general Hindi.
- **Observation:** Civic/governance sentences are 48% longer on average than general Hindi sentences, and 12.9% of all sentences are short (1-5 words, often titles/list items).
- **Inference:** Official governance and grievance texts use complex, multi-clause formal structures with embedded dates, schemes, and departmental references.
- **Limitation:** Rare uncatalogued abbreviations or missing spaces after purn viram (।) can still cause under-segmentation.
- **Implication:** Sequence models in Phase 2+ should support max sequence lengths of at least 64-128 tokens to cover >95% of civic sentences without truncation.

### 5. Word Length Analysis (Code Points vs Graphemes)
- **Actual Result:** Token-weighted mean length is 4.2222 code points vs 2.3582 graphemes (1.79x ratio). Type-weighted mean length is 7.4206 code points vs 4.0289 graphemes (1.84x ratio).
- **Observation:** Code-point length systematically overestimates Hindi word length by ~80% compared to grapheme clusters due to matras, halant conjuncts, anusvara, chandrabindu, and nukta.
- **Inference:** Character-level CNNs, edit-distance metrics, or length-based heuristics for Hindi must operate on grapheme clusters (or Unicode-aware subwords) rather than raw code points.
- **Limitation:** Upstream corpora that strip hyphens (e.g., साथसाथ, विचारविमर्श in PIB) artificially inflate max word length (up to 69 graphemes).
- **Implication:** Phase 2 preprocessing for citizen complaints should inspect joined/unspaced words and preserve hyphenation.

### 6. Zipf's Law & Heaps' Law
- **Actual Result:** Zipf OLS (top 50k ranks): slope=-1.4666, R²=0.9859 (mid-range 10-10k: slope=-1.1812, R²=0.9858). Heaps' Law: OLS log-log K=2.3538, β=0.6983 (R²=0.9680); NLS K=0.0499, β=0.9479 (R²=0.9817).
- **Observation:** Rank-frequency follows a strong power law (R² > 0.985) with a steeper tail than -1.0, and vocabulary continues growing robustly at 9.1M tokens.
- **Inference:** Hindi's morphological productivity and multi-source domain diversity prevent vocabulary saturation at 9M tokens.
- **Limitation:** NLS fit can overweight large-N points relative to log-log OLS; both are reported for transparency.
- **Implication:** Expanding civic grievance data in Phase 2 will continue introducing new domain-specific compound and entity types.

### 7. Domain Comparison: General vs Civic-Governance Hindi
- **Actual Result:** General: 6.20M tokens, 182,213 types. Civic: 2.90M tokens, 61,018 types. Jaccard overlap=0.1577, with 27,879 civic-only types. Civic keyword density (per 10k tokens) is higher across all 6 grievance categories (e.g., sanitation 14.69 vs 2.62; electricity 20.21 vs 7.16; administration 102.54 vs 39.62).
- **Observation:** While 98.03% of civic token occurrences use words present in the general vocabulary, 45.7% of civic word types (27,879 / 61,018) are unique to the civic corpus.
- **Inference:** Combining general Hindi (for syntactic fluency) with civic-domain Hindi (for infrastructure, utility, and administrative terminology) is essential for downstream grievance intelligence.
- **Limitation:** PIB releases represent formal administrative Hindi rather than informal citizen-written complaints; real citizen complaint phrasing will be noisier.
- **Implication:** Phase 2 should fine-tune/adapt models trained on this combined corpus using authentic citizen complaint text.

## 28. Proposed Novelty of Phase 1
1. Domain-aware Hindi corpus construction pairing general corpora with governance/civic texts.
2. Unicode-aware Devanagari preprocessing with dual LM/NER and word-analysis variants.
3. Grapheme-cluster vs code-point morphological length benchmarking.
4. Stage-by-stage quantitative preprocessing audit.
5. Empirical Zipf/Heaps and corpus-size scaling analysis for Hindi vocabulary planning.
6. Non-destructive preservation of rare names, regional terms, and punctuation.

## 29. Limitations
PIB releases represent formal administrative Hindi rather than informal citizen-written complaints; surface-form tokenization does not conflate morphological inflections; exact deduplication does not catch fuzzy near-duplicates.

## 30. Preparation for Subsequent Phases
Document-level, leakage-free splits are saved in `data/processed/splits/`: Train = 133,460 docs (8,194,660 LM tokens), Val = 16,682 docs (1,015,544 LM tokens), Test = 16,684 docs (1,035,079 LM tokens).

## 31. Conclusion
Phase 1 establishes a rigorous, reproducible 10.2M-token LM/NER and 9.1M-token word-level Hindi foundation ready for Phase 2 embeddings, language modeling, NER, and grievance classification.

## 32. References
1. Kakwani et al. (2020). *IndicNLPSuite: Monolingual Corpora, Evaluation Benchmarks and Pre-trained Multilingual Language Models for Indian Languages*. Findings of EMNLP 2020.
2. Kunchukuttan, A. (2020). *The IndicNLP Library*. https://github.com/anoopkunchukuttan/indic_nlp_library
3. Zipf, G. K. (1949). *Human Behavior and the Principle of Least Effort*. Addison-Wesley.
4. Heaps, H. S. (1978). *Information Retrieval: Computational and Theoretical Aspects*. Academic Press.
5. Manning, C. D., & Schütze, H. (1999). *Foundations of Statistical Natural Language Processing*. MIT Press.
6. Unicode Consortium (2024). *Unicode Standard Annex #29: Unicode Text Segmentation*.
