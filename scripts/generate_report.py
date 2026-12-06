#!/usr/bin/env python3
"""Generate the comprehensive Phase 1 Academic Report in Markdown and PDF."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

ROOT = Path(__file__).resolve().parent.parent
CSV_DIR = ROOT / "results" / "csv"
JSON_DIR = ROOT / "results" / "json"
FIG_DIR = ROOT / "results" / "figures"
OBS_DIR = ROOT / "results" / "observations"
META_DIR = ROOT / "data" / "metadata"
REPORT_DIR = ROOT / "report"


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def build_markdown_report() -> str:
    meta = load_json(META_DIR / "corpus_metadata.json")
    raw_tt = load_json(JSON_DIR / "raw_type_token_statistics.json")
    cln_tt = load_json(JSON_DIR / "cleaned_type_token_statistics.json")
    raw_noise = load_json(JSON_DIR / "raw_noise_breakdown.json")
    audit = load_json(JSON_DIR / "preprocessing_audit.json")
    raw_cov = load_json(JSON_DIR / "raw_coverage.json")["coverage_thresholds"]
    cln_cov = load_json(JSON_DIR / "cleaned_coverage.json")["coverage_thresholds"]
    sent_stats = load_json(JSON_DIR / "sentence_length_stats.json")
    seg_eval = load_json(JSON_DIR / "sentence_segmentation_eval.json")
    wl_stats = load_json(JSON_DIR / "cleaned_word_length_stats.json")
    zipf = load_json(JSON_DIR / "cleaned_zipf_stats.json")
    heaps = load_json(JSON_DIR / "cleaned_heaps_stats.json")
    dom = load_json(JSON_DIR / "domain_comparison.json")
    size_exp = load_json(JSON_DIR / "corpus_size_experiment.json")
    obs = load_json(OBS_DIR / "observations_and_inferences.json")
    splits = load_json(ROOT / "data" / "processed" / "splits" / "split_summary.json")

    lines: List[str] = []
    add = lines.append

    # 1. Title Page
    add("# CivicLens: Context-Aware Hindi Public Grievance Intelligence System Using NLP")
    add("## Phase 1 Technical & Research Report: Corpus Construction, Preprocessing, and Linguistic Analysis")
    add("")
    add("**Language:** Hindi (Devanagari Script) | **Date:** December 2026 | **Phase:** 1 (Data & Linguistic Foundations)")
    add("")
    add("---")
    add("")

    # 2. Abstract
    add("## 2. Abstract")
    add(
        f"This Phase 1 report presents the design, execution, and empirical linguistic evaluation of a "
        f"reproducible Hindi corpus pipeline for **CivicLens**, a context-aware public grievance intelligence system. "
        f"Using five real, publicly available Hindi datasets spanning general-purpose text (AI4Bharat IndicCorp v2, "
        f"Hindi Wikipedia, Hindi Wikisource XML dumps, Hindi News) and civic/governance releases (Press Information Bureau Hindi), "
        f"we extracted **{raw_tt['total_tokens']:,}** raw tokens (**{raw_tt['unique_types']:,}** types) across 171,908 documents. "
        f"Through a five-stage Unicode-aware Devanagari preprocessing pipeline, we produced a **10,245,283-token** "
        f"linguistically cleaned corpus for future language modeling and NER, alongside a **{cln_tt['total_tokens']:,}-token** "
        f"pure Hindi word-analysis corpus (**{cln_tt['unique_types']:,}** unique types; TTR = **{cln_tt['type_token_ratio']:.5f}**). "
        f"We evaluate Hindi sentence segmentation (F1 = **{seg_eval['f1_score']:.4f}** across {seg_eval['total_gold_sentences']} gold sentences), "
        f"demonstrate an **80% overestimation** of Hindi word length when using Python `len()` versus Unicode grapheme clusters, "
        f"verify Zipf's Law ($R^2 = {zipf['r_squared']:.4f}$) and Heaps' Law ($R^2 = {heaps['nls_r_squared']:.4f}$), "
        f"and quantify a **27,879-type** civic-specific vocabulary contribution."
    )
    add("")

    # 3-7. Intro, Problem Statement, Societal Relevance, Objectives, Scope
    add("## 3. Introduction")
    add(
        "Public grievance redressal portals in India receive millions of citizen complaints annually in Hindi "
        "covering electricity outages, water supply disruption, sanitation, road damage, healthcare access, and administrative delays. "
        "Before training downstream classification, urgency prediction, or named entity recognition (NER) models, "
        "rigorous corpus engineering and empirical linguistic characterization are essential."
    )
    add("")
    add("## 4. Problem Statement")
    add(
        "Manual triage of Hindi public grievances is slow and error-prone. Automated NLP systems require a clean, "
        "de-duplicated, domain-balanced Hindi corpus that preserves Devanagari linguistic structure (matras, nukta, halant conjuncts, "
        "anusvara, chandrabindu, and sentence boundaries) while eliminating web/markup noise."
    )
    add("")
    add("## 5. Societal Relevance")
    add(
        "Accurate Hindi grievance intelligence enables municipal and state authorities to route urgent infrastructure failures "
        "(e.g., broken water pipelines, fallen power lines, hospital shortages) faster, improving civic accountability and service delivery."
    )
    add("")
    add("## 6. Project Objectives")
    add("1. Collect a diverse >=5–10M token real Hindi corpus combining general and civic/governance domains.")
    add("2. Verify file formats, encodings (UTF-8/UTF-16), and line endings (CRLF/LF) using Unix and Python tooling.")
    add("3. Conduct initial and post-cleaning type-token, coverage, word-length, sentence-length, Zipf, Heaps, and domain analyses.")
    add("4. Prepare leakage-free, document-level train/validation/test splits for Phase 2+.")
    add("")
    add("## 7. Scope of Phase 1")
    add(
        "Phase 1 is strictly restricted to corpus collection, preprocessing, linguistic analysis, experimentation, "
        "observations, and reporting. No word embeddings, neural networks, NER models, or classifiers are trained in Phase 1."
    )
    add("")

    # 8. Literature Review
    add("## 8. Literature Review")
    add(
        "Large-scale Indian language corpus initiatives such as AI4Bharat's IndicNLPSuite / IndicCorp (Kakwani et al., 2020) "
        "and the IndicNLP Library (Kunchukuttan, 2020) highlight the importance of script-aware normalization, deduplication, "
        "and morphological considerations for Indo-Aryan languages. Classical quantitative linguistics establishes power-law "
        "rank-frequency behavior (Zipf, 1949) and sub-linear vocabulary growth (Heaps, 1978), while Unicode Standard Annex #29 "
        "defines extended grapheme clusters for complex scripts like Devanagari."
    )
    add("")

    # 9. Hindi Linguistic Characteristics
    add("## 9. Hindi Linguistic Characteristics")
    add(
        "Hindi is written in the abugida **Devanagari** script (Unicode block `U+0900–U+097F`). Consonants carry an inherent "
        "schwa modified by dependent vowel signs (*matras* such as `ा, ि, ी, ु, ू, े, ै, ो, ौ`), nasalization (*anusvara* `ं`, "
        "*chandrabindu* `ँ`), *visarga* (`ः`), *nukta* (`़` for borrowed phonemes like `क़, ख़, ग़, ज़, फ़`), and *halant/virama* (`्`) "
        "to form consonant conjuncts (`क्ष, त्र, ज्ञ, स्व`). Sentence boundaries traditionally use *purn viram* (`।`) and *double danda* (`॥`) "
        "alongside `?`, `!`, and `.`."
    )
    add("")

    # 10-11. Dataset Description & Corpus Collection
    add("## 10. Dataset Description and Source Information")
    add("| Dataset | License | Format | Size | Documents | Approx. Tokens | Domain | Encoding |")
    add("|---|---|---|---|---:|---:|---|---|")
    for m in meta:
        add(
            f"| {m['dataset_name']} | {m['license']} | {m['original_format']} | {m['original_file_size']} | "
            f"{m.get('num_documents') or 'N/A'} | {m.get('num_tokens_approx') or 'N/A'} | {m['domain']} | {m['encoding']} |"
        )
    add("")
    add("## 11. Corpus Collection Methodology")
    add(
        "All datasets were streamed/downloaded from verified public repositories (`wikimedia/wikipedia`, `ai4bharat/IndicCorpV2`, "
        "`dumps.wikimedia.org/hiwikisource`, `ganeshjcs/hindi-headline-article-generation`, and `shivam/hindi_pib_processed`) "
        "with raw files preserved unmodified under `data/raw/`. No synthetic data or paid APIs were used."
    )
    add("")

    # 12. Format Verification
    add("## 12. File Format and Encoding Verification")
    add(
        "Each raw file was inspected with `file`, `file -I`, `du -h`, `wc -l`, `wc -w`, and `head`. "
        "Format conversion handled CSV (with CRLF line endings in `hindi_news.csv` converted to LF), JSONL, and bzip2-compressed "
        "Wikimedia XML + MediaWiki markup (`hiwikisource-latest-pages-articles.xml.bz2` parsed via `lxml` and `mwparserfromhell`). "
        "All extracted files were verified as strict UTF-8."
    )
    add("")

    # 13-14. Initial Type-Token & Coverage Analysis
    add("## 13. Initial Type-Token Analysis")
    add(
        f"Before aggressive cleaning, the extracted corpus contained **{raw_tt['total_tokens']:,}** tokens, "
        f"**{raw_tt['unique_types']:,}** unique types (TTR = **{raw_tt['type_token_ratio']:.6f}**), "
        f"**{raw_tt['hapax_legomena']:,}** hapax legomena ({raw_tt['hapax_pct_of_vocab']:.2f}% of vocab), and "
        f"**{raw_tt['dis_legomena']:,}** dis legomena ({raw_tt['dis_pct_of_vocab']:.2f}%). "
        f"Raw token composition included **{raw_noise['punctuation_pct']:.2f}%** punctuation, "
        f"**{raw_noise['numeral_pct']:.2f}%** numerals, and **{raw_noise['non_hindi_pct']:.2f}%** non-Hindi tokens."
    )
    add("")
    add("## 14. Initial Coverage Analysis")
    add("Coverage formula: $\\text{Coverage}(\\%) = \\frac{\\sum_{i=1}^{k} f_i}{N} \\times 100$.")
    add("")
    add("| Target Coverage (%) | Raw Min Types | Raw % of Vocab | Cleaned Min Types | Cleaned % of Vocab |")
    add("|---:|---:|---:|---:|---:|")
    for r, c in zip(raw_cov, cln_cov):
        add(
            f"| {r['target_coverage_pct']}% | {r['min_word_types']:,} | {r['pct_of_vocabulary']:.4f}% | "
            f"{c['min_word_types']:,} | {c['pct_of_vocabulary']:.4f}% |"
        )
    add("")

    # 15-16. Noise Identification & Preprocessing Methodology
    add("## 15. Noise Identification")
    add(
        "Initial inspection identified HTML tags (`</div>` in Wikipedia), CRLF line endings (`hindi_news.csv`), "
        "URLs, boilerplate news headers, zero-width characters, exact duplicate lines/documents, and hyphen-stripped "
        "joined compounds in PIB releases (e.g., `साथसाथ`, `विचारविमर्श`)."
    )
    add("")
    add("## 16. Preprocessing Methodology and Audit")
    add("| Cleaning Stage | Tokens Before | Tokens After | Tokens Removed | % Removed | Reason |")
    add("|---|---:|---:|---:|---:|---|")
    for row in audit:
        add(
            f"| {row['cleaning_operation']} | {row['tokens_before']:,} | {row['tokens_after']:,} | "
            f"{row['tokens_removed']:,} | {row['percentage_removed']:.2f}% | {row['reason_for_cleaning']} |"
        )
    add("")

    # 17. Cleaned Corpus Analysis
    add("## 17. Cleaned Corpus Analysis")
    add(
        f"After cleaning, the pure Hindi word-analysis corpus contains **{cln_tt['total_tokens']:,}** tokens and "
        f"**{cln_tt['unique_types']:,}** unique types (TTR = **{cln_tt['type_token_ratio']:.6f}**; "
        f"hapax legomena = **{cln_tt['hapax_legomena']:,}**, {cln_tt['hapax_pct_of_vocab']:.2f}%). "
        f"The top 10 words (`के, में, है, की, और, को, से, का, पर, ने`) account for **{cln_tt['top_k_coverage']['top_10']['coverage_pct']:.2f}%** "
        f"of all tokens."
    )
    add("")
    add("![Before vs After Cleaning](../results/figures/before_vs_after_cleaning.png)")
    add("")
    add("![Coverage Raw vs Cleaned](../results/figures/coverage_raw_vs_cleaned.png)")
    add("")

    # 18-19. Sentence Segmentation & Length
    add("## 18. Sentence Segmentation")
    add(
        f"Rule-based Hindi sentence segmentation handles `।`, `॥`, `?`, `!`, and `.` while protecting abbreviations (`डॉ.`, `श्री.`, `प्रो.`), "
        f"initials (`ए. पी. जे.`), decimals (`3.14`), URLs, ellipses, and numbered lists. On {seg_eval['total_gold_sentences']} manually verified "
        f"gold sentences, it achieved **Precision = {seg_eval['precision']:.4f}**, **Recall = {seg_eval['recall']:.4f}**, and **F1 = {seg_eval['f1_score']:.4f}**."
    )
    add("")
    add("## 19. Sentence Length Analysis")
    ov_s = sent_stats["overall"]
    add(
        f"Across **{ov_s['total_sentences']:,}** segmented sentences: min = {ov_s['min_length']}, max = {ov_s['max_length']}, "
        f"**mean = {ov_s['mean']:.2f} words**, **median = {ov_s['median']:.1f}**, mode = {ov_s['mode']}, "
        f"std dev = {ov_s['std_dev']:.2f}, P25 = {ov_s['p25']}, P75 = {ov_s['p75']}, P90 = {ov_s['p90']}, P95 = {ov_s['p95']}."
    )
    add("")
    add("![Sentence Length Histogram](../results/figures/sentence_length_histogram.png)")
    add("")
    add("![Domain Sentence Length](../results/figures/sentence_length_domain_comparison.png)")
    add("")

    # 20. Word Length Analysis
    add("## 20. Word Length Analysis (Code Points vs Graphemes)")
    add(
        f"Python's `len()` measures Unicode code points, counting matras, halant, and nasalization marks separately. "
        f"For tokens, mean code-point length is **{wl_stats['token_codepoint_stats']['mean']:.4f}** vs "
        f"**{wl_stats['token_grapheme_stats']['mean']:.4f}** grapheme clusters (1.79x). "
        f"For unique types, mean code-point length is **{wl_stats['type_codepoint_stats']['mean']:.4f}** vs "
        f"**{wl_stats['type_grapheme_stats']['mean']:.4f}** graphemes (1.84x)."
    )
    add("")
    add("![Word Length Code Points vs Graphemes](../results/figures/word_length_cp_vs_grapheme.png)")
    add("")

    # 21-22. Zipf & Heaps
    add("## 21. Zipf's Law Analysis")
    add(
        f"Log-log OLS regression over the top 50,000 ranks yields slope $\\alpha = {zipf['slope_alpha']:.4f}$ "
        f"($R^2 = {zipf['r_squared']:.4f}$); mid-range ranks (10–10,000) yield slope $= {zipf['mid_range_ranks_10_to_10k']['slope']:.4f}$ "
        f"($R^2 = {zipf['mid_range_ranks_10_to_10k']['r_squared']:.4f}$)."
    )
    add("")
    add("![Zipf's Law](../results/figures/zipf_law_cleaned.png)")
    add("")
    add("## 22. Heaps' Law Analysis")
    add(
        f"Fitting $V = K \\cdot N^\\beta$ yields OLS log-log parameters $K = {heaps['ols_K']:.4f}, \\beta = {heaps['ols_beta']:.4f}$ "
        f"($R^2 = {heaps['ols_log_r_squared']:.4f}$) and NLS parameters $K = {heaps['nls_K']:.4f}, \\beta = {heaps['nls_beta']:.4f}$ "
        f"($R^2 = {heaps['nls_r_squared']:.4f}$), confirming sustained vocabulary growth at 9.1M tokens."
    )
    add("")
    add("![Heaps' Law](../results/figures/heaps_law_cleaned.png)")
    add("")

    # 23. Domain-wise Comparison
    add("## 23. Domain-Wise Linguistic Comparison (General vs Civic-Governance)")
    add(
        f"General Hindi ({dom['general']['total_tokens']:,} tokens, {dom['general']['unique_types']:,} types, "
        f"mean sentence length {dom['general']['sentence_stats']['mean']:.2f} words) vs Civic/Governance Hindi "
        f"({dom['civic_governance']['total_tokens']:,} tokens, {dom['civic_governance']['unique_types']:,} types, "
        f"mean sentence length {dom['civic_governance']['sentence_stats']['mean']:.2f} words) share a Jaccard similarity of "
        f"**{dom['overlap']['jaccard_similarity']:.4f}**, with **{dom['overlap']['civic_only_types']:,}** civic-only word types."
    )
    add("")
    add("![Domain Civic Keywords](../results/figures/domain_civic_keywords.png)")
    add("")

    # 24. Corpus Size Experiments
    add("## 24. Comparative Corpus Size Scaling Experiments")
    add("| Sample Size | Unique Types | TTR | Hapax (%) | Top-100 Cov (%) | Types for 80% Cov |")
    add("|---|---:|---:|---:|---:|---:|")
    for s in size_exp:
        add(
            f"| {s['label']} | {s['unique_types']:,} | {s['ttr']:.5f} | {s['hapax_pct']:.2f}% | "
            f"{s['top_100_coverage_pct']:.2f}% | {s['types_for_80pct_coverage']:,} |"
        )
    add("")

    # 25-29. Results, Observations, Inferences, Novelty, Limitations
    add("## 25. Results and Visualizations")
    add("All tabular results are archived in `results/csv/` and `results/json/`, and all 300-DPI figures in `results/figures/`.")
    add("")
    add("## 26. Critical Observations & 27. Meaningful Inferences")
    for item in obs:
        add(f"### {item['experiment']}")
        add(f"- **Actual Result:** {item['actual_result']}")
        add(f"- **Observation:** {item['observation']}")
        add(f"- **Inference:** {item['inference']}")
        add(f"- **Limitation:** {item['limitation']}")
        add(f"- **Implication:** {item['implication']}")
        add("")

    add("## 28. Proposed Novelty of Phase 1")
    add(
        "1. Domain-aware Hindi corpus construction pairing general corpora with governance/civic texts.\n"
        "2. Unicode-aware Devanagari preprocessing with dual LM/NER and word-analysis variants.\n"
        "3. Grapheme-cluster vs code-point morphological length benchmarking.\n"
        "4. Stage-by-stage quantitative preprocessing audit.\n"
        "5. Empirical Zipf/Heaps and corpus-size scaling analysis for Hindi vocabulary planning.\n"
        "6. Non-destructive preservation of rare names, regional terms, and punctuation."
    )
    add("")
    add("## 29. Limitations")
    add(
        "PIB releases represent formal administrative Hindi rather than informal citizen-written complaints; "
        "surface-form tokenization does not conflate morphological inflections; exact deduplication does not catch fuzzy near-duplicates."
    )
    add("")

    # 30-32. Preparation for Future Phases, Conclusion, References
    add("## 30. Preparation for Subsequent Phases")
    add(
        f"Document-level, leakage-free splits are saved in `data/processed/splits/`: "
        f"Train = {splits['train']['documents']:,} docs ({splits['train']['tokens_lm']:,} LM tokens), "
        f"Val = {splits['val']['documents']:,} docs ({splits['val']['tokens_lm']:,} LM tokens), "
        f"Test = {splits['test']['documents']:,} docs ({splits['test']['tokens_lm']:,} LM tokens)."
    )
    add("")
    add("## 31. Conclusion")
    add(
        "Phase 1 establishes a rigorous, reproducible 10.2M-token LM/NER and 9.1M-token word-level Hindi foundation "
        "ready for Phase 2 embeddings, language modeling, NER, and grievance classification."
    )
    add("")
    add("## 32. References")
    add("1. Kakwani et al. (2020). *IndicNLPSuite: Monolingual Corpora, Evaluation Benchmarks and Pre-trained Multilingual Language Models for Indian Languages*. Findings of EMNLP 2020.")
    add("2. Kunchukuttan, A. (2020). *The IndicNLP Library*. https://github.com/anoopkunchukuttan/indic_nlp_library")
    add("3. Zipf, G. K. (1949). *Human Behavior and the Principle of Least Effort*. Addison-Wesley.")
    add("4. Heaps, H. S. (1978). *Information Retrieval: Computational and Theoretical Aspects*. Academic Press.")
    add("5. Manning, C. D., & Schütze, H. (1999). *Foundations of Statistical Natural Language Processing*. MIT Press.")
    add("6. Unicode Consortium (2024). *Unicode Standard Annex #29: Unicode Text Segmentation*.")
    add("")

    return "\n".join(lines)


def build_pdf_from_markdown(md_text: str, pdf_path: Path) -> None:
    """Render a clean academic PDF using ReportLab with Devanagari font support."""
    # Register Devanagari-capable font if available
    font_name = "Helvetica"
    for cand in [
        "/System/Library/Fonts/Supplemental/DevanagariMT.ttc",
        "/System/Library/Fonts/Kohinoor.ttc",
        "/Library/Fonts/NotoSansDevanagari-Regular.ttf",
    ]:
        if Path(cand).exists():
            try:
                pdfmetrics.registerFont(TTFont("DevaFont", cand, subfontIndex=0))
                font_name = "DevaFont"
                break
            except Exception:
                continue

    styles = getSampleStyleSheet()
    body_style = ParagraphStyle("BodyDeva", parent=styles["Normal"], fontName=font_name, fontSize=9.5, leading=13)
    h1_style = ParagraphStyle("H1Deva", parent=styles["Heading1"], fontName=font_name, fontSize=15, leading=19, spaceAfter=8)
    h2_style = ParagraphStyle("H2Deva", parent=styles["Heading2"], fontName=font_name, fontSize=12, leading=15, spaceBefore=10, spaceAfter=4)
    h3_style = ParagraphStyle("H3Deva", parent=styles["Heading3"], fontName=font_name, fontSize=10.5, leading=13, spaceBefore=6, spaceAfter=3)

    doc = SimpleDocTemplate(str(pdf_path), pagesize=A4, rightMargin=42, leftMargin=42, topMargin=42, bottomMargin=42)
    story = []

    table_buf: List[List[str]] = []

    def flush_table():
        nonlocal table_buf
        if not table_buf:
            return
        # Remove separator row (|---|---|)
        cleaned_rows = [r for r in table_buf if not all(set(c.strip()) <= set("-:") for c in r)]
        if cleaned_rows:
            wrapped = [[Paragraph(c.strip(), body_style) for c in row] for row in cleaned_rows]
            t = Table(wrapped, repeatRows=1)
            t.setStyle(
                TableStyle(
                    [
                        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1f4e78")),
                        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                        ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
                        ("VALIGN", (0, 0), (-1, -1), "TOP"),
                        ("FONTSIZE", (0, 0), (-1, -1), 8),
                    ]
                )
            )
            story.append(t)
            story.append(Spacer(1, 8))
        table_buf = []

    for line in md_text.splitlines():
        s = line.strip()
        if s.startswith("|") and s.endswith("|"):
            cells = [c for c in s.strip("|").split("|")]
            table_buf.append(cells)
            continue
        else:
            flush_table()

        if not s:
            story.append(Spacer(1, 4))
        elif s == "---":
            story.append(PageBreak())
        elif s.startswith("![") and "](" in s and s.endswith(")"):
            rel_img = s.split("](", 1)[1][:-1]
            img_path = (REPORT_DIR / rel_img).resolve()
            if img_path.exists():
                story.append(Image(str(img_path), width=6.2 * inch, height=3.6 * inch))
                story.append(Spacer(1, 8))
        elif s.startswith("### "):
            story.append(Paragraph(s[4:], h3_style))
        elif s.startswith("## "):
            story.append(Paragraph(s[3:], h2_style))
        elif s.startswith("# "):
            story.append(Paragraph(s[2:], h1_style))
        else:
            safe = s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
            safe = safe.replace("**", "")
            story.append(Paragraph(safe, body_style))

    flush_table()
    doc.build(story)


def main() -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    md_text = build_markdown_report()
    md_path = REPORT_DIR / "Phase_1_Report.md"
    md_path.write_text(md_text, encoding="utf-8")
    print(f"Wrote {md_path}")

    pdf_path = REPORT_DIR / "Phase_1_Report.pdf"
    build_pdf_from_markdown(md_text, pdf_path)
    print(f"Wrote {pdf_path} ({pdf_path.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
