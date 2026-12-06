#!/usr/bin/env python3
"""End-to-end reproducible Phase 1 pipeline for CivicLens."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterator, List

from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.comparative_analysis import (
    compute_raw_noise_breakdown,
    create_reproducible_splits,
    run_corpus_size_experiment,
)
from src.coverage_analysis import compute_coverage_analysis
from src.domain_analysis import analyze_domains
from src.format_verification import ensure_utf8_and_lf, inspect_file_unix, verify_utf8_file
from src.heaps_analysis import analyze_heaps_law
from src.preprocessing import IncrementalCorpusCleaner, remove_stopwords
from src.sentence_length_analysis import analyze_sentence_lengths
from src.sentence_segmentation import evaluate_sentence_segmentation, segment_hindi_sentences
from src.text_extraction import (
    iter_csv_texts,
    iter_json_or_jsonl,
    iter_wikimedia_xml_bz2,
)
from src.tokenizer import tokenize_general
from src.type_token_analysis import compute_type_token_analysis
from src.utils import ensure_dirs, load_config, load_json, resolve_path, save_json, set_seed, setup_logging
from src.visualization import (
    configure_devanagari_font,
    plot_before_after_comparison,
    plot_coverage_curves,
    plot_domain_keywords,
    plot_heaps_curve,
    plot_sentence_length_charts,
    plot_top_words_bar,
    plot_word_length_charts,
    plot_zipf_curve,
)
from src.word_length_analysis import analyze_word_lengths
from src.zipf_analysis import analyze_zipfs_law


def extract_all_raw_sources(config: Dict[str, Any], logger) -> Path:
    """Verify raw files, convert formats/encodings, and extract unified plain-text JSONL."""
    raw_dir = resolve_path(config["paths"]["raw_dir"])
    extracted_dir = resolve_path(config["paths"]["extracted_dir"])
    intermediate_dir = resolve_path(config["paths"]["intermediate_dir"])
    json_dir = resolve_path(config["paths"]["json_dir"])
    meta_dir = resolve_path(config["paths"]["metadata_dir"])

    extracted_jsonl = extracted_dir / "extracted_corpus.jsonl"
    verification_report: List[Dict[str, Any]] = []
    conversion_stats: List[Dict[str, Any]] = []

    raw_files = sorted([p for p in raw_dir.iterdir() if p.is_file() and not p.name.startswith(".")])
    for rf in raw_files:
        logger.info("Inspecting raw file: %s", rf.name)
        verification_report.append(inspect_file_unix(rf))

    total_docs = 0
    ws_docs = 0
    ws_tokens = 0

    with open(extracted_jsonl, "w", encoding="utf-8") as fout:
        for rf in raw_files:
            if rf.name == "hiwikisource-latest-pages-articles.xml.bz2":
                logger.info("Extracting Wikimedia XML.BZ2 dump: %s", rf.name)
                for rec in tqdm(iter_wikimedia_xml_bz2(rf, max_docs=15000), desc="Extracting Wikisource XML"):
                    rec["source"] = "wikisource_hi"
                    rec["domain"] = "general"
                    fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    ws_docs += 1
                    ws_tokens += len(rec["text"].split())
                    total_docs += 1
            elif rf.suffix.lower() == ".csv":
                utf8_csv = intermediate_dir / rf.name
                conv = ensure_utf8_and_lf(rf, utf8_csv)
                conv["is_valid_utf8"] = verify_utf8_file(utf8_csv)
                conversion_stats.append(conv)
                for rec in iter_csv_texts(utf8_csv, text_column="text", title_column="title"):
                    rec["source"] = "hindi_news"
                    rec["domain"] = "general"
                    fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    total_docs += 1
            elif rf.suffix.lower() == ".jsonl":
                utf8_jsonl = intermediate_dir / rf.name
                conv = ensure_utf8_and_lf(rf, utf8_jsonl)
                conv["is_valid_utf8"] = verify_utf8_file(utf8_jsonl)
                conversion_stats.append(conv)
                for rec in iter_json_or_jsonl(utf8_jsonl):
                    fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    total_docs += 1

    save_json(
        {"raw_inspections": verification_report, "conversions": conversion_stats, "extracted_docs": total_docs},
        json_dir / "format_verification_report.json",
    )

    # Update corpus_metadata.json with Wikisource counts if present
    meta_json = meta_dir / "corpus_metadata.json"
    if meta_json.exists() and ws_docs > 0:
        meta = load_json(meta_json)
        for item in meta:
            if "Wikisource" in item.get("dataset_name", ""):
                item["num_documents"] = ws_docs
                item["num_tokens_approx"] = ws_tokens
        save_json(meta, meta_json)

    logger.info("Extracted %d total documents into %s", total_docs, extracted_jsonl)
    return extracted_jsonl


def stream_raw_tokens(extracted_jsonl: Path, max_docs: int | None = None) -> Iterator[str]:
    """Stream general tokens from extracted corpus."""
    with open(extracted_jsonl, "r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            if max_docs and idx >= max_docs:
                break
            if not line.strip():
                continue
            obj = json.loads(line)
            for tok in tokenize_general(obj.get("text", "")):
                yield tok


def main() -> None:
    parser = argparse.ArgumentParser(description="Run CivicLens Phase 1 NLP Pipeline.")
    parser.add_argument("--config", type=Path, default=None, help="Path to config.yaml")
    parser.add_argument("--max-docs", type=int, default=None, help="Optional limit on documents for fast validation")
    parser.add_argument("--skip-extraction", action="store_true", help="Reuse existing extracted_corpus.jsonl")
    args = parser.parse_args()

    config = load_config(args.config)
    ensure_dirs(config)
    set_seed(config["project"]["random_seed"])

    logs_dir = resolve_path(config["paths"]["logs_dir"])
    logger = setup_logging("run_pipeline", logs_dir / "pipeline.log")

    extracted_dir = resolve_path(config["paths"]["extracted_dir"])
    processed_dir = resolve_path(config["paths"]["processed_dir"])
    validation_dir = resolve_path(config["paths"]["validation_dir"])
    csv_dir = resolve_path(config["paths"]["csv_dir"])
    json_dir = resolve_path(config["paths"]["json_dir"])
    figures_dir = resolve_path(config["paths"]["figures_dir"])

    configure_devanagari_font(config["visualization"]["devanagari_font_paths"])

    # Step 1: Format verification & extraction
    extracted_jsonl = extracted_dir / "extracted_corpus.jsonl"
    if not args.skip_extraction or not extracted_jsonl.exists():
        extracted_jsonl = extract_all_raw_sources(config, logger)
    else:
        logger.info("Reusing existing %s", extracted_jsonl)

    # Step 2: Initial (raw) type-token, coverage, and noise breakdown
    logger.info("Running initial (raw) type-token & coverage analysis...")
    raw_freq, raw_tt_stats = compute_type_token_analysis(
        stream_raw_tokens(extracted_jsonl, args.max_docs),
        prefix="raw",
        csv_dir=csv_dir,
        json_dir=json_dir,
        growth_step=config["analysis"]["vocabulary_growth_step"],
        top_ks=config["analysis"]["top_k_words"],
    )
    raw_cov = compute_coverage_analysis(
        raw_freq,
        prefix="raw",
        csv_dir=csv_dir,
        json_dir=json_dir,
        thresholds=config["analysis"]["coverage_thresholds"],
    )
    raw_noise = compute_raw_noise_breakdown(stream_raw_tokens(extracted_jsonl, args.max_docs))
    save_json(raw_noise, json_dir / "raw_noise_breakdown.json")

    # Step 3: Multi-stage Hindi preprocessing & audit
    logger.info("Running multi-stage Hindi preprocessing & audit...")
    cleaner = IncrementalCorpusCleaner(
        min_devanagari_ratio=config["preprocessing"]["min_devanagari_ratio"],
        min_chars=config["corpus"]["min_doc_chars"],
    )
    lm_corpus_path = processed_dir / "cleaned_lm_corpus.jsonl"
    word_corpus_txt = processed_dir / "cleaned_word_corpus.txt"
    stopword_corpus_txt = processed_dir / "cleaned_stopword_filtered.txt"
    sentences_txt = processed_dir / "hindi_sentences.txt"

    general_freq: Counter = Counter()
    civic_freq: Counter = Counter()
    sentence_records: List[Dict[str, Any]] = []
    cleaning_examples: List[Dict[str, Any]] = []

    with (
        open(extracted_jsonl, "r", encoding="utf-8") as fin,
        open(lm_corpus_path, "w", encoding="utf-8") as f_lm,
        open(word_corpus_txt, "w", encoding="utf-8") as f_w,
        open(stopword_corpus_txt, "w", encoding="utf-8") as f_sw,
        open(sentences_txt, "w", encoding="utf-8") as f_sent,
    ):
        for idx, line in enumerate(tqdm(fin, desc="Preprocessing & Segmenting")):
            if args.max_docs and idx >= args.max_docs:
                break
            if not line.strip():
                continue
            doc = json.loads(line)
            lm_doc, word_tokens = cleaner.process_document(doc)
            if lm_doc is None or word_tokens is None:
                continue

            f_lm.write(json.dumps(lm_doc, ensure_ascii=False) + "\n")
            f_w.write(" ".join(word_tokens) + "\n")
            f_sw.write(" ".join(remove_stopwords(word_tokens)) + "\n")

            if len(cleaning_examples) < 15 and len(doc.get("text", "")) > 80:
                cleaning_examples.append(
                    {
                        "source": doc.get("source", ""),
                        "domain": doc.get("domain", ""),
                        "raw_snippet": doc.get("text", "")[:350],
                        "cleaned_snippet": lm_doc["text"][:350],
                    }
                )

            dom = lm_doc.get("domain", "general")
            if dom == "civic_governance":
                civic_freq.update(word_tokens)
            else:
                general_freq.update(word_tokens)

            # Sentence segmentation
            sents = segment_hindi_sentences(lm_doc["text"])
            for s in sents:
                f_sent.write(s + "\n")
                sentence_records.append({"domain": dom, "sentence": s})

    audit_table = cleaner.get_audit_table()
    with open(csv_dir / "preprocessing_audit.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(audit_table[0].keys()))
        writer.writeheader()
        writer.writerows(audit_table)
    save_json(audit_table, json_dir / "preprocessing_audit.json")
    save_json(cleaning_examples, json_dir / "cleaning_examples.json")

    # Step 4: Post-cleaning type-token & coverage analysis
    logger.info("Running post-cleaning type-token & coverage analysis...")
    def _stream_cleaned_words() -> Iterator[str]:
        with open(word_corpus_txt, "r", encoding="utf-8") as f:
            for line in f:
                for tok in line.strip().split():
                    yield tok

    cleaned_freq, cleaned_tt_stats = compute_type_token_analysis(
        _stream_cleaned_words(),
        prefix="cleaned",
        csv_dir=csv_dir,
        json_dir=json_dir,
        growth_step=config["analysis"]["vocabulary_growth_step"],
        top_ks=config["analysis"]["top_k_words"],
    )
    cleaned_cov = compute_coverage_analysis(
        cleaned_freq,
        prefix="cleaned",
        csv_dir=csv_dir,
        json_dir=json_dir,
        thresholds=config["analysis"]["coverage_thresholds"],
    )

    # Before vs After summary
    before_after = {
        "raw": {
            "total_tokens": raw_tt_stats["total_tokens"],
            "unique_types": raw_tt_stats["unique_types"],
            "ttr": raw_tt_stats["type_token_ratio"],
            "hapax_legomena": raw_tt_stats["hapax_legomena"],
            "avg_token_length_cp": raw_noise["avg_token_length_cp"],
            "avg_token_length_graphemes": raw_noise["avg_token_length_graphemes"],
            "non_hindi_pct": raw_noise["non_hindi_pct"],
            "punctuation_pct": raw_noise["punctuation_pct"],
        },
        "cleaned": {
            "total_tokens": cleaned_tt_stats["total_tokens"],
            "unique_types": cleaned_tt_stats["unique_types"],
            "ttr": cleaned_tt_stats["type_token_ratio"],
            "hapax_legomena": cleaned_tt_stats["hapax_legomena"],
            "non_hindi_pct": 0.0,
            "punctuation_pct": 0.0,
        },
    }

    # Step 5: Word length & Sentence length analysis
    logger.info("Running word length and sentence length analyses...")
    word_len_stats = analyze_word_lengths(cleaned_freq, "cleaned", csv_dir, json_dir)
    before_after["cleaned"]["avg_word_length_cp"] = word_len_stats["token_codepoint_stats"].get("mean", 0)
    before_after["cleaned"]["avg_word_length_graphemes"] = word_len_stats["token_grapheme_stats"].get("mean", 0)
    save_json(before_after, json_dir / "before_after_comparison.json")

    sent_len_stats = analyze_sentence_lengths(sentence_records, csv_dir, json_dir)

    # Evaluate sentence segmentation if gold file exists
    gold_path = validation_dir / "sentence_boundary_gold.jsonl"
    if gold_path.exists():
        gold_records = [json.loads(l) for l in open(gold_path, "r", encoding="utf-8") if l.strip()]
        seg_eval = evaluate_sentence_segmentation(gold_records)
        save_json(seg_eval, json_dir / "sentence_segmentation_eval.json")
        logger.info("Sentence segmentation F1=%.4f (P=%.4f, R=%.4f)", seg_eval["f1_score"], seg_eval["precision"], seg_eval["recall"])

    # Step 6: Zipf's Law, Heaps' Law, Domain Comparison, Corpus Size Experiments, Splits
    logger.info("Running Zipf's Law, Heaps' Law, and Domain comparisons...")
    zipf_stats = analyze_zipfs_law(cleaned_freq, "cleaned", csv_dir, json_dir)
    heaps_stats = analyze_heaps_law(csv_dir / "cleaned_vocabulary_growth.csv", "cleaned", csv_dir, json_dir)
    domain_stats = analyze_domains(general_freq, civic_freq, sent_len_stats.get("by_domain", {}), csv_dir, json_dir)

    logger.info("Running corpus size scaling experiments...")
    run_corpus_size_experiment(
        word_corpus_txt,
        config["analysis"]["corpus_size_samples"],
        config["project"]["random_seed"],
        csv_dir,
        json_dir,
    )

    logger.info("Creating reproducible train/val/test splits...")
    create_reproducible_splits(
        lm_corpus_path,
        processed_dir,
        seed=config["project"]["random_seed"],
        train_ratio=config["analysis"]["split_ratios"]["train"],
        val_ratio=config["analysis"]["split_ratios"]["val"],
    )

    # Step 7: Visualizations
    logger.info("Generating publication-quality visualizations...")
    dpi = config["visualization"]["dpi"]
    plot_coverage_curves(csv_dir / "raw_word_frequencies.csv", csv_dir / "cleaned_word_frequencies.csv", figures_dir / "coverage_raw_vs_cleaned.png", dpi=dpi)
    plot_before_after_comparison(raw_tt_stats, cleaned_tt_stats, figures_dir / "before_vs_after_cleaning.png", dpi=dpi)
    plot_top_words_bar(csv_dir / "cleaned_top_words.csv", figures_dir / "top_20_hindi_words.png", "Top 20 Most Frequent Hindi Words (Cleaned Corpus)", top_n=20, dpi=dpi)
    plot_sentence_length_charts(csv_dir / "sentence_length_distribution.csv", csv_dir / "sentence_length_buckets.csv", sent_len_stats.get("by_domain", {}), figures_dir, dpi=dpi)
    plot_word_length_charts(csv_dir / "cleaned_word_length_distribution.csv", figures_dir, dpi=dpi)
    if (csv_dir / "cleaned_zipf_data.csv").exists():
        plot_zipf_curve(csv_dir / "cleaned_zipf_data.csv", zipf_stats, figures_dir / "zipf_law_cleaned.png", dpi=dpi)
    if (csv_dir / "cleaned_heaps_fit.csv").exists():
        plot_heaps_curve(csv_dir / "cleaned_heaps_fit.csv", heaps_stats, figures_dir / "heaps_law_cleaned.png", dpi=dpi)
    plot_domain_keywords(csv_dir / "domain_civic_keywords.csv", figures_dir / "domain_civic_keywords.png", dpi=dpi)

    logger.info("=== CivicLens Phase 1 Pipeline Complete ===")


if __name__ == "__main__":
    main()
