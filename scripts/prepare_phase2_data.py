#!/usr/bin/env python3
"""Prepare Phase 2 datasets, vocabulary analysis, and annotation workflows."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.phase2.dataset_preparation import prepare_all_phase2_data
from src.phase2.utils import load_phase2_config, resolve_p2_path, save_json, set_all_seeds
from src.phase2.vocabulary import analyze_vocabulary_sizes


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare Phase 2 datasets and vocabularies.")
    parser.add_argument("--profile", choices=["development", "standard", "full"], default="standard")
    args = parser.parse_args()

    cfg = load_phase2_config()
    set_all_seeds(cfg["project"]["random_seed"])
    prof = cfg["profiles"][args.profile]

    print("=== Preparing Supervised Datasets & Annotation Workflows ===")
    registry = prepare_all_phase2_data()
    for d in registry["available_supervised"]:
        print(f" - {d['dataset_name']}: {d['total_samples']} samples")

    print("\n=== Analyzing Training Vocabulary Sizes (No Leakage) ===")
    splits_dir = resolve_p2_path(cfg["paths"]["phase1_splits_dir"])
    vocab_results, default_vocab = analyze_vocabulary_sizes(
        train_jsonl=splits_dir / "train.jsonl",
        val_jsonl=splits_dir / "val.jsonl",
        candidate_sizes=cfg["vocabulary"]["candidate_sizes"],
        min_freq=cfg["vocabulary"]["min_freq"],
        max_train_docs=prof["max_train_docs"],
        max_val_docs=prof["max_val_docs"],
    )
    json_dir = resolve_p2_path(cfg["paths"]["json_dir"])
    save_json(vocab_results, json_dir / "vocabulary_analysis.json")
    models_dir = resolve_p2_path(cfg["paths"]["models_dir"])
    default_vocab.save(models_dir / "vocab_20k.json")
    for r in vocab_results:
        print(
            f" - Vocab {r['max_size']:>6,}: actual={r['actual_vocab_size']:>6,} | "
            f"train_cov={r['coverage_pct']:.2f}% | val_oov={r['val_oov_rate_pct']:.2f}% | "
            f"mem_100d={r['estimated_embedding_mem_mb_100d']:.2f} MB"
        )


if __name__ == "__main__":
    main()
