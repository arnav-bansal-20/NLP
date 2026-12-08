#!/usr/bin/env python3
"""Evaluate Topic Modelling, Semantic/Entity-Aware Similarity, Contextual Urgency, and Phase 2 Plots."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import accuracy_score, f1_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.phase2.similarity.entity_aware import compare_complaints_entity_aware, embedding_sentence_similarity, tfidf_pair_similarity
from src.phase2.topic_modelling.topics import run_civic_topic_modelling
from src.phase2.urgency.contextual_model import assess_urgency_decision_support
from src.phase2.utils import load_json, load_phase2_config, resolve_p2_path, save_json, set_all_seeds
from src.phase2.vocabulary import HindiVocabulary
from src.visualization import configure_devanagari_font


def evaluate_xnli_similarity(xnli_jsonl: Path, vocab: HindiVocabulary, embeddings: np.ndarray) -> Dict[str, Any]:
    """Evaluate lexical vs embedding similarity on real XNLI Hindi entailment vs contradiction pairs."""
    pairs = []
    with open(xnli_jsonl, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                obj = json.loads(line)
                if obj["label"] in (0, 2):  # 0=entailment (similar), 2=contradiction (dissimilar)
                    pairs.append(obj)

    y_true = [1 if p["label"] == 0 else 0 for p in pairs]
    tfidf_scores = [tfidf_pair_similarity(p["sentence1"], p["sentence2"]) for p in pairs]
    emb_scores = [embedding_sentence_similarity(p["sentence1"], p["sentence2"], vocab, embeddings) for p in pairs]

    # Mean similarity gap between entailment and contradiction
    ent_tfidf = float(np.mean([s for s, y in zip(tfidf_scores, y_true) if y == 1]))
    con_tfidf = float(np.mean([s for s, y in zip(tfidf_scores, y_true) if y == 0]))
    ent_emb = float(np.mean([s for s, y in zip(emb_scores, y_true) if y == 1]))
    con_emb = float(np.mean([s for s, y in zip(emb_scores, y_true) if y == 0]))

    # Threshold-based classification (median threshold)
    th_emb = 0.5 * (ent_emb + con_emb)
    preds_emb = [1 if s >= th_emb else 0 for s in emb_scores]
    return {
        "num_pairs_evaluated": len(pairs),
        "entailment_mean_tfidf": round(ent_tfidf, 4),
        "contradiction_mean_tfidf": round(con_tfidf, 4),
        "entailment_mean_embedding_sim": round(ent_emb, 4),
        "contradiction_mean_embedding_sim": round(con_emb, 4),
        "embedding_separation_accuracy": round(float(accuracy_score(y_true, preds_emb)), 4),
        "embedding_separation_f1": round(float(f1_score(y_true, preds_emb)), 4),
    }


def generate_phase2_figures(json_dir: Path, fig_dir: Path) -> None:
    configure_devanagari_font()
    fig_dir.mkdir(parents=True, exist_ok=True)

    # 1. LM Perplexity comparison
    lm_path = json_dir / "language_model_evaluation.json"
    if lm_path.exists():
        lm_data = load_json(lm_path)
        names, ppls = [], []
        for r in lm_data.get("statistical_ngrams", []):
            names.append(r["model_name"])
            ppls.append(r["perplexity"])
        for r in lm_data.get("neural_lms", []):
            names.append(r["model_name"])
            ppls.append(r["test_perplexity"])
        if names:
            fig, ax = plt.subplots(figsize=(9, 4.8))
            ax.barh(names[::-1], ppls[::-1], color="#1f4e78")
            ax.set_xlabel("Test Perplexity (Lower is Better)")
            ax.set_title("Hindi Language Model Perplexity Comparison")
            fig.tight_layout()
            fig.savefig(fig_dir / "lm_perplexity_comparison.png", dpi=300)
            plt.close(fig)

    # 2. NER F1 comparison
    ner_path = json_dir / "ner_evaluation.json"
    if ner_path.exists():
        ner_data = load_json(ner_path)
        models = ner_data.get("models", [])
        if models:
            fig, ax = plt.subplots(figsize=(7.5, 4.5))
            ax.bar([m["model_name"] for m in models], [m["f1"] for m in models], color=["#66c2a5", "#fc8d62", "#8da0cb"])
            ax.set_ylim(0, 1.0)
            ax.set_ylabel("Exact-Span F1 Score")
            ax.set_title("WikiAnn Hindi NER Performance (CRF vs BiLSTM vs BiLSTM-CRF)")
            fig.tight_layout()
            fig.savefig(fig_dir / "ner_f1_comparison.png", dpi=300)
            plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Phase 2 Topic Modelling, Similarity, Urgency & Figures.")
    parser.add_argument("--profile", choices=["development", "standard", "full"], default="standard")
    args = parser.parse_args()

    cfg = load_phase2_config()
    set_all_seeds(cfg["project"]["random_seed"])
    prof = cfg["profiles"][args.profile]

    splits_dir = resolve_p2_path(cfg["paths"]["phase1_splits_dir"])
    sup_dir = resolve_p2_path(cfg["paths"]["supervised_dir"])
    models_dir = resolve_p2_path(cfg["paths"]["models_dir"])
    json_dir = resolve_p2_path(cfg["paths"]["json_dir"])
    fig_dir = resolve_p2_path(cfg["paths"]["figures_dir"])

    vocab = HindiVocabulary.load(models_dir / "vocab_20k.json")
    emb_path = models_dir / "embeddings" / "skipgram_combined.npy"
    embeddings = np.load(emb_path) if emb_path.exists() else None

    # 1. Topic Modelling on Civic PIB corpus
    civic_texts: List[str] = []
    with open(splits_dir / "train.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                obj = json.loads(line)
                if obj.get("domain") == "civic_governance":
                    civic_texts.append(obj["text"])
                    if len(civic_texts) >= prof["topic_max_docs"]:
                        break
    topic_res = run_civic_topic_modelling(civic_texts, n_topics=8)
    save_json(topic_res, json_dir / "topic_modelling.json")
    print(f"Topic Modelling ({len(civic_texts)} civic docs): K-Means Silhouette={topic_res['kmeans_silhouette_score']}")

    # 2. Semantic & Entity-Aware Similarity
    xnli_eval = evaluate_xnli_similarity(sup_dir / "xnli_hi" / "test_pairs.jsonl", vocab, embeddings) if embeddings is not None else {}
    case_same = compare_complaints_entity_aware(
        "रोहिणी सेक्टर 5 में पानी नहीं आ रहा है।",
        "रोहिणी के सेक्टर पाँच में जल आपूर्ति बंद है।",
        vocab, embeddings,
    )
    case_diff_loc = compare_complaints_entity_aware(
        "रोहिणी सेक्टर 5 में पानी नहीं आ रहा है।",
        "मुंबई के अंधेरी क्षेत्र में पानी नहीं आ रहा है।",
        vocab, embeddings,
    )
    save_json(
        {"xnli_hindi_eval": xnli_eval, "contrastive_same_loc": case_same, "contrastive_diff_loc": case_diff_loc},
        json_dir / "similarity_evaluation.json",
    )
    print(f"Similarity: same_loc={case_same['entity_aware_score']} ({case_same['status']}) | diff_loc={case_diff_loc['entity_aware_score']} ({case_diff_loc['status']})")

    # 3. Contextual Urgency Decision-Support Demos (including negation)
    urgency_cases = [
        "हमारे घर में बिजली नहीं आ रही है।",
        "अस्पताल में बिजली नहीं आ रही है और मरीजों की जान खतरे में है।",
        "सड़क की मरम्मत हो चुकी है, अब कोई खतरा नहीं है।",
    ]
    urgency_demos = [{"text": t, **assess_urgency_decision_support(t)} for t in urgency_cases]
    save_json(
        {"status": "RULE_ASSISTED_ONLY_NO_PUBLIC_URGENCY_DATASET", "demos": urgency_demos},
        json_dir / "urgency_evaluation.json",
    )

    # 4. Generate Phase 2 Figures
    generate_phase2_figures(json_dir, fig_dir)
    print("Generated Phase 2 evaluation figures.")


if __name__ == "__main__":
    main()
