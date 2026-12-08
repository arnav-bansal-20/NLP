#!/usr/bin/env python3
"""Train and evaluate Hindi NER models (CRF, BiLSTM, BiLSTM-CRF) on WikiAnn Hindi."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.phase2.dataset_preparation import WIKIANN_TAGS
from src.phase2.ner.bilstm_crf import train_neural_ner
from src.phase2.ner.crf import extract_civic_entities_rule_based, extract_spans, train_crf_ner, word2features
from src.phase2.utils import get_device, load_phase2_config, resolve_p2_path, save_json, set_all_seeds
from src.tokenizer import tokenize_general


def load_ner_split(path: Path, max_samples: int | None = None) -> Tuple[List[List[str]], List[List[str]]]:
    sents, tags = [], []
    with open(path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if max_samples and i >= max_samples:
                break
            if line.strip():
                obj = json.loads(line)
                sents.append(obj["tokens"])
                tags.append(obj["tags"])
    return sents, tags


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Hindi NER models on WikiAnn Hindi.")
    parser.add_argument("--profile", choices=["development", "standard", "full"], default="standard")
    args = parser.parse_args()

    cfg = load_phase2_config()
    set_all_seeds(cfg["project"]["random_seed"])
    device = get_device(cfg["project"]["device"])
    prof = cfg["profiles"][args.profile]

    sup_dir = resolve_p2_path(cfg["paths"]["supervised_dir"]) / "wikiann_hi"
    models_dir = resolve_p2_path(cfg["paths"]["models_dir"]) / "ner"
    models_dir.mkdir(parents=True, exist_ok=True)
    json_dir = resolve_p2_path(cfg["paths"]["json_dir"])

    tr_s, tr_t = load_ner_split(sup_dir / "train.jsonl", prof["ner_max_train"])
    va_s, va_t = load_ner_split(sup_dir / "validation.jsonl")
    te_s, te_t = load_ner_split(sup_dir / "test.jsonl")
    print(f"WikiAnn Hindi: train={len(tr_s)}, val={len(va_s)}, test={len(te_s)}")

    results: List[Dict] = []

    crf_model, crf_metrics = train_crf_ner(tr_s, tr_t, te_s, te_t, save_path=models_dir / "crf_wikiann.pkl")
    results.append(crf_metrics)
    print(f"CRF: P={crf_metrics['precision']} R={crf_metrics['recall']} F1={crf_metrics['f1']}")

    bilstm_m, bilstm_metrics, _ = train_neural_ner(
        tr_s, tr_t, va_s, va_t, te_s, te_t,
        tag_list=WIKIANN_TAGS, use_crf=False,
        embed_dim=prof["embedding_dim"], epochs=prof["ner_epochs"],
        checkpoint_path=models_dir / "bilstm_wikiann.pt", device=device,
    )
    results.append(bilstm_metrics)
    print(f"BiLSTM: P={bilstm_metrics['precision']} R={bilstm_metrics['recall']} F1={bilstm_metrics['f1']}")

    bilstm_crf_m, bcrf_metrics, w2id = train_neural_ner(
        tr_s, tr_t, va_s, va_t, te_s, te_t,
        tag_list=WIKIANN_TAGS, use_crf=True,
        embed_dim=prof["embedding_dim"], epochs=prof["ner_epochs"],
        checkpoint_path=models_dir / "bilstm_crf_wikiann.pt", device=device,
    )
    results.append(bcrf_metrics)
    print(f"BiLSTM-CRF: P={bcrf_metrics['precision']} R={bcrf_metrics['recall']} F1={bcrf_metrics['f1']}")

    # Demo extraction on sample civic sentence
    sample = "दिल्ली के रोहिणी क्षेत्र में पिछले तीन दिनों से पानी की आपूर्ति बंद है।"
    toks = tokenize_general(sample)
    crf_tags = crf_model.predict_single([word2features(toks, i) for i in range(len(toks))])
    learned_spans = [{"text": " ".join(toks[s:e]), "type": t, "source": "crf_wikiann"} for s, e, t in sorted(extract_spans(toks, crf_tags))]
    rule_spans = extract_civic_entities_rule_based(sample)

    save_json(
        {
            "dataset": "WikiAnn Hindi (PER, LOC, ORG)",
            "models": results,
            "sample_demo": {"input": sample, "learned_ner": learned_spans, "rule_based_civic": rule_spans},
        },
        json_dir / "ner_evaluation.json",
    )


if __name__ == "__main__":
    main()
