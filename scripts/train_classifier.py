#!/usr/bin/env python3
"""Train and evaluate Hindi Classification, Explainability, and Calibration on real Hindi splits."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.phase2.classification.models import BiLSTMClassifier, evaluate_predictions, train_classical_and_embedding_classifiers
from src.phase2.explainability.explainer import explain_tfidf_prediction, token_occlusion_attribution
from src.phase2.uncertainty.calibration import evaluate_uncertainty_and_calibration
from src.phase2.utils import get_device, load_phase2_config, resolve_p2_path, save_checkpoint, save_json, set_all_seeds
from src.phase2.vocabulary import PAD_IDX, HindiVocabulary
from src.tokenizer import tokenize_general


TARGET_SOURCES = ["wikipedia_hi", "hindi_news", "hindi_pib_civic"]


def load_source_split(path: Path, max_per_class: int = 1500) -> Tuple[List[str], List[int]]:
    counts = {s: 0 for s in TARGET_SOURCES}
    texts, labels = [], []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            obj = json.loads(line)
            src = obj.get("source", "")
            if src in counts and counts[src] < max_per_class:
                texts.append(obj["text"][:1000])
                labels.append(TARGET_SOURCES.index(src))
                counts[src] += 1
            if all(v >= max_per_class for v in counts.values()):
                break
    return texts, labels


def encode_padded(texts: List[str], vocab: HindiVocabulary, max_len: int = 80) -> torch.Tensor:
    rows = []
    for t in texts:
        ids = vocab.encode(tokenize_general(t))[:max_len]
        if len(ids) < max_len:
            ids = ids + [PAD_IDX] * (max_len - len(ids))
        rows.append(ids)
    return torch.tensor(rows, dtype=torch.long)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Phase 2 Hindi Classifier & Calibration.")
    parser.add_argument("--profile", choices=["development", "standard", "full"], default="standard")
    args = parser.parse_args()

    cfg = load_phase2_config()
    set_all_seeds(cfg["project"]["random_seed"])
    device = get_device(cfg["project"]["device"])

    splits_dir = resolve_p2_path(cfg["paths"]["phase1_splits_dir"])
    models_dir = resolve_p2_path(cfg["paths"]["models_dir"])
    cls_dir = models_dir / "classification"
    emb_dir = models_dir / "embeddings"
    json_dir = resolve_p2_path(cfg["paths"]["json_dir"])

    vocab = HindiVocabulary.load(models_dir / "vocab_20k.json")
    max_per_cls = 600 if args.profile == "development" else 1500
    x_tr, y_tr = load_source_split(splits_dir / "train.jsonl", max_per_class=max_per_cls)
    x_va, y_va = load_source_split(splits_dir / "val.jsonl", max_per_class=400)
    x_te, y_te = load_source_split(splits_dir / "test.jsonl", max_per_class=400)
    print(f"Real 3-way Hindi Source/Domain Classification: train={len(x_tr)}, val={len(x_va)}, test={len(x_te)}")

    emb_gen = np.load(emb_dir / "skipgram_general.npy") if (emb_dir / "skipgram_general.npy").exists() else None
    emb_civ = np.load(emb_dir / "skipgram_civic.npy") if (emb_dir / "skipgram_civic.npy").exists() else None
    emb_comb = np.load(emb_dir / "skipgram_combined.npy") if (emb_dir / "skipgram_combined.npy").exists() else None

    results, vec, logreg = train_classical_and_embedding_classifiers(
        x_tr, y_tr, x_te, y_te, TARGET_SOURCES, vocab, emb_gen, emb_civ, emb_comb, cls_dir
    )

    # BiLSTM Classifier + Temperature Scaling Calibration
    tr_x_t = encode_padded(x_tr, vocab)
    va_x_t = encode_padded(x_va, vocab)
    te_x_t = encode_padded(x_te, vocab)

    tr_loader = DataLoader(TensorDataset(tr_x_t, torch.tensor(y_tr, dtype=torch.long)), batch_size=64, shuffle=True)
    embed_dim = emb_comb.shape[1] if emb_comb is not None else 100
    bilstm = BiLSTMClassifier(len(vocab), len(TARGET_SOURCES), embed_dim=embed_dim, pretrained=emb_comb).to(device)
    opt = torch.optim.AdamW(bilstm.parameters(), lr=0.002)
    crit = nn.CrossEntropyLoss()

    for _ in range(4):
        bilstm.train()
        for bx, by in tr_loader:
            bx, by = bx.to(device), by.to(device)
            opt.zero_grad()
            loss = crit(bilstm(bx), by)
            loss.backward()
            opt.step()

    bilstm.eval()
    with torch.no_grad():
        va_logits = bilstm(va_x_t.to(device)).cpu().numpy()
        te_logits = bilstm(te_x_t.to(device)).cpu().numpy()
    te_preds = np.argmax(te_logits, axis=1).tolist()
    results.append(evaluate_predictions(y_te, te_preds, TARGET_SOURCES, "BiLSTM (Combined Emb)", 0.0))
    save_checkpoint({"state_dict": bilstm.state_dict(), "labels": TARGET_SOURCES, "embed_dim": embed_dim}, cls_dir / "bilstm_source_cls.pt")

    cal_metrics = evaluate_uncertainty_and_calibration(va_logits, np.array(y_va), te_logits, np.array(y_te))

    # Explainability sample
    sample_civic = "मंत्रालय ने जल आपूर्ति और सड़क निर्माण परियोजना के लिए बजट स्वीकृत किया।"
    tfidf_exp = explain_tfidf_prediction(sample_civic, vec, logreg, TARGET_SOURCES, top_k=6)
    occ_exp = token_occlusion_attribution(sample_civic, bilstm, vocab, device=device)

    for r in results:
        print(f" - {r['model_name']}: Acc={r['accuracy']} | MacroF1={r['macro_f1']}")

    save_json(
        {
            "task": "Real 3-way Hindi Source/Domain Classification (Wikipedia vs Hindi News vs PIB Civic)",
            "grievance_department_status": "BLOCKED_NO_PUBLIC_LABELLED_CITIZEN_COMPLAINTS (Schema ready in data/annotations/)",
            "models": results,
            "calibration": cal_metrics,
            "explainability_demo": {"text": sample_civic, "tfidf": tfidf_exp, "bilstm_occlusion": occ_exp[:8]},
        },
        json_dir / "classification_evaluation.json",
    )


if __name__ == "__main__":
    main()
