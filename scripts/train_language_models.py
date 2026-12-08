#!/usr/bin/env python3
"""Train and evaluate Statistical (N-gram) and Neural (RNN, LSTM, GRU) Hindi Language Models."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.phase2.language_models.generation import generate_hindi_text, predict_next_words_neural
from src.phase2.language_models.neural import build_lm_batches, evaluate_neural_lm, train_neural_lm
from src.phase2.language_models.ngram import StatisticalNGramLM
from src.phase2.utils import get_device, load_phase2_config, resolve_p2_path, save_json, set_all_seeds
from src.phase2.vocabulary import HindiVocabulary
from src.tokenizer import tokenize_general


def load_encoded_split(jsonl_path: Path, vocab: HindiVocabulary, max_docs: int | None = None) -> List[List[int]]:
    seqs: List[List[int]] = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if max_docs and i >= max_docs:
                break
            if line.strip():
                toks = tokenize_general(json.loads(line)["text"])
                ids = vocab.encode(toks)
                if len(ids) >= 4:
                    seqs.append(ids)
    return seqs


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Phase 2 Hindi Language Models.")
    parser.add_argument("--profile", choices=["development", "standard", "full"], default="standard")
    args = parser.parse_args()

    cfg = load_phase2_config()
    set_all_seeds(cfg["project"]["random_seed"])
    device = get_device(cfg["project"]["device"])
    prof = cfg["profiles"][args.profile]
    print(f"Using device: {device} | Profile: {args.profile}")

    splits_dir = resolve_p2_path(cfg["paths"]["phase1_splits_dir"])
    models_dir = resolve_p2_path(cfg["paths"]["models_dir"])
    lm_dir = models_dir / "language_models"
    lm_dir.mkdir(parents=True, exist_ok=True)
    json_dir = resolve_p2_path(cfg["paths"]["json_dir"])

    vocab = HindiVocabulary.load(models_dir / "vocab_20k.json")
    train_seqs = load_encoded_split(splits_dir / "train.jsonl", vocab, prof["max_train_docs"] or 30_000)
    val_seqs = load_encoded_split(splits_dir / "val.jsonl", vocab, prof["max_val_docs"] or 3_000)
    test_seqs = load_encoded_split(splits_dir / "test.jsonl", vocab, prof["max_test_docs"] or 3_000)
    print(f"LM Splits: train={len(train_seqs)}, val={len(val_seqs)}, test={len(test_seqs)}")

    # 1. Statistical N-gram models
    ngram_results: List[Dict[str, Any]] = []
    best_trigram: StatisticalNGramLM | None = None
    for order in [1, 2, 3]:
        lm = StatisticalNGramLM(order=order, alpha=0.1)
        lm.fit(train_seqs, len(vocab))
        ev = lm.evaluate(test_seqs, max_eval_tokens=50_000)
        ngram_results.append(ev)
        lm.save(lm_dir / f"ngram_{order}.pkl")
        if order == 3:
            best_trigram = lm
        print(f"{ev['model_name']}: PPL={ev['perplexity']} | Top1={ev['top1_accuracy']} | Top5={ev['top5_accuracy']}")

    # 2. Neural Language Models (Vanilla RNN, LSTM, GRU + Pretrained-Embed LSTM)
    te_x, te_y = build_lm_batches(test_seqs, seq_len=prof["lm_seq_len"], max_chunks=4_000)
    te_loader = DataLoader(TensorDataset(te_x, te_y), batch_size=prof["lm_batch_size"], shuffle=False)

    sg_path = models_dir / "embeddings" / "skipgram_combined.npy"
    sg_emb = np.load(sg_path) if sg_path.exists() else None

    neural_runs = [
        ("rnn", None, "rnn_random.pt", "Vanilla RNN (Random Init)"),
        ("lstm", None, "lstm_random.pt", "LSTM (Random Init)"),
        ("gru", None, "gru_random.pt", "GRU (Random Init)"),
    ]
    if sg_emb is not None and sg_emb.shape == (len(vocab), prof["embedding_dim"]):
        neural_runs.append(("lstm", sg_emb, "lstm_skipgram.pt", "LSTM (Skip-gram Init)"))

    neural_results: List[Dict[str, Any]] = []
    best_neural_model = None
    best_val_ppl = float("inf")

    for arch, init_emb, ckpt_name, label in neural_runs:
        model, hist = train_neural_lm(
            arch=arch,
            train_seqs=train_seqs,
            val_seqs=val_seqs,
            vocab_size=len(vocab),
            embed_dim=prof["embedding_dim"],
            hidden_dim=prof["lm_hidden_dim"],
            seq_len=prof["lm_seq_len"],
            epochs=prof["lm_epochs"],
            batch_size=prof["lm_batch_size"],
            pretrained_embeddings=init_emb,
            checkpoint_path=lm_dir / ckpt_name,
            device=device,
        )
        test_ev = evaluate_neural_lm(model, te_loader, device)
        row = {
            "model_name": label,
            "parameters": hist["parameters"],
            "training_time_sec": hist["training_time_sec"],
            "best_val_perplexity": hist["best_val_perplexity"],
            "test_perplexity": test_ev["perplexity"],
            "test_loss": test_ev["loss"],
            "test_top1_accuracy": test_ev["top1_accuracy"],
            "test_top3_accuracy": test_ev["top3_accuracy"],
            "test_top5_accuracy": test_ev["top5_accuracy"],
            "history": hist["history"],
        }
        neural_results.append(row)
        print(f"{label}: val_PPL={hist['best_val_perplexity']} | test_PPL={test_ev['perplexity']} | Top1={test_ev['top1_accuracy']}")

        if hist["best_val_perplexity"] < best_val_ppl:
            best_val_ppl = hist["best_val_perplexity"]
            best_neural_model = model

    # 3. Sample Next-Word Predictions & Controlled Generation
    samples: Dict[str, Any] = {}
    if best_trigram is not None:
        p1 = "हमारे क्षेत्र में पानी"
        samples["trigram_next_word"] = {
            "prompt": p1,
            "predictions": best_trigram.predict_next(vocab.encode(tokenize_general(p1)), vocab, top_k=5),
        }
    if best_neural_model is not None:
        p2 = "नगर निगम ने सड़क की"
        samples["neural_next_word"] = {
            "prompt": p2,
            "predictions": predict_next_words_neural(best_neural_model, vocab, p2, top_k=5, device=device),
        }
        samples["neural_generations_model_generated_label"] = {
            "prompt": p2,
            "greedy": generate_hindi_text(best_neural_model, vocab, p2, max_new_tokens=15, strategy="greedy", device=device),
            "top_k_temp08": generate_hindi_text(best_neural_model, vocab, p2, max_new_tokens=15, strategy="top_k", temperature=0.8, device=device),
            "top_p_09": generate_hindi_text(best_neural_model, vocab, p2, max_new_tokens=15, strategy="top_p", top_p=0.9, device=device),
        }

    save_json(
        {"statistical_ngrams": ngram_results, "neural_lms": neural_results, "generation_samples": samples},
        json_dir / "language_model_evaluation.json",
    )
    print(f"Saved LM results to {json_dir / 'language_model_evaluation.json'}")


if __name__ == "__main__":
    main()
