#!/usr/bin/env python3
"""Train and evaluate Hindi Word Embeddings (CBOW, Skip-gram, FastText, GloVe) across domains."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.phase2.embeddings.cbow import train_cbow
from src.phase2.embeddings.evaluation import evaluate_embedding_model
from src.phase2.embeddings.fasttext import train_fasttext
from src.phase2.embeddings.glove import train_glove
from src.phase2.embeddings.skipgram import train_skipgram
from src.phase2.utils import get_device, load_phase2_config, resolve_p2_path, save_json, set_all_seeds
from src.phase2.vocabulary import HindiVocabulary
from src.tokenizer import tokenize_general


def load_domain_sequences(
    train_jsonl: Path,
    vocab: HindiVocabulary,
    domain_filter: Optional[str] = None,
    max_docs: Optional[int] = None,
) -> Tuple[List[List[int]], np.ndarray]:
    """Stream training documents into encoded ID sequences and word counts."""
    seqs: List[List[int]] = []
    counts = np.zeros(len(vocab), dtype=np.int64)

    with open(train_jsonl, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            obj = json.loads(line)
            if domain_filter and obj.get("domain") != domain_filter:
                continue
            toks = tokenize_general(obj["text"])
            ids = vocab.encode(toks)
            if len(ids) >= 5:
                seqs.append(ids)
                for wid in ids:
                    counts[wid] += 1
            if max_docs and len(seqs) >= max_docs:
                break
    return seqs, counts


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Phase 2 Hindi word embeddings.")
    parser.add_argument("--profile", choices=["development", "standard", "full"], default="standard")
    args = parser.parse_args()

    cfg = load_phase2_config()
    set_all_seeds(cfg["project"]["random_seed"])
    device = get_device(cfg["project"]["device"])
    prof = cfg["profiles"][args.profile]
    print(f"Using device: {device} | Profile: {args.profile}")

    splits_dir = resolve_p2_path(cfg["paths"]["phase1_splits_dir"])
    models_dir = resolve_p2_path(cfg["paths"]["models_dir"])
    emb_dir = models_dir / "embeddings"
    emb_dir.mkdir(parents=True, exist_ok=True)
    json_dir = resolve_p2_path(cfg["paths"]["json_dir"])

    vocab = HindiVocabulary.load(models_dir / "vocab_20k.json")
    dim = prof["embedding_dim"]
    epochs = prof["embedding_epochs"]
    max_docs = prof["max_train_docs"] or 50_000

    # Load combined, general, and civic training sequences
    comb_seqs, comb_counts = load_domain_sequences(splits_dir / "train.jsonl", vocab, None, max_docs=max_docs)
    gen_seqs, gen_counts = load_domain_sequences(splits_dir / "train.jsonl", vocab, "general", max_docs=min(15000, max_docs))
    civ_seqs, civ_counts = load_domain_sequences(splits_dir / "train.jsonl", vocab, "civic_governance", max_docs=min(15000, max_docs))
    print(f"Sequences loaded: combined={len(comb_seqs)}, general={len(gen_seqs)}, civic={len(civ_seqs)}")

    all_evals: List[Dict] = []

    # 1. Combined CBOW
    cbow_m, cbow_meta = train_cbow(comb_seqs, len(vocab), comb_counts, embed_dim=dim, epochs=epochs, device=device)
    np.save(emb_dir / "cbow_combined.npy", cbow_m.get_embeddings())
    ev = evaluate_embedding_model("CBOW (Combined)", cbow_m.get_embeddings(), vocab)
    ev.update(cbow_meta)
    all_evals.append(ev)
    print(f"CBOW (Combined): time={cbow_meta['training_time_sec']}s | mean_sim={ev['mean_target_pair_similarity']}")

    # 2. Combined Skip-gram
    sg_m, sg_meta = train_skipgram(comb_seqs, len(vocab), comb_counts, embed_dim=dim, epochs=epochs, device=device)
    np.save(emb_dir / "skipgram_combined.npy", sg_m.get_embeddings())
    ev = evaluate_embedding_model("Skip-gram (Combined)", sg_m.get_embeddings(), vocab)
    ev.update(sg_meta)
    all_evals.append(ev)
    print(f"Skip-gram (Combined): time={sg_meta['training_time_sec']}s | mean_sim={ev['mean_target_pair_similarity']}")

    # 3. Combined FastText (subword-aware)
    ft_m, ft_meta = train_fasttext(comb_seqs, vocab.idx2word, comb_counts, embed_dim=dim, epochs=epochs, device=device)
    np.save(emb_dir / "fasttext_combined.npy", ft_m.get_embeddings())
    import torch
    torch.save(ft_m.state_dict(), emb_dir / "fasttext_combined.pt")
    ev = evaluate_embedding_model("FastText (Combined)", ft_m.get_embeddings(), vocab)
    ev.update(ft_meta)
    all_evals.append(ev)
    print(f"FastText (Combined): time={ft_meta['training_time_sec']}s | mean_sim={ev['mean_target_pair_similarity']}")

    # 4. Combined GloVe (sparse co-occurrence)
    gl_m, gl_meta = train_glove(comb_seqs, len(vocab), embed_dim=dim, epochs=epochs + 2, device=device)
    np.save(emb_dir / "glove_combined.npy", gl_m.get_embeddings())
    ev = evaluate_embedding_model("GloVe (Combined)", gl_m.get_embeddings(), vocab)
    ev.update(gl_meta)
    all_evals.append(ev)
    print(f"GloVe (Combined): time={gl_meta['training_time_sec']}s | mean_sim={ev['mean_target_pair_similarity']}")

    # 5. Domain-specific Skip-gram (Size-matched: General vs Civic)
    sg_gen, sg_gen_meta = train_skipgram(gen_seqs, len(vocab), gen_counts, embed_dim=dim, epochs=epochs, max_pairs=500_000, device=device)
    np.save(emb_dir / "skipgram_general.npy", sg_gen.get_embeddings())
    ev_g = evaluate_embedding_model("Skip-gram (General Only)", sg_gen.get_embeddings(), vocab)
    ev_g.update(sg_gen_meta)
    all_evals.append(ev_g)

    sg_civ, sg_civ_meta = train_skipgram(civ_seqs, len(vocab), civ_counts, embed_dim=dim, epochs=epochs, max_pairs=500_000, device=device)
    np.save(emb_dir / "skipgram_civic.npy", sg_civ.get_embeddings())
    ev_c = evaluate_embedding_model("Skip-gram (Civic Only)", sg_civ.get_embeddings(), vocab)
    ev_c.update(sg_civ_meta)
    all_evals.append(ev_c)
    print(f"Domain comparison: General mean_sim={ev_g['mean_target_pair_similarity']} vs Civic mean_sim={ev_c['mean_target_pair_similarity']}")

    save_json(all_evals, json_dir / "embedding_evaluation.json")
    print(f"Saved embedding evaluations to {json_dir / 'embedding_evaluation.json'}")


if __name__ == "__main__":
    main()
