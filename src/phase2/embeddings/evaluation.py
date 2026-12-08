"""Embedding evaluation: cosine similarity, nearest neighbours, morphological pairs, and PCA."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from sklearn.decomposition import PCA

from src.phase2.vocabulary import HindiVocabulary


EVAL_WORD_GROUPS: Dict[str, List[str]] = {
    "water": ["पानी", "जल", "पेयजल"],
    "electricity": ["बिजली", "विद्युत", "ऊर्जा"],
    "roads": ["सड़क", "मार्ग", "रास्ता"],
    "health": ["अस्पताल", "चिकित्सालय", "स्वास्थ्य"],
    "morphology_boy": ["लड़का", "लड़के", "लड़कों"],
    "grievance": ["शिकायत", "समस्या", "निवेदन"],
    "sanitation": ["स्वच्छता", "सफाई", "कचरा"],
}


def normalize_matrix(mat: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(mat, axis=1, keepdims=True) + 1e-12
    return mat / norms


def cosine_sim(v1: np.ndarray, v2: np.ndarray) -> float:
    n1 = float(np.linalg.norm(v1))
    n2 = float(np.linalg.norm(v2))
    if n1 < 1e-12 or n2 < 1e-12:
        return 0.0
    return float(np.dot(v1, v2) / (n1 * n2))


def nearest_neighbors(
    word: str,
    embeddings: np.ndarray,
    vocab: HindiVocabulary,
    top_k: int = 8,
) -> List[Dict[str, Any]]:
    """Return top-k nearest neighbours by cosine similarity."""
    if word not in vocab.word2idx:
        return []
    normed = normalize_matrix(embeddings)
    q = normed[vocab.word2idx[word]]
    sims = normed @ q
    # Exclude special tokens and query word itself
    sims[:4] = -2.0
    sims[vocab.word2idx[word]] = -2.0
    top_ids = np.argsort(-sims)[:top_k]
    return [
        {"word": vocab.idx2word[int(i)], "similarity": round(float(sims[int(i)]), 4)}
        for i in top_ids
    ]


def evaluate_embedding_model(
    name: str,
    embeddings: np.ndarray,
    vocab: HindiVocabulary,
) -> Dict[str, Any]:
    """Evaluate cosine similarities across target Hindi semantic/morphological groups and compute 2D PCA."""
    pair_scores: List[Dict[str, Any]] = []
    valid_sims: List[float] = []

    for group, words in EVAL_WORD_GROUPS.items():
        w0 = words[0]
        for w_other in words[1:]:
            if w0 in vocab.word2idx and w_other in vocab.word2idx:
                s = cosine_sim(embeddings[vocab.word2idx[w0]], embeddings[vocab.word2idx[w_other]])
                valid_sims.append(s)
                pair_scores.append({"group": group, "word1": w0, "word2": w_other, "cosine_sim": round(s, 4), "in_vocab": True})
            else:
                pair_scores.append({"group": group, "word1": w0, "word2": w_other, "cosine_sim": None, "in_vocab": False})

    # Nearest neighbours for key civic words
    nn_samples = {
        w: nearest_neighbors(w, embeddings, vocab, top_k=6)
        for w in ["पानी", "बिजली", "सड़क", "अस्पताल", "शिकायत", "स्वच्छता"]
    }

    # 2D PCA coordinates for target words (for visualization)
    pca_words = [w for grp in EVAL_WORD_GROUPS.values() for w in grp if w in vocab.word2idx]
    pca_coords: List[Dict[str, Any]] = []
    if len(pca_words) >= 3:
        vecs = np.array([embeddings[vocab.word2idx[w]] for w in pca_words])
        coords = PCA(n_components=2, random_state=42).fit_transform(vecs)
        for w, (x, y) in zip(pca_words, coords):
            grp_name = next((g for g, ws in EVAL_WORD_GROUPS.items() if w in ws), "other")
            pca_coords.append({"word": w, "group": grp_name, "x": round(float(x), 4), "y": round(float(y), 4)})

    return {
        "model_name": name,
        "vocab_size": len(vocab),
        "embed_dim": int(embeddings.shape[1]),
        "mean_target_pair_similarity": round(float(np.mean(valid_sims)), 4) if valid_sims else 0.0,
        "covered_pairs": len(valid_sims),
        "total_pairs": len(pair_scores),
        "pair_scores": pair_scores,
        "nearest_neighbors": nn_samples,
        "pca_2d": pca_coords,
    }
