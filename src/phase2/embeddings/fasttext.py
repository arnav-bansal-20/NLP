"""Subword-aware FastText Skip-gram model in PyTorch.

Represents each Hindi word as the mean of its word vector and hashed character
n-gram (n=3..6) vectors, enabling representation of rare, inflected, and OOV words.
"""

from __future__ import annotations

import hashlib
import time
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.phase2.embeddings.skipgram import SkipGramDataset


def extract_char_ngrams(word: str, min_n: int = 3, max_n: int = 6) -> List[str]:
    """Extract boundary-marked character n-grams (<word>)."""
    padded = f"<{word}>"
    ngrams: List[str] = []
    L = len(padded)
    for n in range(min_n, max_n + 1):
        if L >= n:
            for i in range(L - n + 1):
                ngrams.append(padded[i : i + n])
    return ngrams


def hash_ngram(ngram: str, num_buckets: int = 50_000) -> int:
    """Deterministic hash of character n-gram into [1, num_buckets-1] (0 reserved for pad)."""
    h = int.from_bytes(hashlib.blake2b(ngram.encode("utf-8"), digest_size=4).digest(), "little")
    return (h % (num_buckets - 1)) + 1


def build_word_subword_table(idx2word: List[str], num_buckets: int = 50_000, max_subwords: int = 16) -> np.ndarray:
    """Precompute fixed-width hashed subword IDs for every vocabulary word."""
    table = np.zeros((len(idx2word), max_subwords), dtype=np.int64)
    for wid, word in enumerate(idx2word):
        if wid < 4:
            continue
        ngs = extract_char_ngrams(word)[:max_subwords]
        for j, ng in enumerate(ngs):
            table[wid, j] = hash_ngram(ng, num_buckets)
    return table


class FastTextModel(nn.Module):
    def __init__(self, vocab_size: int, embed_dim: int, num_buckets: int = 50_000, subword_table: np.ndarray | None = None):
        super().__init__()
        self.word_embed = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.subword_embed = nn.Embedding(num_buckets, embed_dim, padding_idx=0)
        self.out_embed = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.num_buckets = num_buckets

        nn.init.uniform_(self.word_embed.weight, -0.5 / embed_dim, 0.5 / embed_dim)
        nn.init.uniform_(self.subword_embed.weight, -0.5 / embed_dim, 0.5 / embed_dim)
        nn.init.zeros_(self.out_embed.weight)

        if subword_table is not None:
            self.register_buffer("subword_table", torch.from_numpy(subword_table))
        else:
            self.register_buffer("subword_table", torch.zeros((vocab_size, 16), dtype=torch.long))

    def encode_word_ids(self, word_ids: torch.Tensor) -> torch.Tensor:
        w_vec = self.word_embed(word_ids)  # (B, D)
        sw_ids = self.subword_table[word_ids]  # (B, S)
        sw_mask = (sw_ids != 0).unsqueeze(-1).float()
        sw_vecs = self.subword_embed(sw_ids) * sw_mask
        count = 1.0 + sw_mask.sum(dim=1)  # (B, 1)
        return (w_vec + sw_vecs.sum(dim=1)) / count

    def forward(self, centers: torch.Tensor, positives: torch.Tensor, negatives: torch.Tensor) -> torch.Tensor:
        u = self.encode_word_ids(centers)
        v = self.out_embed(positives)
        pos_loss = F.logsigmoid(torch.sum(u * v, dim=1))

        neg_v = self.out_embed(negatives)
        neg_loss = F.logsigmoid(-torch.bmm(neg_v, u.unsqueeze(-1)).squeeze(-1)).sum(dim=1)
        return -(pos_loss + neg_loss).mean()

    @torch.no_grad()
    def get_embeddings(self) -> np.ndarray:
        ids = torch.arange(self.word_embed.num_embeddings, device=self.word_embed.weight.device)
        return self.encode_word_ids(ids).cpu().numpy()

    @torch.no_grad()
    def encode_oov_word(self, word: str) -> np.ndarray:
        """Compute embedding for an unseen/OOV Hindi word purely from its character n-grams."""
        ngs = extract_char_ngrams(word)
        if not ngs:
            return np.zeros(self.word_embed.embedding_dim, dtype=np.float32)
        sw_ids = torch.tensor([hash_ngram(ng, self.num_buckets) for ng in ngs], device=self.subword_embed.weight.device)
        return self.subword_embed(sw_ids).mean(dim=0).cpu().numpy()


def train_fasttext(
    sequences: List[List[int]],
    idx2word: List[str],
    word_counts: np.ndarray,
    embed_dim: int = 100,
    window_size: int = 4,
    num_negatives: int = 5,
    num_buckets: int = 50_000,
    epochs: int = 4,
    batch_size: int = 1024,
    lr: float = 0.003,
    max_pairs: int = 800_000,
    device: torch.device = torch.device("cpu"),
    seed: int = 42,
) -> Tuple[FastTextModel, Dict[str, Any]]:
    subword_table = build_word_subword_table(idx2word, num_buckets=num_buckets)
    dataset = SkipGramDataset(sequences, word_counts, window_size=window_size, max_pairs=max_pairs, seed=seed)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    probs = np.power(np.maximum(word_counts, 1.0), 0.75)
    probs[:4] = 0.0
    probs /= probs.sum()
    probs_tensor = torch.tensor(probs, dtype=torch.float32)

    model = FastTextModel(len(idx2word), embed_dim, num_buckets=num_buckets, subword_table=subword_table).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    history: List[Dict[str, Any]] = []
    t0 = time.time()
    for ep in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        steps = 0
        for cen, pos in loader:
            cen = cen.to(device)
            pos = pos.to(device)
            negs = torch.multinomial(probs_tensor, cen.size(0) * num_negatives, replacement=True).view(cen.size(0), num_negatives).to(device)

            optimizer.zero_grad()
            loss = model(cen, pos, negs)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item())
            steps += 1
        history.append({"epoch": ep, "loss": round(total_loss / max(1, steps), 4)})

    return model, {
        "algorithm": "FastText",
        "embed_dim": embed_dim,
        "window_size": window_size,
        "num_buckets": num_buckets,
        "num_pairs": len(dataset),
        "epochs": epochs,
        "training_time_sec": round(time.time() - t0, 2),
        "history": history,
    }
