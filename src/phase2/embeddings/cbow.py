"""Word2Vec CBOW (Continuous Bag of Words) with Negative Sampling in PyTorch."""

from __future__ import annotations

import math
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset


class CBOWDataset(Dataset):
    """Generates (context_ids, target_id) pairs with frequent-word subsampling."""

    def __init__(
        self,
        sequences: List[List[int]],
        word_counts: np.ndarray,
        window_size: int = 4,
        subsample_t: float = 1e-4,
        max_pairs: int = 800_000,
        seed: int = 42,
    ):
        rng = np.random.default_rng(seed)
        total = float(np.sum(word_counts)) + 1e-9
        freqs = word_counts / total
        keep_prob = np.minimum(1.0, (np.sqrt(freqs / subsample_t) + 1.0) * (subsample_t / (freqs + 1e-12)))

        self.contexts: List[List[int]] = []
        self.targets: List[int] = []
        ctx_len = 2 * window_size

        for seq in sequences:
            sub = [wid for wid in seq if wid > 3 and rng.random() < keep_prob[wid]]
            n = len(sub)
            for i in range(n):
                target = sub[i]
                left = sub[max(0, i - window_size) : i]
                right = sub[i + 1 : min(n, i + window_size + 1)]
                ctx = left + right
                if not ctx:
                    continue
                if len(ctx) < ctx_len:
                    ctx = ctx + [0] * (ctx_len - len(ctx))
                self.contexts.append(ctx[:ctx_len])
                self.targets.append(target)
                if len(self.targets) >= max_pairs:
                    break
            if len(self.targets) >= max_pairs:
                break

        self.contexts_arr = np.array(self.contexts, dtype=np.int64)
        self.targets_arr = np.array(self.targets, dtype=np.int64)

    def __len__(self) -> int:
        return len(self.targets_arr)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return torch.from_numpy(self.contexts_arr[idx]), torch.from_numpy(np.array(self.targets_arr[idx]))


class CBOWModel(nn.Module):
    def __init__(self, vocab_size: int, embed_dim: int):
        super().__init__()
        self.in_embed = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.out_embed = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        nn.init.uniform_(self.in_embed.weight, -0.5 / embed_dim, 0.5 / embed_dim)
        nn.init.zeros_(self.out_embed.weight)

    def forward(self, contexts: torch.Tensor, targets: torch.Tensor, negatives: torch.Tensor) -> torch.Tensor:
        mask = (contexts != 0).unsqueeze(-1).float()
        ctx_vecs = self.in_embed(contexts) * mask
        denom = mask.sum(dim=1).clamp(min=1.0)
        h = ctx_vecs.sum(dim=1) / denom  # (B, D)

        pos_v = self.out_embed(targets)  # (B, D)
        pos_score = torch.sum(h * pos_v, dim=1)
        pos_loss = F.logsigmoid(pos_score)

        neg_v = self.out_embed(negatives)  # (B, K, D)
        neg_score = torch.bmm(neg_v, h.unsqueeze(-1)).squeeze(-1)  # (B, K)
        neg_loss = F.logsigmoid(-neg_score).sum(dim=1)

        return -(pos_loss + neg_loss).mean()

    def get_embeddings(self) -> np.ndarray:
        return self.in_embed.weight.detach().cpu().numpy()


def train_cbow(
    sequences: List[List[int]],
    vocab_size: int,
    word_counts: np.ndarray,
    embed_dim: int = 100,
    window_size: int = 4,
    num_negatives: int = 5,
    epochs: int = 4,
    batch_size: int = 1024,
    lr: float = 0.003,
    max_pairs: int = 800_000,
    device: torch.device = torch.device("cpu"),
    seed: int = 42,
) -> Tuple[CBOWModel, Dict[str, Any]]:
    """Train CBOW with negative sampling and return model + training history."""
    dataset = CBOWDataset(sequences, word_counts, window_size=window_size, max_pairs=max_pairs, seed=seed)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=False)

    # Unigram^0.75 noise distribution
    probs = np.power(np.maximum(word_counts, 1.0), 0.75)
    probs[:4] = 0.0
    probs /= probs.sum()
    probs_tensor = torch.tensor(probs, dtype=torch.float32)

    model = CBOWModel(vocab_size, embed_dim).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    history: List[Dict[str, Any]] = []
    t0 = time.time()
    for ep in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        steps = 0
        for ctx, tgt in loader:
            ctx = ctx.to(device)
            tgt = tgt.to(device)
            negs = torch.multinomial(probs_tensor, ctx.size(0) * num_negatives, replacement=True).view(ctx.size(0), num_negatives).to(device)

            optimizer.zero_grad()
            loss = model(ctx, tgt, negs)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item())
            steps += 1
        avg_loss = total_loss / max(1, steps)
        history.append({"epoch": ep, "loss": round(avg_loss, 4)})

    elapsed = round(time.time() - t0, 2)
    return model, {
        "algorithm": "CBOW",
        "embed_dim": embed_dim,
        "window_size": window_size,
        "num_negatives": num_negatives,
        "num_pairs": len(dataset),
        "epochs": epochs,
        "training_time_sec": elapsed,
        "history": history,
    }
