"""Sparse Co-occurrence GloVe Embeddings in PyTorch.

Builds a memory-efficient sparse co-occurrence table (i, j, X_ij) without
materializing a dense V x V matrix, and minimizes the GloVe weighted least
squares objective:
    J = sum_{i,j} f(X_ij) * (w_i^T w_tilde_j + b_i + b_tilde_j - log(X_ij))^2
"""

from __future__ import annotations

import time
from collections import defaultdict
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


def build_sparse_cooccurrence(
    sequences: List[List[int]],
    window_size: int = 5,
    max_nnz: int = 1_500_000,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build sparse co-occurrence triples (i_ids, j_ids, x_vals) with 1/dist weighting."""
    cooc: Dict[Tuple[int, int], float] = defaultdict(float)
    for seq in sequences:
        n = len(seq)
        for i in range(n):
            wi = seq[i]
            if wi <= 3:
                continue
            for j in range(max(0, i - window_size), min(n, i + window_size + 1)):
                if i == j:
                    continue
                wj = seq[j]
                if wj <= 3:
                    continue
                cooc[(wi, wj)] += 1.0 / abs(i - j)
        if len(cooc) >= max_nnz:
            break

    items = list(cooc.items())[:max_nnz]
    i_ids = np.array([k[0] for k, _ in items], dtype=np.int64)
    j_ids = np.array([k[1] for k, _ in items], dtype=np.int64)
    x_vals = np.array([v for _, v in items], dtype=np.float32)
    return i_ids, j_ids, x_vals


class GloVeModel(nn.Module):
    def __init__(self, vocab_size: int, embed_dim: int):
        super().__init__()
        self.wi = nn.Embedding(vocab_size, embed_dim)
        self.wj = nn.Embedding(vocab_size, embed_dim)
        self.bi = nn.Embedding(vocab_size, 1)
        self.bj = nn.Embedding(vocab_size, 1)
        nn.init.uniform_(self.wi.weight, -0.5 / embed_dim, 0.5 / embed_dim)
        nn.init.uniform_(self.wj.weight, -0.5 / embed_dim, 0.5 / embed_dim)
        nn.init.zeros_(self.bi.weight)
        nn.init.zeros_(self.bj.weight)

    def forward(self, i_ids: torch.Tensor, j_ids: torch.Tensor, x_vals: torch.Tensor, x_max: float = 100.0, alpha: float = 0.75) -> torch.Tensor:
        w_i = self.wi(i_ids)
        w_j = self.wj(j_ids)
        b_i = self.bi(i_ids).squeeze(-1)
        b_j = self.bj(j_ids).squeeze(-1)

        weights = torch.pow(torch.clamp(x_vals / x_max, max=1.0), alpha)
        diff = torch.sum(w_i * w_j, dim=1) + b_i + b_j - torch.log(x_vals)
        return torch.mean(weights * (diff ** 2))

    def get_embeddings(self) -> np.ndarray:
        return (self.wi.weight.detach() + self.wj.weight.detach()).cpu().numpy()


def train_glove(
    sequences: List[List[int]],
    vocab_size: int,
    embed_dim: int = 100,
    window_size: int = 5,
    epochs: int = 8,
    batch_size: int = 4096,
    lr: float = 0.01,
    max_nnz: int = 1_500_000,
    device: torch.device = torch.device("cpu"),
) -> Tuple[GloVeModel, Dict[str, Any]]:
    i_ids, j_ids, x_vals = build_sparse_cooccurrence(sequences, window_size=window_size, max_nnz=max_nnz)
    dataset = TensorDataset(torch.from_numpy(i_ids), torch.from_numpy(j_ids), torch.from_numpy(x_vals))
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    model = GloVeModel(vocab_size, embed_dim).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    history: List[Dict[str, Any]] = []
    t0 = time.time()
    for ep in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        steps = 0
        for bi, bj, bx in loader:
            bi, bj, bx = bi.to(device), bj.to(device), bx.to(device)
            optimizer.zero_grad()
            loss = model(bi, bj, bx)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item())
            steps += 1
        history.append({"epoch": ep, "loss": round(total_loss / max(1, steps), 4)})

    return model, {
        "algorithm": "GloVe",
        "embed_dim": embed_dim,
        "window_size": window_size,
        "sparse_nnz": len(x_vals),
        "epochs": epochs,
        "training_time_sec": round(time.time() - t0, 2),
        "history": history,
    }
