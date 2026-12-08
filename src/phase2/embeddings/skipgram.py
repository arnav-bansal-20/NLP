"""Word2Vec Skip-gram with Negative Sampling in PyTorch."""

from __future__ import annotations

import time
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset


class SkipGramDataset(Dataset):
    """Generates (center_id, context_id) pairs with frequent-word subsampling."""

    def __init__(
        self,
        sequences: List[List[int]],
        word_counts: np.ndarray,
        window_size: int = 4,
        subsample_t: float = 1e-4,
        max_pairs: int = 1_000_000,
        seed: int = 42,
    ):
        rng = np.random.default_rng(seed)
        total = float(np.sum(word_counts)) + 1e-9
        freqs = word_counts / total
        keep_prob = np.minimum(1.0, (np.sqrt(freqs / subsample_t) + 1.0) * (subsample_t / (freqs + 1e-12)))

        centers: List[int] = []
        contexts: List[int] = []

        for seq in sequences:
            sub = [wid for wid in seq if wid > 3 and rng.random() < keep_prob[wid]]
            n = len(sub)
            for i in range(n):
                c = sub[i]
                for j in range(max(0, i - window_size), min(n, i + window_size + 1)):
                    if i != j:
                        centers.append(c)
                        contexts.append(sub[j])
                        if len(centers) >= max_pairs:
                            break
                if len(centers) >= max_pairs:
                    break
            if len(centers) >= max_pairs:
                break

        self.centers = np.array(centers, dtype=np.int64)
        self.contexts = np.array(contexts, dtype=np.int64)

    def __len__(self) -> int:
        return len(self.centers)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return torch.tensor(self.centers[idx], dtype=torch.long), torch.tensor(self.contexts[idx], dtype=torch.long)


class SkipGramModel(nn.Module):
    def __init__(self, vocab_size: int, embed_dim: int):
        super().__init__()
        self.in_embed = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.out_embed = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        nn.init.uniform_(self.in_embed.weight, -0.5 / embed_dim, 0.5 / embed_dim)
        nn.init.zeros_(self.out_embed.weight)

    def forward(self, centers: torch.Tensor, positives: torch.Tensor, negatives: torch.Tensor) -> torch.Tensor:
        u = self.in_embed(centers)      # (B, D)
        v = self.out_embed(positives)   # (B, D)
        pos_loss = F.logsigmoid(torch.sum(u * v, dim=1))

        neg_v = self.out_embed(negatives)  # (B, K, D)
        neg_loss = F.logsigmoid(-torch.bmm(neg_v, u.unsqueeze(-1)).squeeze(-1)).sum(dim=1)
        return -(pos_loss + neg_loss).mean()

    def get_embeddings(self) -> np.ndarray:
        return self.in_embed.weight.detach().cpu().numpy()


def train_skipgram(
    sequences: List[List[int]],
    vocab_size: int,
    word_counts: np.ndarray,
    embed_dim: int = 100,
    window_size: int = 4,
    num_negatives: int = 5,
    epochs: int = 4,
    batch_size: int = 1024,
    lr: float = 0.003,
    max_pairs: int = 1_000_000,
    device: torch.device = torch.device("cpu"),
    seed: int = 42,
) -> Tuple[SkipGramModel, Dict[str, Any]]:
    dataset = SkipGramDataset(sequences, word_counts, window_size=window_size, max_pairs=max_pairs, seed=seed)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    probs = np.power(np.maximum(word_counts, 1.0), 0.75)
    probs[:4] = 0.0
    probs /= probs.sum()
    probs_tensor = torch.tensor(probs, dtype=torch.float32)

    model = SkipGramModel(vocab_size, embed_dim).to(device)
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
        "algorithm": "Skip-gram",
        "embed_dim": embed_dim,
        "window_size": window_size,
        "num_negatives": num_negatives,
        "num_pairs": len(dataset),
        "epochs": epochs,
        "training_time_sec": round(time.time() - t0, 2),
        "history": history,
    }
