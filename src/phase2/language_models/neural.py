"""PyTorch Neural Hindi Language Models: Vanilla RNN, LSTM, and GRU."""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src.phase2.utils import save_checkpoint
from src.phase2.vocabulary import BOS_IDX, EOS_IDX, PAD_IDX


class NeuralLanguageModel(nn.Module):
    """Unified Vanilla RNN / LSTM / GRU causal language model."""

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 100,
        hidden_dim: int = 192,
        num_layers: int = 2,
        dropout: float = 0.25,
        arch: str = "lstm",
        pretrained_embeddings: Optional[np.ndarray] = None,
    ):
        super().__init__()
        self.arch = arch.lower()
        self.vocab_size = vocab_size
        self.embed_dim = embed_dim
        self.hidden_dim = hidden_dim

        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=PAD_IDX)
        if pretrained_embeddings is not None and pretrained_embeddings.shape == (vocab_size, embed_dim):
            self.embedding.weight.data.copy_(torch.from_numpy(pretrained_embeddings))

        self.drop = nn.Dropout(dropout)
        rnn_cls = {"rnn": nn.RNN, "lstm": nn.LSTM, "gru": nn.GRU}[self.arch]
        self.rnn = rnn_cls(
            embed_dim,
            hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.fc = nn.Linear(hidden_dim, vocab_size)

    def forward(self, x: torch.Tensor, hidden: Any = None) -> Tuple[torch.Tensor, Any]:
        emb = self.drop(self.embedding(x))
        out, hidden = self.rnn(emb, hidden)
        logits = self.fc(self.drop(out))
        return logits, hidden

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def build_lm_batches(sequences: List[List[int]], seq_len: int = 48, max_chunks: int = 40_000) -> Tuple[torch.Tensor, torch.Tensor]:
    """Pack token sequences into fixed-length causal (input, target) chunks."""
    inputs: List[List[int]] = []
    targets: List[List[int]] = []
    for seq in sequences:
        full = [BOS_IDX] + seq + [EOS_IDX]
        if len(full) < 4:
            continue
        for start in range(0, len(full) - 1, seq_len):
            chunk = full[start : start + seq_len + 1]
            if len(chunk) < 4:
                continue
            inp = chunk[:-1]
            tgt = chunk[1:]
            if len(inp) < seq_len:
                pad_n = seq_len - len(inp)
                inp = inp + [PAD_IDX] * pad_n
                tgt = tgt + [PAD_IDX] * pad_n
            inputs.append(inp)
            targets.append(tgt)
            if len(inputs) >= max_chunks:
                break
        if len(inputs) >= max_chunks:
            break
    return torch.tensor(inputs, dtype=torch.long), torch.tensor(targets, dtype=torch.long)


@torch.no_grad()
def evaluate_neural_lm(
    model: NeuralLanguageModel,
    loader: DataLoader,
    device: torch.device,
) -> Dict[str, Any]:
    model.eval()
    criterion = nn.CrossEntropyLoss(ignore_index=PAD_IDX, reduction="sum")
    total_loss = 0.0
    total_toks = 0
    top1 = 0
    top3 = 0
    top5 = 0

    for bx, by in loader:
        bx, by = bx.to(device), by.to(device)
        logits, _ = model(bx)
        flat_logits = logits.view(-1, model.vocab_size)
        flat_y = by.view(-1)
        total_loss += float(criterion(flat_logits, flat_y).item())

        mask = flat_y != PAD_IDX
        valid_y = flat_y[mask]
        valid_logits = flat_logits[mask]
        n = int(valid_y.numel())
        if n > 0:
            total_toks += n
            _, top5_idx = valid_logits.topk(5, dim=-1)
            top1 += int((top5_idx[:, 0] == valid_y).sum().item())
            top3 += int((top5_idx[:, :3] == valid_y.unsqueeze(1)).any(dim=1).sum().item())
            top5 += int((top5_idx == valid_y.unsqueeze(1)).any(dim=1).sum().item())

    avg_nll = total_loss / max(1, total_toks)
    return {
        "eval_tokens": total_toks,
        "loss": round(avg_nll, 4),
        "perplexity": round(math.exp(min(avg_nll, 20.0)), 2),
        "top1_accuracy": round(top1 / max(1, total_toks), 4),
        "top3_accuracy": round(top3 / max(1, total_toks), 4),
        "top5_accuracy": round(top5 / max(1, total_toks), 4),
    }


def train_neural_lm(
    arch: str,
    train_seqs: List[List[int]],
    val_seqs: List[List[int]],
    vocab_size: int,
    embed_dim: int = 100,
    hidden_dim: int = 192,
    seq_len: int = 48,
    epochs: int = 5,
    batch_size: int = 64,
    lr: float = 0.002,
    pretrained_embeddings: Optional[np.ndarray] = None,
    checkpoint_path: Optional[Path] = None,
    device: torch.device = torch.device("cpu"),
    max_train_chunks: int = 12_000,
) -> Tuple[NeuralLanguageModel, Dict[str, Any]]:
    """Train RNN/LSTM/GRU LM with gradient clipping, LR scheduling, early stopping, and checkpointing."""
    tr_x, tr_y = build_lm_batches(train_seqs, seq_len=seq_len, max_chunks=max_train_chunks)
    va_x, va_y = build_lm_batches(val_seqs, seq_len=seq_len, max_chunks=5_000)

    tr_loader = DataLoader(TensorDataset(tr_x, tr_y), batch_size=batch_size, shuffle=True)
    va_loader = DataLoader(TensorDataset(va_x, va_y), batch_size=batch_size, shuffle=False)

    model = NeuralLanguageModel(
        vocab_size=vocab_size,
        embed_dim=embed_dim,
        hidden_dim=hidden_dim,
        arch=arch,
        pretrained_embeddings=pretrained_embeddings,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=1)
    criterion = nn.CrossEntropyLoss(ignore_index=PAD_IDX)

    best_val_loss = float("inf")
    best_state = None
    history: List[Dict[str, Any]] = []
    t0 = time.time()

    for ep in range(1, epochs + 1):
        model.train()
        ep_loss = 0.0
        steps = 0
        for bx, by in tr_loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            logits, _ = model(bx)
            loss = criterion(logits.view(-1, vocab_size), by.view(-1))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            ep_loss += float(loss.item())
            steps += 1

        tr_loss = ep_loss / max(1, steps)
        val_metrics = evaluate_neural_lm(model, va_loader, device)
        scheduler.step(val_metrics["loss"])

        history.append(
            {
                "epoch": ep,
                "train_loss": round(tr_loss, 4),
                "val_loss": val_metrics["loss"],
                "val_perplexity": val_metrics["perplexity"],
                "val_top1": val_metrics["top1_accuracy"],
            }
        )
        if val_metrics["loss"] < best_val_loss:
            best_val_loss = val_metrics["loss"]
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            if checkpoint_path:
                save_checkpoint(
                    {
                        "arch": arch,
                        "vocab_size": vocab_size,
                        "embed_dim": embed_dim,
                        "hidden_dim": hidden_dim,
                        "state_dict": best_state,
                        "epoch": ep,
                        "val_loss": best_val_loss,
                    },
                    checkpoint_path,
                )

    if best_state is not None:
        model.load_state_dict(best_state)

    return model, {
        "arch": arch.upper(),
        "pretrained_init": pretrained_embeddings is not None,
        "parameters": model.count_parameters(),
        "train_chunks": len(tr_x),
        "epochs": epochs,
        "training_time_sec": round(time.time() - t0, 2),
        "best_val_loss": round(best_val_loss, 4),
        "best_val_perplexity": round(math.exp(min(best_val_loss, 20.0)), 2),
        "history": history,
    }
