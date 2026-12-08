"""PyTorch BiLSTM and BiLSTM-CRF models for Hindi Named Entity Recognition."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from src.phase2.ner.crf import evaluate_ner_spans
from src.phase2.utils import save_checkpoint


NER_PAD_ID = 0
NER_UNK_ID = 1


class NERDataset(Dataset):
    def __init__(self, sents: List[List[str]], tags: List[List[str]], word2id: Dict[str, int], tag2id: Dict[str, int], max_len: int = 64):
        self.x: List[List[int]] = []
        self.y: List[List[int]] = []
        self.masks: List[List[int]] = []
        for s, t in zip(sents, tags):
            s_tr = s[:max_len]
            t_tr = t[:max_len]
            L = len(s_tr)
            pad_n = max_len - L
            self.x.append([word2id.get(w, NER_UNK_ID) for w in s_tr] + [NER_PAD_ID] * pad_n)
            self.y.append([tag2id.get(tg, 0) for tg in t_tr] + [0] * pad_n)
            self.masks.append([1] * L + [0] * pad_n)

    def __len__(self) -> int:
        return len(self.x)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return (
            torch.tensor(self.x[idx], dtype=torch.long),
            torch.tensor(self.y[idx], dtype=torch.long),
            torch.tensor(self.masks[idx], dtype=torch.bool),
        )


class BiLSTMNER(nn.Module):
    """BiLSTM token classification model (also supports CRF transition layer)."""

    def __init__(self, vocab_size: int, num_tags: int, embed_dim: int = 100, hidden_dim: int = 128, use_crf: bool = True, dropout: float = 0.25):
        super().__init__()
        self.use_crf = use_crf
        self.num_tags = num_tags
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=NER_PAD_ID)
        self.drop = nn.Dropout(dropout)
        self.lstm = nn.LSTM(embed_dim, hidden_dim // 2, num_layers=1, bidirectional=True, batch_first=True)
        self.fc = nn.Linear(hidden_dim, num_tags)
        if use_crf:
            self.transitions = nn.Parameter(torch.randn(num_tags, num_tags) * 0.1)

    def _emissions(self, x: torch.Tensor) -> torch.Tensor:
        emb = self.drop(self.embedding(x))
        out, _ = self.lstm(emb)
        return self.fc(self.drop(out))

    def _crf_nll(self, emissions: torch.Tensor, tags: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        B, T, C = emissions.shape
        # Forward score (log-sum-exp over all tag sequences)
        alpha = emissions[:, 0]  # (B, C)
        for t in range(1, T):
            m = mask[:, t].unsqueeze(1).float()  # (B, 1)
            # alpha: (B, C, 1) + trans: (1, C, C) + emit: (B, 1, C)
            scores = alpha.unsqueeze(2) + self.transitions.unsqueeze(0) + emissions[:, t].unsqueeze(1)
            next_alpha = torch.logsumexp(scores, dim=1)
            alpha = next_alpha * m + alpha * (1.0 - m)
        log_z = torch.logsumexp(alpha, dim=1)

        # Gold score
        gold_score = torch.gather(emissions[:, 0], 1, tags[:, 0].unsqueeze(1)).squeeze(1)
        for t in range(1, T):
            m = mask[:, t].float()
            emit_t = torch.gather(emissions[:, t], 1, tags[:, t].unsqueeze(1)).squeeze(1)
            trans_t = self.transitions[tags[:, t - 1], tags[:, t]]
            gold_score = gold_score + (emit_t + trans_t) * m

        return (log_z - gold_score).mean()

    def forward_loss(self, x: torch.Tensor, tags: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        emissions = self._emissions(x)
        if self.use_crf:
            return self._crf_nll(emissions, tags, mask)
        loss_fn = nn.CrossEntropyLoss(reduction="none")
        ce = loss_fn(emissions.view(-1, self.num_tags), tags.view(-1))
        m_flat = mask.view(-1).float()
        return (ce * m_flat).sum() / m_flat.sum().clamp(min=1.0)

    @torch.no_grad()
    def predict(self, x: torch.Tensor, mask: torch.Tensor) -> List[List[int]]:
        emissions = self._emissions(x)
        if not self.use_crf:
            preds = emissions.argmax(dim=-1).cpu().tolist()
            lengths = mask.sum(dim=1).cpu().tolist()
            return [p[:l] for p, l in zip(preds, lengths)]

        # Viterbi decoding
        B, T, C = emissions.shape
        results: List[List[int]] = []
        lengths = mask.sum(dim=1).cpu().tolist()
        for b in range(B):
            L = int(lengths[b])
            v = emissions[b, 0]  # (C,)
            backpointers: List[torch.Tensor] = []
            for t in range(1, L):
                scores = v.unsqueeze(1) + self.transitions  # (C, C)
                best_vals, best_prev = scores.max(dim=0)
                v = best_vals + emissions[b, t]
                backpointers.append(best_prev)
            last_tag = int(v.argmax().item())
            path = [last_tag]
            for bp in reversed(backpointers):
                last_tag = int(bp[last_tag].item())
                path.append(last_tag)
            path.reverse()
            results.append(path)
        return results


def train_neural_ner(
    train_sents: List[List[str]],
    train_tags: List[List[str]],
    val_sents: List[List[str]],
    val_tags: List[List[str]],
    test_sents: List[List[str]],
    test_tags: List[List[str]],
    tag_list: List[str],
    use_crf: bool = True,
    embed_dim: int = 100,
    hidden_dim: int = 128,
    epochs: int = 6,
    batch_size: int = 64,
    lr: float = 0.003,
    checkpoint_path: Optional[Path] = None,
    device: torch.device = torch.device("cpu"),
) -> Tuple[BiLSTMNER, Dict[str, Any], Dict[str, int]]:
    word2id: Dict[str, int] = {"<PAD>": 0, "<UNK>": 1}
    for s in train_sents:
        for w in s:
            if w not in word2id:
                word2id[w] = len(word2id)
    tag2id = {t: i for i, t in enumerate(tag_list)}
    id2tag = {i: t for t, i in tag2id.items()}

    tr_ds = NERDataset(train_sents, train_tags, word2id, tag2id)
    va_ds = NERDataset(val_sents, val_tags, word2id, tag2id)
    te_ds = NERDataset(test_sents, test_tags, word2id, tag2id)

    tr_loader = DataLoader(tr_ds, batch_size=batch_size, shuffle=True)
    va_loader = DataLoader(va_ds, batch_size=batch_size, shuffle=False)
    te_loader = DataLoader(te_ds, batch_size=batch_size, shuffle=False)

    model = BiLSTMNER(len(word2id), len(tag_list), embed_dim=embed_dim, hidden_dim=hidden_dim, use_crf=use_crf).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    best_val_f1 = -1.0
    best_state = None
    t0 = time.time()

    for ep in range(1, epochs + 1):
        model.train()
        for bx, by, bm in tr_loader:
            bx, by, bm = bx.to(device), by.to(device), bm.to(device)
            optimizer.zero_grad()
            loss = model.forward_loss(bx, by, bm)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        # Validation F1
        model.eval()
        va_preds: List[List[str]] = []
        for bx, _, bm in va_loader:
            bx, bm = bx.to(device), bm.to(device)
            for p_ids in model.predict(bx, bm):
                va_preds.append([id2tag[i] for i in p_ids])
        va_ev = evaluate_ner_spans(val_sents, val_tags, va_preds)
        if va_ev["f1"] > best_val_f1:
            best_val_f1 = va_ev["f1"]
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            if checkpoint_path:
                save_checkpoint(
                    {"state_dict": best_state, "word2id": word2id, "tag_list": tag_list, "use_crf": use_crf, "embed_dim": embed_dim, "hidden_dim": hidden_dim},
                    checkpoint_path,
                )

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    te_preds: List[List[str]] = []
    for bx, _, bm in te_loader:
        bx, bm = bx.to(device), bm.to(device)
        for p_ids in model.predict(bx, bm):
            te_preds.append([id2tag[i] for i in p_ids])

    te_ev = evaluate_ner_spans(test_sents, test_tags, te_preds)
    te_ev["model_name"] = "BiLSTM-CRF" if use_crf else "BiLSTM"
    te_ev["val_f1"] = best_val_f1
    te_ev["training_time_sec"] = round(time.time() - t0, 2)
    te_ev["parameters"] = sum(p.numel() for p in model.parameters())
    return model, te_ev, word2id
