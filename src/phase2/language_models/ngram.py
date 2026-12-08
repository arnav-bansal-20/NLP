"""Statistical N-gram Hindi Language Models (Unigram, Bigram, Trigram) from scratch."""

from __future__ import annotations

import math
import pickle
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

from src.phase2.vocabulary import BOS_IDX, EOS_IDX, PAD_IDX, UNK_IDX, HindiVocabulary


class StatisticalNGramLM:
    """N-gram language model with Lidstone smoothing and linear interpolation."""

    def __init__(self, order: int = 3, alpha: float = 0.1, lambdas: Tuple[float, ...] | None = None):
        self.order = order
        self.alpha = alpha
        if lambdas is None:
            if order == 1:
                self.lambdas = (1.0,)
            elif order == 2:
                self.lambdas = (0.3, 0.7)
            else:
                self.lambdas = (0.1, 0.3, 0.6)
        else:
            self.lambdas = lambdas

        self.unigram: Counter = Counter()
        self.bigram: Dict[int, Counter] = defaultdict(Counter)
        self.bigram_totals: Counter = Counter()
        self.trigram: Dict[Tuple[int, int], Counter] = defaultdict(Counter)
        self.trigram_totals: Counter = Counter()
        self.total_tokens: int = 0
        self.vocab_size: int = 0
        self.train_time_sec: float = 0.0

    def fit(self, token_id_sequences: List[List[int]], vocab_size: int) -> None:
        t0 = time.time()
        self.vocab_size = vocab_size
        self.unigram.clear()
        self.bigram.clear()
        self.bigram_totals.clear()
        self.trigram.clear()
        self.trigram_totals.clear()
        self.total_tokens = 0

        for seq in token_id_sequences:
            padded = [BOS_IDX] * max(1, self.order - 1) + seq + [EOS_IDX]
            for i in range(max(1, self.order - 1), len(padded)):
                w = padded[i]
                self.unigram[w] += 1
                self.total_tokens += 1
                if self.order >= 2:
                    c1 = padded[i - 1]
                    self.bigram[c1][w] += 1
                    self.bigram_totals[c1] += 1
                if self.order >= 3:
                    c2 = (padded[i - 2], padded[i - 1])
                    self.trigram[c2][w] += 1
                    self.trigram_totals[c2] += 1

        self.train_time_sec = round(time.time() - t0, 3)

    def _p1(self, w: int) -> float:
        return (self.unigram.get(w, 0) + self.alpha) / (self.total_tokens + self.alpha * self.vocab_size)

    def _p2(self, c1: int, w: int) -> float:
        denom = self.bigram_totals.get(c1, 0) + self.alpha * self.vocab_size
        num = self.bigram[c1].get(w, 0) + self.alpha if c1 in self.bigram else self.alpha
        return num / denom

    def _p3(self, c2: Tuple[int, int], w: int) -> float:
        denom = self.trigram_totals.get(c2, 0) + self.alpha * self.vocab_size
        num = self.trigram[c2].get(w, 0) + self.alpha if c2 in self.trigram else self.alpha
        return num / denom

    def prob(self, context: Tuple[int, ...], w: int) -> float:
        """Compute interpolated conditional probability P(w | context)."""
        p1 = self._p1(w)
        if self.order == 1:
            return p1
        c1 = context[-1]
        p2 = self._p2(c1, w)
        if self.order == 2:
            return self.lambdas[0] * p1 + self.lambdas[1] * p2
        c2 = (context[-2], context[-1])
        p3 = self._p3(c2, w)
        return self.lambdas[0] * p1 + self.lambdas[1] * p2 + self.lambdas[2] * p3

    def predict_next(self, context_ids: List[int], vocab: HindiVocabulary, top_k: int = 5) -> List[Dict[str, Any]]:
        """Return top-k probable next words for a given context ID list."""
        ctx = ([BOS_IDX, BOS_IDX] + context_ids)[-2:]
        candidates = set()
        if self.order >= 3 and (ctx[-2], ctx[-1]) in self.trigram:
            candidates.update(self.trigram[(ctx[-2], ctx[-1])].keys())
        if self.order >= 2 and ctx[-1] in self.bigram:
            candidates.update(self.bigram[ctx[-1]].keys())
        if len(candidates) < top_k:
            candidates.update(w for w, _ in self.unigram.most_common(50))

        scored = []
        for wid in candidates:
            if wid in (PAD_IDX, BOS_IDX, UNK_IDX):
                continue
            scored.append((wid, self.prob(tuple(ctx), wid)))
        scored.sort(key=lambda x: -x[1])
        return [
            {"word": vocab.idx2word[wid], "probability": round(float(p), 5)}
            for wid, p in scored[:top_k]
        ]

    def evaluate(self, test_sequences: List[List[int]], max_eval_tokens: int = 50_000) -> Dict[str, Any]:
        """Evaluate perplexity, cross-entropy, NLL, and Top-1/3/5 next-word accuracy."""
        nll = 0.0
        n_toks = 0
        top1_ok = 0
        top3_ok = 0
        top5_ok = 0

        # Precompute top-5 unigram fallback
        top5_uni = [w for w, _ in self.unigram.most_common(10) if w not in (PAD_IDX, BOS_IDX)][:5]

        for seq in test_sequences:
            padded = [BOS_IDX] * max(1, self.order - 1) + seq + [EOS_IDX]
            for i in range(max(1, self.order - 1), len(padded)):
                w = padded[i]
                ctx = tuple(padded[max(0, i - 2) : i])
                p = max(self.prob(ctx, w), 1e-12)
                nll -= math.log(p)
                n_toks += 1

                # Fast top-5 candidate ranking from highest-order available context
                preds: List[int] = []
                if self.order >= 3 and len(ctx) >= 2 and (ctx[-2], ctx[-1]) in self.trigram:
                    preds = [k for k, _ in self.trigram[(ctx[-2], ctx[-1])].most_common(5)]
                elif self.order >= 2 and ctx[-1] in self.bigram:
                    preds = [k for k, _ in self.bigram[ctx[-1]].most_common(5)]
                else:
                    preds = top5_uni

                if preds:
                    if w == preds[0]:
                        top1_ok += 1
                    if w in preds[:3]:
                        top3_ok += 1
                    if w in preds[:5]:
                        top5_ok += 1

                if n_toks >= max_eval_tokens:
                    break
            if n_toks >= max_eval_tokens:
                break

        avg_nll = nll / max(1, n_toks)
        ppl = math.exp(min(avg_nll, 20.0))
        cross_ent_bits = avg_nll / math.log(2.0)
        return {
            "model_name": f"{self.order}-gram (Interpolated)",
            "order": self.order,
            "eval_tokens": n_toks,
            "nll": round(avg_nll, 4),
            "cross_entropy_bits": round(cross_ent_bits, 4),
            "perplexity": round(ppl, 2),
            "top1_accuracy": round(top1_ok / max(1, n_toks), 4),
            "top3_accuracy": round(top3_ok / max(1, n_toks), 4),
            "top5_accuracy": round(top5_ok / max(1, n_toks), 4),
            "training_time_sec": self.train_time_sec,
        }

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @classmethod
    def load(cls, path: Path) -> "StatisticalNGramLM":
        with open(path, "rb") as f:
            return pickle.load(f)
