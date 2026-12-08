"""Hindi vocabulary construction built strictly from training splits."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

from src.tokenizer import tokenize_general


SPECIAL_TOKENS = ["<PAD>", "<UNK>", "<BOS>", "<EOS>"]
PAD_IDX = 0
UNK_IDX = 1
BOS_IDX = 2
EOS_IDX = 3


class HindiVocabulary:
    """Reproducible word-to-index and index-to-word mapping for Hindi NLP."""

    def __init__(self, max_size: int = 20000, min_freq: int = 2):
        self.max_size = max_size
        self.min_freq = min_freq
        self.word2idx: Dict[str, int] = {tok: idx for idx, tok in enumerate(SPECIAL_TOKENS)}
        self.idx2word: List[str] = list(SPECIAL_TOKENS)
        self.word_freq: Counter = Counter()

    def build_from_tokens(self, token_lists: Iterable[List[str]]) -> Dict[str, Any]:
        """Build vocabulary from training token sequences only."""
        self.word_freq = Counter()
        total_tokens = 0
        for toks in token_lists:
            self.word_freq.update(toks)
            total_tokens += len(toks)

        self.word2idx = {tok: idx for idx, tok in enumerate(SPECIAL_TOKENS)}
        self.idx2word = list(SPECIAL_TOKENS)

        sorted_words = sorted(
            ((w, c) for w, c in self.word_freq.items() if c >= self.min_freq and w not in self.word2idx),
            key=lambda x: (-x[1], x[0]),
        )

        budget = max(0, self.max_size - len(SPECIAL_TOKENS))
        covered_tokens = 0
        for w, c in sorted_words[:budget]:
            self.word2idx[w] = len(self.idx2word)
            self.idx2word.append(w)
            covered_tokens += c

        coverage_pct = (covered_tokens / total_tokens) * 100.0 if total_tokens else 0.0
        oov_pct = 100.0 - coverage_pct
        return {
            "max_size": self.max_size,
            "actual_vocab_size": len(self.idx2word),
            "total_train_tokens": total_tokens,
            "unique_train_types": len(self.word_freq),
            "covered_tokens": covered_tokens,
            "coverage_pct": round(coverage_pct, 4),
            "oov_rate_pct": round(oov_pct, 4),
            "estimated_embedding_mem_mb_100d": round((len(self.idx2word) * 100 * 4) / (1024 * 1024), 3),
        }

    def encode(self, tokens: List[str], add_bos: bool = False, add_eos: bool = False) -> List[int]:
        ids = [BOS_IDX] if add_bos else []
        ids.extend(self.word2idx.get(t, UNK_IDX) for t in tokens)
        if add_eos:
            ids.append(EOS_IDX)
        return ids

    def decode(self, ids: List[int], skip_special: bool = True) -> List[str]:
        out: List[str] = []
        for i in ids:
            w = self.idx2word[i] if 0 <= i < len(self.idx2word) else "<UNK>"
            if skip_special and w in SPECIAL_TOKENS:
                continue
            out.append(w)
        return out

    def __len__(self) -> int:
        return len(self.idx2word)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "max_size": self.max_size,
            "min_freq": self.min_freq,
            "idx2word": self.idx2word,
            "word_freq_top5k": dict(self.word_freq.most_common(5000)),
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False)

    @classmethod
    def load(cls, path: Path) -> "HindiVocabulary":
        with open(path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        vocab = cls(max_size=payload["max_size"], min_freq=payload["min_freq"])
        vocab.idx2word = payload["idx2word"]
        vocab.word2idx = {w: i for i, w in enumerate(vocab.idx2word)}
        vocab.word_freq = Counter(payload.get("word_freq_top5k", {}))
        return vocab


def analyze_vocabulary_sizes(
    train_jsonl: Path,
    val_jsonl: Path,
    candidate_sizes: List[int],
    min_freq: int = 2,
    max_train_docs: Optional[int] = None,
    max_val_docs: Optional[int] = None,
) -> Tuple[List[Dict[str, Any]], HindiVocabulary]:
    """Evaluate coverage and OOV rates on train & held-out val across candidate vocab sizes."""
    train_toks: List[List[str]] = []
    with open(train_jsonl, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if max_train_docs and i >= max_train_docs:
                break
            if line.strip():
                train_toks.append(tokenize_general(json.loads(line)["text"]))

    val_toks: List[List[str]] = []
    with open(val_jsonl, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if max_val_docs and i >= max_val_docs:
                break
            if line.strip():
                val_toks.append(tokenize_general(json.loads(line)["text"]))

    val_total = sum(len(t) for t in val_toks)
    results: List[Dict[str, Any]] = []
    best_vocab: Optional[HindiVocabulary] = None

    for sz in candidate_sizes:
        v = HindiVocabulary(max_size=sz, min_freq=min_freq)
        tr_stats = v.build_from_tokens(train_toks)
        val_oov = sum(1 for seq in val_toks for tok in seq if tok not in v.word2idx)
        val_oov_pct = (val_oov / val_total) * 100.0 if val_total else 0.0
        tr_stats["val_tokens"] = val_total
        tr_stats["val_oov_rate_pct"] = round(val_oov_pct, 4)
        tr_stats["val_coverage_pct"] = round(100.0 - val_oov_pct, 4)
        results.append(tr_stats)
        if sz == 20000 or best_vocab is None:
            best_vocab = v

    assert best_vocab is not None
    return results, best_vocab
