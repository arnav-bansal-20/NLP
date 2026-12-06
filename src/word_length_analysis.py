"""Hindi word length analysis: Unicode code point length vs grapheme cluster length."""

from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from src.tokenizer import count_codepoints, count_graphemes, split_graphemes
from src.utils import save_json


def _summarize_lengths(length_counts: Counter) -> Dict[str, Any]:
    """Compute descriptive statistics from a Counter of {length: count}."""
    total = sum(length_counts.values())
    if total == 0:
        return {}
    lengths = np.array(list(length_counts.keys()), dtype=np.float64)
    counts = np.array(list(length_counts.values()), dtype=np.int64)

    # Expand or compute weighted stats without allocating huge arrays
    mean = float(np.sum(lengths * counts) / total)
    var = float(np.sum(((lengths - mean) ** 2) * counts) / total)
    std = float(np.sqrt(var))

    # Median from cumulative counts
    sorted_pairs = sorted(length_counts.items())
    mid = total / 2.0
    cum = 0
    median = sorted_pairs[0][0]
    for val, cnt in sorted_pairs:
        cum += cnt
        if cum >= mid:
            median = val
            break

    mode_val, mode_cnt = max(length_counts.items(), key=lambda x: (x[1], -x[0]))
    return {
        "total_items": int(total),
        "min_length": int(min(length_counts.keys())),
        "max_length": int(max(length_counts.keys())),
        "mean": round(mean, 4),
        "median": int(median),
        "mode": int(mode_val),
        "mode_count": int(mode_cnt),
        "std_dev": round(std, 4),
        "variance": round(var, 4),
    }


def analyze_word_lengths(
    word_freq: Counter,
    prefix: str,
    csv_dir: Path,
    json_dir: Path,
) -> Dict[str, Any]:
    """Analyze Hindi word lengths by Unicode code points and grapheme clusters,
    for both unique word types and all word tokens.
    """
    type_cp_dist: Counter = Counter()
    type_gr_dist: Counter = Counter()
    token_cp_dist: Counter = Counter()
    token_gr_dist: Counter = Counter()

    long_words: List[Dict[str, Any]] = []
    cp_gt_gr_examples: List[Dict[str, Any]] = []

    for word, count in word_freq.items():
        cp_len = count_codepoints(word)
        gr_list = split_graphemes(word)
        gr_len = len(gr_list)

        type_cp_dist[cp_len] += 1
        type_gr_dist[gr_len] += 1
        token_cp_dist[cp_len] += count
        token_gr_dist[gr_len] += count

        if gr_len >= 15 or cp_len >= 25:
            long_words.append(
                {
                    "word": word,
                    "frequency": count,
                    "codepoint_length": cp_len,
                    "grapheme_length": gr_len,
                }
            )
        if len(cp_gt_gr_examples) < 30 and cp_len - gr_len >= 3 and count >= 10:
            cp_gt_gr_examples.append(
                {
                    "word": word,
                    "frequency": count,
                    "codepoint_length": cp_len,
                    "grapheme_length": gr_len,
                    "graphemes": gr_list,
                }
            )

    long_words.sort(key=lambda x: (-x["codepoint_length"], -x["frequency"]))

    csv_dir.mkdir(parents=True, exist_ok=True)
    json_dir.mkdir(parents=True, exist_ok=True)

    max_len = max(
        max(type_cp_dist.keys(), default=0),
        max(type_gr_dist.keys(), default=0),
    )
    dist_rows = []
    for L in range(1, min(max_len + 1, 61)):
        dist_rows.append(
            {
                "length": L,
                "type_codepoint_count": type_cp_dist.get(L, 0),
                "type_grapheme_count": type_gr_dist.get(L, 0),
                "token_codepoint_count": token_cp_dist.get(L, 0),
                "token_grapheme_count": token_gr_dist.get(L, 0),
            }
        )

    with open(csv_dir / f"{prefix}_word_length_distribution.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(dist_rows[0].keys()) if dist_rows else ["length"])
        writer.writeheader()
        writer.writerows(dist_rows)

    summary = {
        "prefix": prefix,
        "type_codepoint_stats": _summarize_lengths(type_cp_dist),
        "type_grapheme_stats": _summarize_lengths(type_gr_dist),
        "token_codepoint_stats": _summarize_lengths(token_cp_dist),
        "token_grapheme_stats": _summarize_lengths(token_gr_dist),
        "unusually_long_words_top50": long_words[:50],
        "codepoint_vs_grapheme_examples": cp_gt_gr_examples[:20],
    }
    save_json(summary, json_dir / f"{prefix}_word_length_stats.json")
    return summary
