"""Type-token analysis and vocabulary growth module for CivicLens Phase 1."""

from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

import numpy as np

from src.utils import save_json


def compute_type_token_analysis(
    token_stream: Iterable[str],
    prefix: str,
    csv_dir: Path,
    json_dir: Path,
    growth_step: int = 100_000,
    top_ks: List[int] | None = None,
) -> Tuple[Counter, Dict[str, Any]]:
    """Compute full type-token statistics and vocabulary growth from a token stream.

    Saves:
      - `{prefix}_word_frequencies.csv` (Rank, Word, Frequency, Relative Frequency,
        Cumulative Frequency, Cumulative Coverage Percentage)
      - `{prefix}_type_token_statistics.json`
      - `{prefix}_top_words.csv`
      - `{prefix}_vocabulary_growth.csv`
    """
    if top_ks is None:
        top_ks = [10, 25, 50, 100, 500]

    freq: Counter = Counter()
    total_tokens = 0
    growth_rows: List[Dict[str, Any]] = []
    next_checkpoint = growth_step

    for tok in token_stream:
        if not tok:
            continue
        freq[tok] += 1
        total_tokens += 1
        if total_tokens >= next_checkpoint:
            v = len(freq)
            growth_rows.append(
                {
                    "tokens": total_tokens,
                    "types": v,
                    "ttr": round(v / total_tokens, 6),
                }
            )
            next_checkpoint += growth_step

    # Always record final point
    if total_tokens > 0 and (not growth_rows or growth_rows[-1]["tokens"] != total_tokens):
        v = len(freq)
        growth_rows.append(
            {
                "tokens": total_tokens,
                "types": v,
                "ttr": round(v / total_tokens, 6),
            }
        )

    vocab_size = len(freq)
    ttr = (vocab_size / total_tokens) if total_tokens > 0 else 0.0

    # Sort word types in decreasing order of frequency (tie-break deterministically by word)
    sorted_items = sorted(freq.items(), key=lambda x: (-x[1], x[0]))

    hapax = sum(1 for _, c in sorted_items if c == 1)
    dis = sum(1 for _, c in sorted_items if c == 2)
    rare_le5 = sum(1 for _, c in sorted_items if c <= 5)

    # Write full frequency table
    csv_dir.mkdir(parents=True, exist_ok=True)
    json_dir.mkdir(parents=True, exist_ok=True)

    freq_csv_path = csv_dir / f"{prefix}_word_frequencies.csv"
    cum_freq = 0
    top_words_rows: List[Dict[str, Any]] = []
    max_top_k = max(top_ks) if top_ks else 500

    with open(freq_csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "rank",
                "word",
                "frequency",
                "relative_frequency",
                "cumulative_frequency",
                "cumulative_coverage_pct",
            ]
        )
        for rank, (word, count) in enumerate(sorted_items, start=1):
            cum_freq += count
            rel_freq = count / total_tokens if total_tokens > 0 else 0.0
            cum_cov = (cum_freq / total_tokens) * 100.0 if total_tokens > 0 else 0.0
            writer.writerow(
                [
                    rank,
                    word,
                    count,
                    f"{rel_freq:.10f}",
                    cum_freq,
                    f"{cum_cov:.6f}",
                ]
            )
            if rank <= max_top_k:
                top_words_rows.append(
                    {
                        "rank": rank,
                        "word": word,
                        "frequency": count,
                        "relative_frequency": round(rel_freq, 8),
                        "cumulative_frequency": cum_freq,
                        "cumulative_coverage_pct": round(cum_cov, 4),
                    }
                )

    # Write top words CSV
    top_csv_path = csv_dir / f"{prefix}_top_words.csv"
    if top_words_rows:
        with open(top_csv_path, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(top_words_rows[0].keys()))
            writer.writeheader()
            writer.writerows(top_words_rows)

    # Write vocabulary growth CSV
    growth_csv_path = csv_dir / f"{prefix}_vocabulary_growth.csv"
    with open(growth_csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["tokens", "types", "ttr"])
        writer.writeheader()
        writer.writerows(growth_rows)

    # Top-K cumulative coverage summary
    top_k_summary = {}
    for k in top_ks:
        if top_words_rows:
            idx = min(k, len(top_words_rows)) - 1
            top_k_summary[f"top_{k}"] = {
                "cumulative_tokens": top_words_rows[idx]["cumulative_frequency"],
                "coverage_pct": top_words_rows[idx]["cumulative_coverage_pct"],
            }

    stats = {
        "prefix": prefix,
        "total_tokens": total_tokens,
        "unique_types": vocab_size,
        "type_token_ratio": round(ttr, 6),
        "hapax_legomena": hapax,
        "hapax_pct_of_vocab": round((hapax / vocab_size) * 100.0, 4) if vocab_size else 0.0,
        "dis_legomena": dis,
        "dis_pct_of_vocab": round((dis / vocab_size) * 100.0, 4) if vocab_size else 0.0,
        "rare_words_le_5": rare_le5,
        "rare_pct_of_vocab": round((rare_le5 / vocab_size) * 100.0, 4) if vocab_size else 0.0,
        "top_k_coverage": top_k_summary,
        "top_25_words": top_words_rows[:25],
    }
    save_json(stats, json_dir / f"{prefix}_type_token_statistics.json")
    return freq, stats
