"""Vocabulary coverage analysis module for CivicLens Phase 1."""

from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

from src.utils import save_json


def compute_coverage_analysis(
    freq: Counter,
    prefix: str,
    csv_dir: Path,
    json_dir: Path,
    thresholds: List[float] | None = None,
) -> List[Dict[str, Any]]:
    """Calculate minimum number of most frequent word types for target coverage thresholds."""
    if thresholds is None:
        thresholds = [10, 20, 25, 50, 75, 80, 90, 95, 99, 100]

    total_tokens = sum(freq.values())
    vocab_size = len(freq)
    sorted_items = sorted(freq.items(), key=lambda x: (-x[1], x[0]))

    results: List[Dict[str, Any]] = []
    if total_tokens == 0:
        return results

    cum_freq = 0
    thresh_idx = 0
    sorted_thresholds = sorted(thresholds)

    for rank, (_, count) in enumerate(sorted_items, start=1):
        cum_freq += count
        cov_pct = (cum_freq / total_tokens) * 100.0
        while thresh_idx < len(sorted_thresholds):
            target = sorted_thresholds[thresh_idx]
            # Handle 100% cleanly at final rank despite float rounding
            if cov_pct >= target or (target == 100 and rank == vocab_size):
                results.append(
                    {
                        "target_coverage_pct": target,
                        "min_word_types": rank,
                        "pct_of_vocabulary": round((rank / vocab_size) * 100.0, 4) if vocab_size else 0.0,
                        "cumulative_tokens": cum_freq,
                        "actual_coverage_pct": round(min(100.0, cov_pct), 4),
                    }
                )
                thresh_idx += 1
            else:
                break
        if thresh_idx >= len(sorted_thresholds):
            break

    csv_dir.mkdir(parents=True, exist_ok=True)
    json_dir.mkdir(parents=True, exist_ok=True)

    csv_path = csv_dir / f"{prefix}_coverage.csv"
    if results:
        with open(csv_path, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
            writer.writeheader()
            writer.writerows(results)

    save_json(
        {
            "prefix": prefix,
            "total_tokens": total_tokens,
            "unique_types": vocab_size,
            "coverage_thresholds": results,
        },
        json_dir / f"{prefix}_coverage.json",
    )
    return results
