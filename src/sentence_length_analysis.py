"""Sentence length analysis module for CivicLens Phase 1."""

from __future__ import annotations

import csv
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

from src.tokenizer import tokenize_hindi_words
from src.utils import save_json


BUCKETS: List[Tuple[str, int, int]] = [
    ("1-5 words", 1, 5),
    ("6-10 words", 6, 10),
    ("11-20 words", 11, 20),
    ("21-30 words", 21, 30),
    ("31-50 words", 31, 50),
    (">50 words", 51, 10**9),
]


def _compute_stats(lengths: List[int]) -> Dict[str, Any]:
    if not lengths:
        return {}
    arr = np.array(lengths, dtype=np.int64)
    counts = Counter(lengths)
    mode_val, mode_cnt = max(counts.items(), key=lambda x: (x[1], -x[0]))
    return {
        "total_sentences": int(len(arr)),
        "min_length": int(np.min(arr)),
        "max_length": int(np.max(arr)),
        "mean": round(float(np.mean(arr)), 4),
        "median": float(np.median(arr)),
        "mode": int(mode_val),
        "mode_count": int(mode_cnt),
        "std_dev": round(float(np.std(arr)), 4),
        "variance": round(float(np.var(arr)), 4),
        "p25": float(np.percentile(arr, 25)),
        "p75": float(np.percentile(arr, 75)),
        "p90": float(np.percentile(arr, 90)),
        "p95": float(np.percentile(arr, 95)),
    }


def analyze_sentence_lengths(
    sentence_records: List[Dict[str, Any]],
    csv_dir: Path,
    json_dir: Path,
) -> Dict[str, Any]:
    """Compute overall and domain-wise sentence length distributions and outlier examples."""
    all_lengths: List[int] = []
    domain_lengths: Dict[str, List[int]] = defaultdict(list)
    short_outliers: List[Dict[str, Any]] = []
    long_outliers: List[Dict[str, Any]] = []

    for rec in sentence_records:
        sent = rec["sentence"]
        domain = rec.get("domain", "general")
        words = tokenize_hindi_words(sent)
        w_len = len(words)
        if w_len == 0:
            continue
        all_lengths.append(w_len)
        domain_lengths[domain].append(w_len)

        if w_len <= 2 and len(short_outliers) < 30:
            short_outliers.append({"domain": domain, "word_count": w_len, "sentence": sent})
        elif w_len >= 60 and len(long_outliers) < 30:
            long_outliers.append({"domain": domain, "word_count": w_len, "sentence": sent[:300]})

    overall_stats = _compute_stats(all_lengths)

    # Buckets
    total_s = len(all_lengths)
    bucket_rows = []
    for label, lo, hi in BUCKETS:
        cnt = sum(1 for x in all_lengths if lo <= x <= hi)
        bucket_rows.append(
            {
                "bucket": label,
                "count": cnt,
                "percentage": round((cnt / total_s) * 100.0, 4) if total_s else 0.0,
            }
        )

    # Exact frequency distribution up to 150 words
    len_counts = Counter(all_lengths)
    cum = 0
    dist_rows = []
    for length_val in sorted(len_counts.keys()):
        cnt = len_counts[length_val]
        cum += cnt
        dist_rows.append(
            {
                "sentence_length_words": length_val,
                "frequency": cnt,
                "percentage": round((cnt / total_s) * 100.0, 6) if total_s else 0.0,
                "cumulative_pct": round((cum / total_s) * 100.0, 4) if total_s else 0.0,
            }
        )

    domain_stats = {dom: _compute_stats(lens) for dom, lens in domain_lengths.items()}

    csv_dir.mkdir(parents=True, exist_ok=True)
    json_dir.mkdir(parents=True, exist_ok=True)

    with open(csv_dir / "sentence_length_buckets.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["bucket", "count", "percentage"])
        writer.writeheader()
        writer.writerows(bucket_rows)

    with open(csv_dir / "sentence_length_distribution.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=["sentence_length_words", "frequency", "percentage", "cumulative_pct"]
        )
        writer.writeheader()
        writer.writerows(dist_rows)

    domain_rows = [{"domain": d, **st} for d, st in domain_stats.items()]
    if domain_rows:
        with open(csv_dir / "sentence_length_by_domain.csv", "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(domain_rows[0].keys()))
            writer.writeheader()
            writer.writerows(domain_rows)

    summary = {
        "overall": overall_stats,
        "buckets": bucket_rows,
        "by_domain": domain_stats,
        "short_outliers": short_outliers,
        "long_outliers": long_outliers,
    }
    save_json(summary, json_dir / "sentence_length_stats.json")
    return summary
