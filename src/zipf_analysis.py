"""Zipf's Law analysis module for CivicLens Phase 1."""

from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path
from typing import Any, Dict

import numpy as np
from scipy import stats

from src.utils import save_json


def analyze_zipfs_law(
    word_freq: Counter,
    prefix: str,
    csv_dir: Path,
    json_dir: Path,
    max_rank_fit: int = 50_000,
) -> Dict[str, Any]:
    """Fit log10(freq) = intercept + slope * log10(rank) and evaluate Zipf's Law."""
    sorted_items = sorted(word_freq.items(), key=lambda x: (-x[1], x[0]))
    if len(sorted_items) < 10:
        return {}

    ranks = np.arange(1, len(sorted_items) + 1, dtype=np.float64)
    freqs = np.array([c for _, c in sorted_items], dtype=np.float64)

    fit_n = min(len(ranks), max_rank_fit)
    log_r = np.log10(ranks[:fit_n])
    log_f = np.log10(freqs[:fit_n])

    res = stats.linregress(log_r, log_f)
    r_squared = float(res.rvalue ** 2)

    # Also fit excluding top 10 ultra-high-frequency stopwords and long tail (ranks 10..10000)
    mid_lo = min(10, fit_n - 2)
    mid_hi = min(10_000, fit_n)
    if mid_hi - mid_lo >= 10:
        res_mid = stats.linregress(log_r[mid_lo:mid_hi], log_f[mid_lo:mid_hi])
        mid_slope = float(res_mid.slope)
        mid_r2 = float(res_mid.rvalue ** 2)
    else:
        mid_slope = float(res.slope)
        mid_r2 = r_squared

    # Save sampled points (every rank up to 1000, then logarithmic spacing) for plotting
    sample_indices = sorted(
        set(list(range(min(1000, len(ranks)))) + np.unique(np.geomspace(1, len(ranks), 1000, dtype=int) - 1).tolist())
    )

    csv_dir.mkdir(parents=True, exist_ok=True)
    json_dir.mkdir(parents=True, exist_ok=True)

    c_est = 10 ** float(res.intercept)
    with open(csv_dir / f"{prefix}_zipf_data.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["rank", "word", "frequency", "log10_rank", "log10_freq", "zipf_predicted_freq"])
        for idx in sample_indices:
            r = int(ranks[idx])
            w, cnt = sorted_items[idx]
            pred = c_est * (r ** float(res.slope))
            writer.writerow([r, w, cnt, round(float(np.log10(r)), 6), round(float(np.log10(cnt)), 6), round(pred, 4)])

    summary = {
        "prefix": prefix,
        "vocab_size": len(sorted_items),
        "fit_max_rank": fit_n,
        "slope_alpha": round(float(res.slope), 6),
        "zipf_exponent_s": round(float(-res.slope), 6),
        "intercept": round(float(res.intercept), 6),
        "r_squared": round(r_squared, 6),
        "p_value": float(res.pvalue),
        "std_err": round(float(res.stderr), 6),
        "mid_range_ranks_10_to_10k": {
            "slope": round(mid_slope, 6),
            "zipf_exponent_s": round(-mid_slope, 6),
            "r_squared": round(mid_r2, 6),
        },
        "top_1_word": sorted_items[0][0],
        "top_1_freq": int(sorted_items[0][1]),
    }
    save_json(summary, json_dir / f"{prefix}_zipf_stats.json")
    return summary
