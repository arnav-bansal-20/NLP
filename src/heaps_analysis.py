"""Heaps' Law analysis module for CivicLens Phase 1."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from scipy import optimize, stats

from src.utils import save_json


def analyze_heaps_law(
    growth_csv_path: Path,
    prefix: str,
    csv_dir: Path,
    json_dir: Path,
) -> Dict[str, Any]:
    """Fit Heaps' Law V = K * N^beta from vocabulary growth data."""
    tokens_list: List[int] = []
    types_list: List[int] = []

    with open(growth_csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            n = int(row["tokens"])
            v = int(row["types"])
            if n > 0 and v > 0:
                tokens_list.append(n)
                types_list.append(v)

    if len(tokens_list) < 3:
        return {}

    n_arr = np.array(tokens_list, dtype=np.float64)
    v_arr = np.array(types_list, dtype=np.float64)

    # Log-log linear regression: log(V) = log(K) + beta * log(N)
    log_n = np.log10(n_arr)
    log_v = np.log10(v_arr)
    lin = stats.linregress(log_n, log_v)
    k_ols = float(10 ** lin.intercept)
    beta_ols = float(lin.slope)
    r2_log = float(lin.rvalue ** 2)

    # Non-linear curve fit in original space initialized from OLS
    try:
        popt, _ = optimize.curve_fit(
            lambda n, k, b: k * np.power(n, b),
            n_arr,
            v_arr,
            p0=[k_ols, beta_ols],
            maxfev=10000,
        )
        k_nls, beta_nls = float(popt[0]), float(popt[1])
    except Exception:
        k_nls, beta_nls = k_ols, beta_ols

    v_pred_nls = k_nls * np.power(n_arr, beta_nls)
    ss_res = float(np.sum((v_arr - v_pred_nls) ** 2))
    ss_tot = float(np.sum((v_arr - np.mean(v_arr)) ** 2))
    r2_nls = 1.0 - (ss_res / ss_tot) if ss_tot > 0 else 0.0

    csv_dir.mkdir(parents=True, exist_ok=True)
    json_dir.mkdir(parents=True, exist_ok=True)

    with open(csv_dir / f"{prefix}_heaps_fit.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["tokens_N", "observed_types_V", "predicted_types_NLS", "predicted_types_OLS"])
        for n, v, vn in zip(tokens_list, types_list, v_pred_nls):
            vo = k_ols * (n ** beta_ols)
            writer.writerow([n, v, round(float(vn), 2), round(float(vo), 2)])

    # Project vocabulary sizes for future corpus scaling
    projections = {
        str(target_n): int(round(k_nls * (target_n ** beta_nls)))
        for target_n in [10_000_000, 25_000_000, 50_000_000, 100_000_000]
    }

    summary = {
        "prefix": prefix,
        "num_points": len(tokens_list),
        "final_N": int(tokens_list[-1]),
        "final_V": int(types_list[-1]),
        "nls_K": round(k_nls, 4),
        "nls_beta": round(beta_nls, 6),
        "nls_r_squared": round(r2_nls, 6),
        "ols_K": round(k_ols, 4),
        "ols_beta": round(beta_ols, 6),
        "ols_log_r_squared": round(r2_log, 6),
        "projected_vocabulary": projections,
    }
    save_json(summary, json_dir / f"{prefix}_heaps_stats.json")
    return summary
