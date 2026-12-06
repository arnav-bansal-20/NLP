"""Visualization module for CivicLens Phase 1 with Devanagari font support."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import numpy as np
import seaborn as sns


def configure_devanagari_font(font_paths: Optional[List[str]] = None) -> str:
    """Register and configure a Devanagari-compatible font for Matplotlib."""
    candidates = font_paths or [
        "/System/Library/Fonts/Kohinoor.ttc",
        "/System/Library/Fonts/Supplemental/Devanagari Sangam MN.ttc",
        "/System/Library/Fonts/Supplemental/DevanagariMT.ttc",
        "/Library/Fonts/NotoSansDevanagari-Regular.ttf",
    ]
    chosen_name = "DejaVu Sans"
    for p in candidates:
        path = Path(p)
        if path.exists():
            try:
                fm.fontManager.addfont(str(path))
                prop = fm.FontProperties(fname=str(path))
                chosen_name = prop.get_name()
                break
            except Exception:
                continue

    plt.rcParams["font.family"] = [chosen_name, "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    sns.set_style("whitegrid")
    plt.rcParams["font.family"] = [chosen_name, "DejaVu Sans"]
    return chosen_name


def plot_coverage_curves(
    raw_freq_csv: Path,
    cleaned_freq_csv: Path,
    out_path: Path,
    dpi: int = 300,
) -> None:
    """Plot cumulative vocabulary coverage (Raw vs Cleaned)."""
    def _load_curve(csv_path: Path, max_points: int = 2000):
        ranks, covs = [], []
        with open(csv_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            rows = list(reader)
        n = len(rows)
        if n == 0:
            return ranks, covs
        step = max(1, n // max_points)
        for i in range(0, n, step):
            ranks.append(int(rows[i]["rank"]))
            covs.append(float(rows[i]["cumulative_coverage_pct"]))
        if ranks[-1] != int(rows[-1]["rank"]):
            ranks.append(int(rows[-1]["rank"]))
            covs.append(float(rows[-1]["cumulative_coverage_pct"]))
        return ranks, covs

    r_raw, c_raw = _load_curve(raw_freq_csv)
    r_cln, c_cln = _load_curve(cleaned_freq_csv)

    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.plot(r_raw, c_raw, label="Raw Corpus (All Tokens)", color="#d95f02", linewidth=2)
    ax.plot(r_cln, c_cln, label="Cleaned Corpus (Hindi Words)", color="#1b9e77", linewidth=2)
    ax.set_xscale("log")
    for thresh in [50, 80, 90, 95]:
        ax.axhline(thresh, color="gray", linestyle="--", linewidth=0.8, alpha=0.6)
        ax.text(1.2, thresh + 1.0, f"{thresh}%", fontsize=8, color="gray")
    ax.set_title("Cumulative Vocabulary Coverage: Raw vs Cleaned Hindi Corpus", fontsize=13, fontweight="bold")
    ax.set_xlabel("Number of Most Frequent Word Types (Log Scale)", fontsize=11)
    ax.set_ylabel("Cumulative Token Coverage (%)", fontsize=11)
    ax.set_ylim(0, 103)
    ax.legend(loc="lower right")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)


def plot_before_after_comparison(
    raw_stats: Dict[str, Any],
    cleaned_stats: Dict[str, Any],
    out_path: Path,
    dpi: int = 300,
) -> None:
    """Plot bar charts comparing key metrics before and after cleaning."""
    metrics = [
        ("Total Tokens (M)", raw_stats["total_tokens"] / 1e6, cleaned_stats["total_tokens"] / 1e6),
        ("Unique Types (K)", raw_stats["unique_types"] / 1e3, cleaned_stats["unique_types"] / 1e3),
        ("Hapax Legomena (K)", raw_stats["hapax_legomena"] / 1e3, cleaned_stats["hapax_legomena"] / 1e3),
    ]
    labels = [m[0] for m in metrics]
    raw_vals = [m[1] for m in metrics]
    cln_vals = [m[2] for m in metrics]

    x = np.arange(len(labels))
    width = 0.35

    fig, ax = plt.subplots(figsize=(8.5, 5))
    b1 = ax.bar(x - width / 2, raw_vals, width, label="Raw Corpus", color="#e78ac3")
    b2 = ax.bar(x + width / 2, cln_vals, width, label="Cleaned Corpus", color="#66c2a5")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10)
    ax.set_ylabel("Count (Millions / Thousands)", fontsize=11)
    ax.set_title("Before vs After Cleaning: Corpus Scale & Vocabulary", fontsize=13, fontweight="bold")
    ax.legend()

    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax.annotate(f"{h:.2f}", xy=(bar.get_x() + bar.get_width() / 2, h), xytext=(0, 3),
                    textcoords="offset points", ha="center", va="bottom", fontsize=9)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)


def plot_top_words_bar(top_csv_path: Path, out_path: Path, title: str, top_n: int = 20, dpi: int = 300) -> None:
    """Plot horizontal bar chart of top-N Hindi words."""
    words, freqs = [], []
    with open(top_csv_path, "r", encoding="utf-8") as f:
        for i, row in enumerate(csv.DictReader(f)):
            if i >= top_n:
                break
            words.append(row["word"])
            freqs.append(int(row["frequency"]))

    words = words[::-1]
    freqs = freqs[::-1]

    fig, ax = plt.subplots(figsize=(8.5, 6.5))
    ax.barh(words, freqs, color="#2b8cbe")
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.set_xlabel("Frequency", fontsize=11)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)


def plot_sentence_length_charts(
    dist_csv: Path,
    buckets_csv: Path,
    domain_stats: Dict[str, Any],
    figures_dir: Path,
    dpi: int = 300,
) -> None:
    """Generate sentence length histogram, cumulative distribution, box-style summary, and domain comparison."""
    lengths, freqs, cum_pcts = [], [], []
    with open(dist_csv, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            L = int(row["sentence_length_words"])
            if L <= 80:
                lengths.append(L)
                freqs.append(int(row["frequency"]))
                cum_pcts.append(float(row["cumulative_pct"]))

    # 1. Histogram / Frequency distribution
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(lengths, freqs, color="#386cb0", alpha=0.85, width=0.85)
    ax.set_title("Hindi Sentence Length Distribution (1–80 Words)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Sentence Length (Hindi Word Tokens)", fontsize=11)
    ax.set_ylabel("Number of Sentences", fontsize=11)
    fig.tight_layout()
    fig.savefig(figures_dir / "sentence_length_histogram.png", dpi=dpi)
    plt.close(fig)

    # 2. Cumulative distribution
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(lengths, cum_pcts, color="#f0027f", linewidth=2.2)
    ax.axhline(50, color="gray", linestyle="--", linewidth=0.8)
    ax.axhline(90, color="gray", linestyle="--", linewidth=0.8)
    ax.set_title("Cumulative Sentence Length Distribution", fontsize=13, fontweight="bold")
    ax.set_xlabel("Sentence Length (Hindi Word Tokens)", fontsize=11)
    ax.set_ylabel("Cumulative Percentage (%)", fontsize=11)
    fig.tight_layout()
    fig.savefig(figures_dir / "sentence_length_cumulative.png", dpi=dpi)
    plt.close(fig)

    # 3. Bucket bar chart
    b_labels, b_pcts = [], []
    with open(buckets_csv, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            b_labels.append(row["bucket"])
            b_pcts.append(float(row["percentage"]))

    fig, ax = plt.subplots(figsize=(8, 4.8))
    bars = ax.bar(b_labels, b_pcts, color="#7fc97f")
    ax.set_title("Sentence Length Distribution by Word-Count Range", fontsize=13, fontweight="bold")
    ax.set_ylabel("Percentage of Sentences (%)", fontsize=11)
    for bar in bars:
        h = bar.get_height()
        ax.annotate(f"{h:.1f}%", xy=(bar.get_x() + bar.get_width() / 2, h), xytext=(0, 3),
                    textcoords="offset points", ha="center", fontsize=9)
    fig.tight_layout()
    fig.savefig(figures_dir / "sentence_length_buckets.png", dpi=dpi)
    plt.close(fig)

    # 4. Domain-wise sentence length comparison (quartiles / mean)
    if domain_stats:
        doms = list(domain_stats.keys())
        means = [domain_stats[d].get("mean", 0) for d in doms]
        medians = [domain_stats[d].get("median", 0) for d in doms]
        p90s = [domain_stats[d].get("p90", 0) for d in doms]

        x = np.arange(len(doms))
        w = 0.25
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.bar(x - w, medians, w, label="Median", color="#66c2a5")
        ax.bar(x, means, w, label="Mean", color="#fc8d62")
        ax.bar(x + w, p90s, w, label="90th Percentile", color="#8da0cb")
        ax.set_xticks(x)
        ax.set_xticklabels([d.replace("_", " ").title() for d in doms], fontsize=10)
        ax.set_ylabel("Words per Sentence", fontsize=11)
        ax.set_title("Domain-Wise Sentence Length Comparison", fontsize=13, fontweight="bold")
        ax.legend()
        fig.tight_layout()
        fig.savefig(figures_dir / "sentence_length_domain_comparison.png", dpi=dpi)
        plt.close(fig)


def plot_word_length_charts(dist_csv: Path, figures_dir: Path, dpi: int = 300) -> None:
    """Plot code point vs grapheme word length distributions (types & tokens)."""
    lengths, t_cp, t_gr, tok_cp, tok_gr = [], [], [], [], []
    with open(dist_csv, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            L = int(row["length"])
            if L <= 25:
                lengths.append(L)
                t_cp.append(int(row["type_codepoint_count"]))
                t_gr.append(int(row["type_grapheme_count"]))
                tok_cp.append(int(row["token_codepoint_count"]))
                tok_gr.append(int(row["token_grapheme_count"]))

    # 1. Code point vs Grapheme (Token-weighted)
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(lengths, tok_cp, marker="o", markersize=4, label="Code Point Length (Tokens)", color="#e41a1c")
    ax.plot(lengths, tok_gr, marker="s", markersize=4, label="Grapheme Cluster Length (Tokens)", color="#377eb8")
    ax.set_title("Hindi Word Length: Unicode Code Points vs Grapheme Clusters (Token-Weighted)", fontsize=12, fontweight="bold")
    ax.set_xlabel("Word Length", fontsize=11)
    ax.set_ylabel("Token Frequency", fontsize=11)
    ax.legend()
    fig.tight_layout()
    fig.savefig(figures_dir / "word_length_cp_vs_grapheme.png", dpi=dpi)
    plt.close(fig)

    # 2. Type-based vs Token-based (Grapheme length normalized to %)
    sum_t = sum(t_gr) or 1
    sum_tok = sum(tok_gr) or 1
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(lengths, [100 * v / sum_t for v in t_gr], marker="o", markersize=4, label="Unique Word Types (%)", color="#984ea3")
    ax.plot(lengths, [100 * v / sum_tok for v in tok_gr], marker="s", markersize=4, label="All Word Tokens (%)", color="#4daf4a")
    ax.set_title("Hindi Grapheme Word Length: Unique Types vs All Tokens", fontsize=13, fontweight="bold")
    ax.set_xlabel("Word Length (Grapheme Clusters)", fontsize=11)
    ax.set_ylabel("Percentage (%)", fontsize=11)
    ax.legend()
    fig.tight_layout()
    fig.savefig(figures_dir / "word_length_type_vs_token.png", dpi=dpi)
    plt.close(fig)


def plot_zipf_curve(zipf_csv: Path, zipf_stats: Dict[str, Any], out_path: Path, dpi: int = 300) -> None:
    """Plot Zipf's Law log-log rank-frequency curve with regression line."""
    ranks, freqs, preds = [], [], []
    with open(zipf_csv, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            ranks.append(float(row["rank"]))
            freqs.append(float(row["frequency"]))
            preds.append(float(row["zipf_predicted_freq"]))

    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    ax.loglog(ranks, freqs, "o", markersize=2.5, alpha=0.6, color="#1f78b4", label="Observed Hindi Corpus")
    ax.loglog(ranks, preds, "-", linewidth=2, color="#e31a1c",
              label=f"OLS Fit: slope={zipf_stats.get('slope_alpha')}, R²={zipf_stats.get('r_squared')}")
    ax.set_title("Zipf's Law Verification on Cleaned Hindi Corpus (Log-Log)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Word Rank (log scale)", fontsize=11)
    ax.set_ylabel("Word Frequency (log scale)", fontsize=11)
    ax.legend()
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)


def plot_heaps_curve(heaps_csv: Path, heaps_stats: Dict[str, Any], out_path: Path, dpi: int = 300) -> None:
    """Plot Heaps' Law vocabulary growth curve V = K * N^beta."""
    ns, vs, v_preds = [], [], []
    with open(heaps_csv, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            ns.append(float(row["tokens_N"]))
            vs.append(float(row["observed_types_V"]))
            v_preds.append(float(row["predicted_types_NLS"]))

    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    ax.plot(np.array(ns) / 1e6, np.array(vs) / 1e3, "o", markersize=4, color="#33a02c", label="Observed Vocabulary Growth")
    ax.plot(np.array(ns) / 1e6, np.array(v_preds) / 1e3, "-", linewidth=2, color="#ff7f00",
            label=f"Heaps Fit: K={heaps_stats.get('nls_K')}, β={heaps_stats.get('nls_beta')}, R²={heaps_stats.get('nls_r_squared')}")
    ax.set_title("Heaps' Law: Hindi Vocabulary Growth vs Corpus Size", fontsize=13, fontweight="bold")
    ax.set_xlabel("Corpus Size N (Millions of Tokens)", fontsize=11)
    ax.set_ylabel("Vocabulary Size V (Thousands of Types)", fontsize=11)
    ax.legend()
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)


def plot_domain_keywords(keywords_csv: Path, out_path: Path, dpi: int = 300) -> None:
    """Plot civic keyword frequencies per 10k tokens: Civic vs General Hindi."""
    cat_civ: Dict[str, float] = {}
    cat_gen: Dict[str, float] = {}
    with open(keywords_csv, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            cat = row["category"].replace("_", " ").title()
            cat_civ[cat] = cat_civ.get(cat, 0.0) + float(row["civic_per_10k"])
            cat_gen[cat] = cat_gen.get(cat, 0.0) + float(row["general_per_10k"])

    cats = list(cat_civ.keys())
    x = np.arange(len(cats))
    w = 0.35

    fig, ax = plt.subplots(figsize=(9.5, 5))
    ax.bar(x - w / 2, [cat_gen[c] for c in cats], w, label="General Hindi", color="#8da0cb")
    ax.bar(x + w / 2, [cat_civ[c] for c in cats], w, label="Civic / Governance Hindi", color="#fc8d62")
    ax.set_xticks(x)
    ax.set_xticklabels(cats, rotation=15, ha="right", fontsize=10)
    ax.set_ylabel("Combined Frequency per 10,000 Tokens", fontsize=11)
    ax.set_title("Civic Domain Terminology Density: General vs Civic Hindi", fontsize=13, fontweight="bold")
    ax.legend()
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)
