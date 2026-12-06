"""Domain-wise linguistic comparison: General Hindi vs Civic-Governance Hindi."""

from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

from src.tokenizer import count_graphemes
from src.utils import save_json


# Civic & public grievance domain keywords grouped by infrastructure category
CIVIC_CATEGORIES: Dict[str, List[str]] = {
    "electricity": ["बिजली", "विद्युत", "ट्रांसफार्मर", "ऊर्जा", "पावर", "वोल्टेज", "मीटर", "आपूर्ति", "कटौती", "ग्रिड"],
    "water_supply": ["पानी", "जल", "पेयजल", "पाइपलाइन", "टंकी", "नलों", "जलापूर्ति", "बोरवेल", "सीवर", "गंदा"],
    "sanitation": ["सफाई", "स्वच्छता", "कचरा", "कूड़ा", "नाली", "शौचालय", "स्वच्छ", "गंदगी", "अपशिष्ट", "सीवरेज"],
    "roads_infrastructure": ["सड़क", "सड़कें", "मार्ग", "पुल", "निर्माण", "मरम्मत", "गड्ढे", "हाईवे", "यातायात", "अवसंरचना"],
    "healthcare": ["स्वास्थ्य", "अस्पताल", "चिकित्सा", "डॉक्टर", "दवा", "रोगी", "इलाज", "टीकाकरण", "क्लीनिक", "एम्बुलेंस"],
    "administration_grievance": ["शिकायत", "प्रशासन", "सरकार", "मंत्रालय", "विभाग", "अधिकारी", "योजना", "आवेदन", "कार्रवाई", "नागरिक"],
}


def analyze_domains(
    general_freq: Counter,
    civic_freq: Counter,
    sentence_stats_by_domain: Dict[str, Any],
    csv_dir: Path,
    json_dir: Path,
) -> Dict[str, Any]:
    """Compare general Hindi corpus with civic/governance Hindi corpus."""
    gen_tokens = sum(general_freq.values())
    civ_tokens = sum(civic_freq.values())
    gen_vocab = set(general_freq.keys())
    civ_vocab = set(civic_freq.keys())

    shared_vocab = gen_vocab & civ_vocab
    union_vocab = gen_vocab | civ_vocab
    jaccard = (len(shared_vocab) / len(union_vocab)) if union_vocab else 0.0

    # Token-weighted overlap (fraction of civic tokens whose type appears in general vocab)
    civ_tokens_in_gen = sum(cnt for w, cnt in civic_freq.items() if w in gen_vocab)
    weighted_overlap_civ_in_gen = (civ_tokens_in_gen / civ_tokens) if civ_tokens else 0.0

    # Weighted average word length (graphemes)
    gen_avg_len = (
        sum(count_graphemes(w) * c for w, c in general_freq.items()) / gen_tokens
        if gen_tokens
        else 0.0
    )
    civ_avg_len = (
        sum(count_graphemes(w) * c for w, c in civic_freq.items()) / civ_tokens
        if civ_tokens
        else 0.0
    )

    # Civic-specific distinctive words (high relative frequency in civic vs general)
    distinctive_civic: List[Dict[str, Any]] = []
    for w, c_cnt in civic_freq.most_common(5000):
        if c_cnt < 20:
            continue
        c_rel = (c_cnt / civ_tokens) * 10000.0
        g_cnt = general_freq.get(w, 0)
        g_rel = (g_cnt / gen_tokens) * 10000.0 if gen_tokens else 0.0
        ratio = (c_rel + 0.01) / (g_rel + 0.01)
        if ratio >= 2.0:
            distinctive_civic.append(
                {
                    "word": w,
                    "civic_freq": c_cnt,
                    "general_freq": g_cnt,
                    "civic_per_10k": round(c_rel, 4),
                    "general_per_10k": round(g_rel, 4),
                    "enrichment_ratio": round(ratio, 3),
                }
            )
    distinctive_civic.sort(key=lambda x: (-x["enrichment_ratio"], -x["civic_freq"]))

    # Domain keyword category comparison
    keyword_rows: List[Dict[str, Any]] = []
    for cat, words in CIVIC_CATEGORIES.items():
        for w in words:
            c_cnt = civic_freq.get(w, 0)
            g_cnt = general_freq.get(w, 0)
            c_per_10k = (c_cnt / civ_tokens) * 10000.0 if civ_tokens else 0.0
            g_per_10k = (g_cnt / gen_tokens) * 10000.0 if gen_tokens else 0.0
            keyword_rows.append(
                {
                    "category": cat,
                    "word": w,
                    "civic_freq": c_cnt,
                    "general_freq": g_cnt,
                    "civic_per_10k": round(c_per_10k, 4),
                    "general_per_10k": round(g_per_10k, 4),
                }
            )

    csv_dir.mkdir(parents=True, exist_ok=True)
    json_dir.mkdir(parents=True, exist_ok=True)

    with open(csv_dir / "domain_civic_keywords.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(keyword_rows[0].keys()))
        writer.writeheader()
        writer.writerows(keyword_rows)

    if distinctive_civic:
        with open(csv_dir / "domain_distinctive_civic_words.csv", "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(distinctive_civic[0].keys()))
            writer.writeheader()
            writer.writerows(distinctive_civic[:100])

    # Top 50 words per domain
    top_gen = [{"rank": i + 1, "word": w, "freq": c, "per_10k": round((c / gen_tokens) * 10000.0, 4)} for i, (w, c) in enumerate(general_freq.most_common(50))]
    top_civ = [{"rank": i + 1, "word": w, "freq": c, "per_10k": round((c / civ_tokens) * 10000.0, 4)} for i, (w, c) in enumerate(civic_freq.most_common(50))]

    summary = {
        "general": {
            "total_tokens": gen_tokens,
            "unique_types": len(gen_vocab),
            "type_token_ratio": round(len(gen_vocab) / gen_tokens, 6) if gen_tokens else 0.0,
            "avg_word_length_graphemes": round(gen_avg_len, 4),
            "sentence_stats": sentence_stats_by_domain.get("general", {}),
            "top_25_words": top_gen[:25],
        },
        "civic_governance": {
            "total_tokens": civ_tokens,
            "unique_types": len(civ_vocab),
            "type_token_ratio": round(len(civ_vocab) / civ_tokens, 6) if civ_tokens else 0.0,
            "avg_word_length_graphemes": round(civ_avg_len, 4),
            "sentence_stats": sentence_stats_by_domain.get("civic_governance", {}),
            "top_25_words": top_civ[:25],
        },
        "overlap": {
            "shared_types": len(shared_vocab),
            "union_types": len(union_vocab),
            "civic_only_types": len(civ_vocab - gen_vocab),
            "general_only_types": len(gen_vocab - civ_vocab),
            "jaccard_similarity": round(jaccard, 6),
            "civic_token_coverage_by_general_vocab": round(weighted_overlap_civ_in_gen * 100.0, 4),
        },
        "top_distinctive_civic_words": distinctive_civic[:30],
    }
    save_json(summary, json_dir / "domain_comparison.json")
    return summary
