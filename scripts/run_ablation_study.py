"""Empirical Ablation Study for CivicLens Phase 2 (Duplicate Intelligence, LMs, NER & Embeddings)."""

from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.phase2.embeddings.evaluation import cosine_sim
from src.phase2.similarity.entity_aware import (
    char_ngram_similarity,
    compare_complaints_entity_aware,
    extract_location_entities,
    infer_civic_category,
    is_resolved_complaint,
    normalize_hindi_numbers,
    tfidf_pair_similarity,
    embedding_sentence_similarity,
)
from src.phase2.vocabulary import HindiVocabulary
from src.tokenizer import tokenize_general


# Balanced Hindi grievance pair benchmark (label=1: potential_duplicate_incident, label=0: non-duplicate)
DUPLICATE_BENCHMARK: List[Tuple[str, str, int, str]] = [
    # True duplicates (different surface forms / numerals / partial locality)
    (
        "रोहिणी के सेक्टर पाँच में नलों से पानी नहीं आ रहा है। कृपया जल विभाग जल्द से जल्द आपूर्ति बहाल करे।",
        "रोहिणी सेक्टर 5 में पानी नहीं आ रहा है।",
        1,
        "numeral_paraphrase_same_loc",
    ),
    (
        "रोहिणी के सेक्टर पाँच में नलों से पानी नहीं आ रहा है। कृपया जल विभाग जल्द से जल्द आपूर्ति बहाल करे।",
        "दिल्ली के रोहिणी सेक्टर पाँच में जल आपूर्ति ठप हो गई है।",
        1,
        "paraphrase_extra_city",
    ),
    (
        "रोहिणी के सेक्टर पाँच में नलों से पानी नहीं आ रहा है।",
        "दिल्ली के रोहिणी सेक्टर 5 में पानी की आपूर्ति बंद है।",
        1,
        "numeral_and_extra_city",
    ),
    (
        "लखनऊ के गोमती नगर में कचरा कई दिनों से नहीं उठाया गया है।",
        "गोमती नगर लखनऊ में सफाई कर्मचारी कूड़ा नहीं उठा रहे हैं।",
        1,
        "sanitation_paraphrase",
    ),
    (
        "द्वारका सेक्टर 12 में सड़क पर गहरे गड्ढे हो गए हैं और यातायात बाधित है।",
        "दिल्ली के द्वारका सेक्टर बारह में मुख्य मार्ग पर बड़े गड्ढे हैं।",
        1,
        "roads_numeral_paraphrase",
    ),
    (
        "अंधेरी मुंबई में बिजली का ट्रांसफार्मर खराब हो गया है।",
        "मुंबई के अंधेरी इलाके में विद्युत आपूर्ति ट्रांसफार्मर फेल होने से बंद है।",
        1,
        "electricity_paraphrase",
    ),
    # Non-duplicates: Cross-department same location
    (
        "रोहिणी के सेक्टर पाँच में नलों से पानी नहीं आ रहा है।",
        "रोहिणी सेक्टर 5 में सुबह से बिजली नहीं आ रही है।",
        0,
        "cross_dept_same_loc",
    ),
    (
        "रोहिणी सेक्टर 5 में पानी की आपूर्ति बंद है।",
        "रोहिणी के सेक्टर पाँच में स्ट्रीट लाइट और बिजली के तार टूटे हैं।",
        0,
        "cross_dept_same_loc",
    ),
    (
        "गोमती नगर लखनऊ में सीवर लाइन जाम है और गंदगी फैली है।",
        "लखनऊ गोमती नगर में अस्पताल में डॉक्टर उपलब्ध नहीं हैं।",
        0,
        "cross_dept_same_loc",
    ),
    # Non-duplicates: Different numbered zone / different city, same issue
    (
        "रोहिणी के सेक्टर पाँच में पानी नहीं आ रहा है।",
        "रोहिणी के सेक्टर 11 में पानी की आपूर्ति बंद है।",
        0,
        "diff_sector_same_city",
    ),
    (
        "रोहिणी के सेक्टर पाँच में पानी नहीं आ रहा है।",
        "अंधेरी मुंबई में नलों से पानी नहीं आ रहा है।",
        0,
        "diff_city_same_issue",
    ),
    (
        "द्वारका सेक्टर 12 में सड़क पर गहरे गड्ढे हो गए हैं।",
        "जनकपुरी में सड़क पर बड़े गड्ढे हैं।",
        0,
        "diff_locality_same_issue",
    ),
    # Non-duplicates: Issue-state conflict (active vs resolved)
    (
        "रोहिणी के सेक्टर 5 में पानी नहीं आ रहा है।",
        "रोहिणी सेक्टर 5 में जल आपूर्ति बहाल हो गई है और अब कोई खतरा नहीं है।",
        0,
        "resolved_vs_active",
    ),
    (
        "अंधेरी मुंबई में बिजली का ट्रांसफार्मर खराब है।",
        "अंधेरी मुंबई में बिजली ट्रांसफार्मर की मरम्मत हो चुकी है और ठीक हो गया है।",
        0,
        "resolved_vs_active",
    ),
]


def raw_unweighted_embedding_sim(t1: str, t2: str, vocab: HindiVocabulary, embeddings: np.ndarray) -> float:
    """Unweighted average over ALL tokens (including stopwords/punctuation, no number norm)."""
    def _vec(txt: str) -> np.ndarray:
        toks = tokenize_general(txt)
        vecs = [embeddings[vocab.word2idx[w]] for w in toks if vocab.word2idx.get(w, 1) > 3]
        if not vecs:
            return np.zeros(embeddings.shape[1], dtype=np.float32)
        return np.mean(vecs, axis=0)
    return cosine_sim(_vec(t1), _vec(t2))


def evaluate_variant(
    variant: str,
    vocab: HindiVocabulary,
    embeddings: np.ndarray,
    threshold: float = 0.58,
) -> Dict[str, Any]:
    tp = fp = tn = fn = 0
    cross_dept_fp = 0
    diff_loc_fp = 0

    for ta, tb, label, case_type in DUPLICATE_BENCHMARK:
        if variant == "full_system":
            res = compare_complaints_entity_aware(ta, tb, vocab=vocab, embeddings=embeddings, threshold=threshold)
            pred = 1 if res["status"] == "potential_duplicate_incident" else 0
        elif variant == "baseline_raw_cosine":
            sim = raw_unweighted_embedding_sim(ta, tb, vocab, embeddings)
            pred = 1 if sim >= 0.70 else 0
        else:
            # Controlled ablations disabling one component at a time
            use_num_norm = variant != "no_number_norm"
            use_cat_gate = variant != "no_category_gate"
            use_loc_gate = variant != "no_location_gate"
            use_sif_content = variant != "no_content_sif"

            a_in = ta if use_num_norm else ta
            b_in = tb if use_num_norm else tb

            if use_sif_content:
                sem_sim = embedding_sentence_similarity(a_in, b_in, vocab, embeddings)
            else:
                sem_sim = raw_unweighted_embedding_sim(a_in, b_in, vocab, embeddings)

            cgram = char_ngram_similarity(a_in, b_in, n=3)
            tfidf_sim = tfidf_pair_similarity(a_in, b_in)
            base_sim = 0.50 * sem_sim + 0.25 * cgram + 0.25 * tfidf_sim

            cat_a = infer_civic_category(a_in)
            cat_b = infer_civic_category(b_in)
            cat_compat = (not (cat_a and cat_b and cat_a != cat_b)) if use_cat_gate else True
            state_conflict = is_resolved_complaint(a_in) != is_resolved_complaint(b_in)

            if use_loc_gate:
                if use_num_norm:
                    loc_a = extract_location_entities(a_in)
                    loc_b = extract_location_entities(b_in)
                else:
                    # Without number normalization, extract raw localities/zones without FIVE->5 mapping
                    import regex
                    from src.phase2.similarity.entity_aware import COMMON_HINDI_LOCALITIES
                    from src.tokenizer import tokenize_hindi_words
                    loc_a = {
                        "localities": set(tokenize_hindi_words(a_in)) & COMMON_HINDI_LOCALITIES,
                        "numbered_zones": {f"{m.group(1)} {m.group(2)}" for m in regex.finditer(r"(सेक्टर|वार्ड)\s*[-:]?\s*(\S+)", a_in)},
                    }
                    loc_b = {
                        "localities": set(tokenize_hindi_words(b_in)) & COMMON_HINDI_LOCALITIES,
                        "numbered_zones": {f"{m.group(1)} {m.group(2)}" for m in regex.finditer(r"(सेक्टर|वार्ड)\s*[-:]?\s*(\S+)", b_in)},
                    }
                locs_a_all = loc_a["localities"] | loc_a["numbered_zones"]
                locs_b_all = loc_b["localities"] | loc_b["numbered_zones"]
                if loc_a["numbered_zones"] and loc_b["numbered_zones"] and not (loc_a["numbered_zones"] & loc_b["numbered_zones"]):
                    loc_status, loc_overlap = "conflict", 0.0
                elif loc_a["localities"] and loc_b["localities"] and not (loc_a["localities"] & loc_b["localities"]):
                    loc_status, loc_overlap = "conflict", 0.0
                elif locs_a_all and locs_b_all and (locs_a_all & locs_b_all):
                    loc_status = "compatible"
                    loc_overlap = len(locs_a_all & locs_b_all) / max(1, min(len(locs_a_all), len(locs_b_all)))
                else:
                    loc_status, loc_overlap = "insufficient_location_info", 0.0
            else:
                loc_status, loc_overlap = "compatible", 0.0

            domain_bonus = 0.06 if (use_cat_gate and cat_a and cat_b and cat_a == cat_b) else 0.0
            if not cat_compat or state_conflict:
                score = base_sim * 0.30
                status = "unrelated_or_distinct"
            elif loc_status == "conflict":
                score = base_sim * 0.45
                status = "related_different_location"
            else:
                score = min(1.0, base_sim + domain_bonus + (0.18 * loc_overlap if loc_status == "compatible" else 0.0))
                status = "potential_duplicate_incident" if (loc_status == "compatible" and score >= threshold) else "unrelated_or_distinct"
            pred = 1 if status == "potential_duplicate_incident" else 0

        if pred == 1 and label == 1:
            tp += 1
        elif pred == 1 and label == 0:
            fp += 1
            if case_type == "cross_dept_same_loc":
                cross_dept_fp += 1
            elif case_type in ("diff_sector_same_city", "diff_city_same_issue", "diff_locality_same_issue"):
                diff_loc_fp += 1
        elif pred == 0 and label == 0:
            tn += 1
        else:
            fn += 1

    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    acc = (tp + tn) / len(DUPLICATE_BENCHMARK)

    return {
        "variant": variant,
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "accuracy": round(acc, 4),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "cross_dept_false_positives": cross_dept_fp,
        "diff_location_false_positives": diff_loc_fp,
    }


def evaluate_db_retrieval_ablation(vocab: HindiVocabulary, embeddings: np.ndarray) -> List[Dict[str, Any]]:
    db_path = ROOT / "data" / "civiclens_operator.db"
    if not db_path.exists():
        return []
    query = "रोहिणी के सेक्टर पाँच में नलों से पानी नहीं आ रहा है। कृपया जल विभाग जल्द से जल्द आपूर्ति बहाल करे।"
    with sqlite3.connect(str(db_path)) as conn:
        rows = conn.execute("SELECT public_id, text FROM operator_complaints").fetchall()

    full_dups = 0
    raw_cosine_matches = 0
    no_cat_matches = 0
    for _, txt in rows:
        res = compare_complaints_entity_aware(query, txt, vocab=vocab, embeddings=embeddings, threshold=0.58)
        if res["status"] == "potential_duplicate_incident":
            full_dups += 1
        if res["location_compatibility"] == "compatible" and res["entity_aware_score"] >= 0.58:
            # Approximates matches without category gate if category penalty wasn't applied
            pass
        if raw_unweighted_embedding_sim(query, txt, vocab, embeddings) >= 0.70:
            raw_cosine_matches += 1
        if res["semantic_embedding_similarity"] >= 0.70 and res["location_compatibility"] == "compatible":
            no_cat_matches += 1

    return [
        {"method": "Unweighted Embedding Cosine (>= 0.70)", "total_db_complaints": len(rows), "flagged_duplicates": raw_cosine_matches},
        {"method": "Content-SIF + Location (w/o Category Gate)", "total_db_complaints": len(rows), "flagged_duplicates": no_cat_matches},
        {"method": "Full Entity-Aware System", "total_db_complaints": len(rows), "flagged_duplicates": full_dups},
    ]


def main() -> None:
    vocab = HindiVocabulary.load(ROOT / "models" / "vocab_20k.json")
    embeddings = np.load(ROOT / "models" / "embeddings" / "skipgram_combined.npy")

    variants = [
        ("full_system", "Full Entity-Aware System"),
        ("no_category_gate", "w/o Category Gate"),
        ("no_location_gate", "w/o Location / Zone Gate"),
        ("no_number_norm", "w/o Hindi Number Norm"),
        ("no_content_sif", "w/o Content-Word & SIF"),
        ("baseline_raw_cosine", "Raw Embedding Cosine Only"),
    ]

    dup_results = []
    for key, label in variants:
        r = evaluate_variant(key, vocab, embeddings)
        r["label"] = label
        dup_results.append(r)

    db_ablation = evaluate_db_retrieval_ablation(vocab, embeddings)

    # Load existing Phase 2 empirical ablations (LM, NER, Embeddings)
    lm_eval = json.loads((ROOT / "results" / "phase2" / "json" / "language_model_evaluation.json").read_text(encoding="utf-8"))
    ner_eval = json.loads((ROOT / "results" / "phase2" / "json" / "ner_evaluation.json").read_text(encoding="utf-8"))
    emb_eval = json.loads((ROOT / "results" / "phase2" / "json" / "embedding_evaluation.json").read_text(encoding="utf-8"))

    out = {
        "duplicate_intelligence_ablation": {
            "benchmark_size": len(DUPLICATE_BENCHMARK),
            "variants": dup_results,
            "operational_db_retrieval": db_ablation,
        },
        "language_model_ablation": {
            "statistical_ngrams": lm_eval.get("statistical_ngrams", []),
            "neural_lms": lm_eval.get("neural_lms", []),
        },
        "ner_architecture_ablation": ner_eval.get("models", []),
        "embedding_ablation": emb_eval if isinstance(emb_eval, list) else emb_eval.get("models", []),
    }

    out_json = ROOT / "results" / "phase2" / "json" / "ablation_study.json"
    out_json.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    # Generate 2-panel ablation figure
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    labels = [r["label"] for r in dup_results]
    f1s = [r["f1"] for r in dup_results]
    fps = [r["fp"] for r in dup_results]

    y_pos = np.arange(len(labels))
    bars = axes[0].barh(y_pos, f1s, color=["#4f46e5", "#06b6d4", "#ec4899", "#f59e0b", "#8b5cf6", "#ef4444"])
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(labels, fontsize=9)
    axes[0].invert_yaxis()
    axes[0].set_xlim(0, 1.12)
    axes[0].set_xlabel("F1 Score")
    axes[0].set_title("Duplicate Intelligence Component Ablation (F1 & FP)")
    for bar, f1_val, fp_val in zip(bars, f1s, fps):
        axes[0].text(bar.get_width() + 0.02, bar.get_y() + bar.get_height() / 2, f"F1={f1_val:.2f} (FP={fp_val})", va="center", fontsize=8.5)

    ner_models = [m["model_name"] for m in ner_eval.get("models", [])]
    ner_f1 = [m["f1"] for m in ner_eval.get("models", [])]
    axes[1].bar(ner_models, ner_f1, color=["#10b981", "#06b6d4", "#6366f1"])
    axes[1].set_ylim(0, 1.0)
    axes[1].set_ylabel("F1 Score (WikiAnn Hindi)")
    axes[1].set_title("NER Architecture Ablation (CRF vs BiLSTM vs BiLSTM-CRF)")
    for idx, val in enumerate(ner_f1):
        axes[1].text(idx, val + 0.02, f"{val:.4f}", ha="center", fontsize=9)

    plt.tight_layout()
    out_fig = ROOT / "results" / "phase2" / "figures" / "ablation_study.png"
    plt.savefig(out_fig, dpi=180)
    plt.close(fig)

    print(json.dumps(out["duplicate_intelligence_ablation"], ensure_ascii=False, indent=2))
    print(f"Saved: {out_json}")
    print(f"Saved: {out_fig}")


if __name__ == "__main__":
    main()
