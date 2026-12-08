"""Semantic, Domain-Aware & Entity-Aware Hindi Duplicate Complaint Detection."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Set, Tuple

import numpy as np
import regex
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.phase2.embeddings.evaluation import cosine_sim
from src.phase2.vocabulary import HindiVocabulary
from src.preprocessing import HINDI_STOPWORDS
from src.tokenizer import is_punctuation_token, tokenize_general, tokenize_hindi_words


DEVANAGARI_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")

HINDI_NUM_WORDS: Dict[str, str] = {
    "शून्य": "0", "एक": "1", "दो": "2", "तीन": "3", "चार": "4",
    "पाँच": "5", "पांच": "5", "छह": "6", "छः": "6", "सात": "7",
    "आठ": "8", "नौ": "9", "दस": "10", "ग्यारह": "11", "बारह": "12",
    "तेरह": "13", "चौदह": "14", "पंद्रह": "15", "सोलह": "16",
    "सत्रह": "17", "अठारह": "18", "उन्नीस": "19", "बीस": "20",
}

COMMON_HINDI_LOCALITIES: Set[str] = {
    "दिल्ली", "रोहिणी", "मुंबई", "अंधेरी", "लखनऊ", "पटना", "जयपुर", "भोपाल",
    "कानपुर", "इंदौर", "वाराणसी", "पुणे", "नागपुर", "नोएडा", "गाजियाबाद",
    "गोमती", "द्वारका", "जनकपुरी", "साकेत", "करोल", "बाग",
}

CIVIC_DOMAIN_LEXICON: Dict[str, Set[str]] = {
    "water_supply": {"पानी", "जल", "पेयजल", "जलापूर्ति", "नलों", "नल", "पाइपलाइन", "टंकी", "बोरवेल", "वाटर"},
    "electricity": {"बिजली", "विद्युत", "ऊर्जा", "ट्रांसफार्मर", "पावर", "वोल्टेज", "मीटर", "करंट", "खंभा", "तार"},
    "sanitation": {"सफाई", "स्वच्छता", "कचरा", "कूड़ा", "नाली", "नालियों", "गंदगी", "सीवर", "सीवरेज", "शौचालय"},
    "roads_infrastructure": {"सड़क", "सड़कें", "मार्ग", "गड्ढे", "गड्ढा", "पुल", "फुटपाथ", "मरम्मत", "यातायात"},
    "healthcare": {"अस्पताल", "चिकित्सालय", "स्वास्थ्य", "डॉक्टर", "दवा", "मरीज", "मरीजों", "इलाज", "डेंगू", "एम्बुलेंस"},
}

RESOLVED_CUES: Tuple[str, ...] = ("समाधान हो गया", "मरम्मत हो चुकी", "ठीक हो गया", "अब कोई खतरा नहीं", "आपूर्ति बहाल हो गई")


def normalize_hindi_numbers(text: str) -> str:
    """Normalize Devanagari digits (०-९) and common Hindi number words (पाँच -> 5) to ASCII digits."""
    s = text.translate(DEVANAGARI_DIGITS)
    tokens = s.split()
    out = [HINDI_NUM_WORDS.get(t, t) for t in tokens]
    return " ".join(out)


def extract_content_words(text: str) -> List[str]:
    """Extract normalized Hindi content words excluding stopwords and punctuation."""
    norm = normalize_hindi_numbers(text)
    toks = tokenize_general(norm)
    return [
        t for t in toks
        if not is_punctuation_token(t) and t not in HINDI_STOPWORDS and len(t) > 1
    ]


def infer_civic_category(text: str) -> str | None:
    """Infer primary civic issue category from normalized Hindi content words."""
    words = set(extract_content_words(text))
    best_cat = None
    best_hits = 0
    for cat, lex in CIVIC_DOMAIN_LEXICON.items():
        hits = len(words & lex)
        if hits > best_hits:
            best_hits = hits
            best_cat = cat
    return best_cat


def is_resolved_complaint(text: str) -> bool:
    return any(cue in text for cue in RESOLVED_CUES)


def extract_location_entities(text: str) -> Dict[str, Any]:
    """Extract normalized localities and numbered zones (e.g., सेक्टर 5, वार्ड 12)."""
    norm = normalize_hindi_numbers(text)
    words = set(tokenize_hindi_words(norm))
    localities = words & COMMON_HINDI_LOCALITIES

    numbered_zones: Set[str] = set()
    for m in regex.finditer(r"(सेक्टर|वार्ड|ब्लॉक|गली|फेज)\s*[-:]?\s*(\d+[A-Za-z]?)", norm):
        numbered_zones.add(f"{m.group(1)} {m.group(2)}")

    return {"localities": localities, "numbered_zones": numbered_zones}


def jaccard_content_similarity(t1: str, t2: str) -> float:
    s1 = set(extract_content_words(t1))
    s2 = set(extract_content_words(t2))
    if not s1 or not s2:
        return 0.0
    return len(s1 & s2) / len(s1 | s2)


def char_ngram_similarity(t1: str, t2: str, n: int = 3) -> float:
    s1 = " ".join(extract_content_words(t1))
    s2 = " ".join(extract_content_words(t2))
    g1 = {s1[i : i + n] for i in range(max(0, len(s1) - n + 1))}
    g2 = {s2[i : i + n] for i in range(max(0, len(s2) - n + 1))}
    if not g1 or not g2:
        return 0.0
    return len(g1 & g2) / len(g1 | g2)


def tfidf_pair_similarity(t1: str, t2: str) -> float:
    s1 = " ".join(extract_content_words(t1))
    s2 = " ".join(extract_content_words(t2))
    if not s1 or not s2:
        return 0.0
    vec = TfidfVectorizer(ngram_range=(1, 2), analyzer="word")
    mat = vec.fit_transform([s1, s2])
    return float(cosine_similarity(mat[0:1], mat[1:2])[0, 0])


def embedding_sentence_similarity(
    t1: str,
    t2: str,
    vocab: HindiVocabulary,
    embeddings: np.ndarray,
) -> float:
    """Compute SIF/frequency-weighted sentence embedding cosine similarity over content words only."""
    total_freq = sum(vocab.word_freq.values()) or 1
    a_sif = 1e-3

    def _sent_vec(txt: str) -> np.ndarray:
        c_words = extract_content_words(txt)
        vecs = []
        weights = []
        for w in c_words:
            wid = vocab.word2idx.get(w, 1)
            if wid > 3:
                p_w = vocab.word_freq.get(w, 5) / total_freq
                wt = a_sif / (a_sif + p_w)
                vecs.append(embeddings[wid] * wt)
                weights.append(wt)
        if not vecs:
            return np.zeros(embeddings.shape[1], dtype=np.float32)
        return np.sum(vecs, axis=0) / (sum(weights) + 1e-9)

    return cosine_sim(_sent_vec(t1), _sent_vec(t2))


def compare_complaints_entity_aware(
    text_a: str,
    text_b: str,
    vocab: HindiVocabulary | None = None,
    embeddings: np.ndarray | None = None,
    threshold: float = 0.58,
) -> Dict[str, Any]:
    """Compare two Hindi complaints across content semantics, domain category, state, and location."""
    exact = normalize_hindi_numbers(text_a.strip()) == normalize_hindi_numbers(text_b.strip())
    jac = jaccard_content_similarity(text_a, text_b)
    cgram = char_ngram_similarity(text_a, text_b, n=3)
    tfidf_sim = tfidf_pair_similarity(text_a, text_b)
    sem_sim = embedding_sentence_similarity(text_a, text_b, vocab, embeddings) if (vocab is not None and embeddings is not None) else tfidf_sim

    cat_a = infer_civic_category(text_a)
    cat_b = infer_civic_category(text_b)
    category_compatible = not (cat_a and cat_b and cat_a != cat_b)

    state_conflict = is_resolved_complaint(text_a) != is_resolved_complaint(text_b)

    loc_a = extract_location_entities(text_a)
    loc_b = extract_location_entities(text_b)
    locs_a_all = loc_a["localities"] | loc_a["numbered_zones"]
    locs_b_all = loc_b["localities"] | loc_b["numbered_zones"]

    # Check numbered zone conflict first (e.g. सेक्टर 5 vs सेक्टर 11)
    if loc_a["numbered_zones"] and loc_b["numbered_zones"] and not (loc_a["numbered_zones"] & loc_b["numbered_zones"]):
        loc_status = "conflict"
        loc_overlap = 0.0
    elif loc_a["localities"] and loc_b["localities"] and not (loc_a["localities"] & loc_b["localities"]):
        loc_status = "conflict"
        loc_overlap = 0.0
    elif locs_a_all and locs_b_all and (locs_a_all & locs_b_all):
        # Compatible if they share core locality/zone (even if one omits state name like दिल्ली)
        smaller = min(len(locs_a_all), len(locs_b_all))
        loc_overlap = len(locs_a_all & locs_b_all) / max(1, smaller)
        loc_status = "compatible"
    else:
        loc_overlap = 0.0
        loc_status = "insufficient_location_info"

    base_sim = 0.50 * sem_sim + 0.25 * cgram + 0.25 * tfidf_sim
    domain_bonus = 0.06 if (cat_a and cat_b and cat_a == cat_b) else 0.0

    if not category_compatible or state_conflict:
        final_score = base_sim * 0.30
        status = "unrelated_or_distinct"
    elif loc_status == "conflict":
        final_score = base_sim * 0.45
        status = "related_different_location"
    elif exact:
        final_score = 1.0
        status = "potential_duplicate_incident" if loc_status == "compatible" else "related_insufficient_location"
    else:
        final_score = min(1.0, base_sim + domain_bonus + (0.18 * loc_overlap if loc_status == "compatible" else 0.0))
        if loc_status == "compatible" and final_score >= threshold:
            status = "potential_duplicate_incident"
        elif final_score >= threshold:
            status = "related_insufficient_location"
        else:
            status = "unrelated_or_distinct"

    return {
        "exact_match": exact,
        "category_a": cat_a,
        "category_b": cat_b,
        "category_compatible": category_compatible,
        "jaccard_similarity": round(jac, 4),
        "char_3gram_similarity": round(cgram, 4),
        "tfidf_cosine_similarity": round(tfidf_sim, 4),
        "semantic_embedding_similarity": round(sem_sim, 4),
        "locations_a": sorted(locs_a_all),
        "locations_b": sorted(locs_b_all),
        "location_compatibility": loc_status,
        "entity_aware_score": round(float(final_score), 4),
        "status": status,
    }
