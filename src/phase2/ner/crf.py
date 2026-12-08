"""Hindi Named Entity Recognition: CRF baseline + separate rule-based civic entity supplement."""

from __future__ import annotations

import pickle
import time
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

import regex
import sklearn_crfsuite

from src.tokenizer import is_hindi_word


def word2features(sent: List[str], i: int) -> Dict[str, Any]:
    """Extract Hindi-aware morphological and contextual features for token i."""
    w = sent[i]
    feats: Dict[str, Any] = {
        "bias": 1.0,
        "word": w,
        "word.len": len(w),
        "word.isdigit": w.isdigit(),
        "word.isascii": w.isascii(),
        "word.ishindi": is_hindi_word(w),
        "prefix2": w[:2],
        "prefix3": w[:3],
        "suffix2": w[-2:],
        "suffix3": w[-3:],
    }
    if i > 0:
        w1 = sent[i - 1]
        feats.update({"-1:word": w1, "-1:suffix2": w1[-2:], "-1:isdigit": w1.isdigit()})
    else:
        feats["BOS"] = True

    if i < len(sent) - 1:
        w1 = sent[i + 1]
        feats.update({"+1:word": w1, "+1:suffix2": w1[-2:], "+1:isdigit": w1.isdigit()})
    else:
        feats["EOS"] = True
    return feats


def extract_spans(tokens: List[str], tags: List[str]) -> Set[Tuple[int, int, str]]:
    """Extract exact entity spans (start_idx, end_idx_exclusive, entity_type) from BIO tags."""
    spans: Set[Tuple[int, int, str]] = set()
    start = -1
    cur_type = ""
    for i, tag in enumerate(tags):
        if tag.startswith("B-"):
            if start != -1:
                spans.add((start, i, cur_type))
            start = i
            cur_type = tag[2:]
        elif tag.startswith("I-") and start != -1 and tag[2:] == cur_type:
            continue
        else:
            if start != -1:
                spans.add((start, i, cur_type))
                start = -1
                cur_type = ""
    if start != -1:
        spans.add((start, len(tags), cur_type))
    return spans


def evaluate_ner_spans(
    all_tokens: List[List[str]],
    gold_tags: List[List[str]],
    pred_tags: List[List[str]],
) -> Dict[str, Any]:
    """Compute exact-span entity-level Precision, Recall, F1 (overall and per-class)."""
    tp = fp = fn = 0
    per_class: Dict[str, Dict[str, int]] = {}

    for toks, g, p in zip(all_tokens, gold_tags, pred_tags):
        g_spans = extract_spans(toks, g)
        p_spans = extract_spans(toks, p)
        tp += len(g_spans & p_spans)
        fp += len(p_spans - g_spans)
        fn += len(g_spans - p_spans)

        for sp in g_spans | p_spans:
            etype = sp[2]
            if etype not in per_class:
                per_class[etype] = {"tp": 0, "fp": 0, "fn": 0}
            if sp in g_spans and sp in p_spans:
                per_class[etype]["tp"] += 1
            elif sp in p_spans:
                per_class[etype]["fp"] += 1
            else:
                per_class[etype]["fn"] += 1

    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0

    class_metrics = {}
    for etype, c in sorted(per_class.items()):
        cp = c["tp"] / (c["tp"] + c["fp"]) if (c["tp"] + c["fp"]) else 0.0
        cr = c["tp"] / (c["tp"] + c["fn"]) if (c["tp"] + c["fn"]) else 0.0
        cf1 = (2 * cp * cr / (cp + cr)) if (cp + cr) else 0.0
        class_metrics[etype] = {"precision": round(cp, 4), "recall": round(cr, 4), "f1": round(cf1, 4), "support": c["tp"] + c["fn"]}

    return {
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "per_class": class_metrics,
    }


def train_crf_ner(
    train_sents: List[List[str]],
    train_tags: List[List[str]],
    test_sents: List[List[str]],
    test_tags: List[List[str]],
    save_path: Path | None = None,
) -> Tuple[sklearn_crfsuite.CRF, Dict[str, Any]]:
    t0 = time.time()
    x_train = [[word2features(s, i) for i in range(len(s))] for s in train_sents]
    x_test = [[word2features(s, i) for i in range(len(s))] for s in test_sents]

    crf = sklearn_crfsuite.CRF(
        algorithm="lbfgs",
        c1=0.1,
        c2=0.1,
        max_iterations=80,
        all_possible_transitions=True,
    )
    crf.fit(x_train, train_tags)
    train_time = round(time.time() - t0, 2)

    pred_tags = crf.predict(x_test)
    metrics = evaluate_ner_spans(test_sents, test_tags, pred_tags)
    metrics["model_name"] = "CRF Baseline"
    metrics["training_time_sec"] = train_time

    if save_path:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        with open(save_path, "wb") as f:
            pickle.dump(crf, f)
    return crf, metrics


# Separate rule-based civic supplement (explicitly labeled as rule-based, not learned)
DURATION_RE = regex.compile(r"(?:पिछले\s+)?(?:[0-9\u0966-\u096F]+|एक|दो|तीन|चार|पाँच|पांच|छह|सात|आठ|नौ|दस|कई)\s+(?:दिन|दिनों|सप्ताह|हफ्ते|हफ्तों|महीने|महीनों|माह|साल|वर्ष|घंटे|घंटों)(?:\s+से)?")
FACILITY_WORDS = {"अस्पताल", "चिकित्सालय", "स्कूल", "विद्यालय", "प्राथमिक स्वास्थ्य केंद्र", "क्लीनिक", "आंगनवाड़ी", "थाना"}
INFRA_WORDS = {"सड़क", "सड़कें", "पुल", "ट्रांसफार्मर", "पाइपलाइन", "टंकी", "नाली", "सीवर", "सीवरेज", "खंभा", "मीटर"}


def extract_civic_entities_rule_based(text: str) -> List[Dict[str, str]]:
    """Rule-based civic entity supplement for DURATION, FACILITY, and INFRASTRUCTURE."""
    entities: List[Dict[str, str]] = []
    for m in DURATION_RE.finditer(text):
        entities.append({"text": m.group(0).strip(), "type": "DURATION", "source": "rule_based"})
    for fac in sorted(FACILITY_WORDS, key=len, reverse=True):
        if fac in text:
            entities.append({"text": fac, "type": "FACILITY", "source": "rule_based"})
    for inf in sorted(INFRA_WORDS, key=len, reverse=True):
        if inf in text:
            entities.append({"text": inf, "type": "INFRASTRUCTURE", "source": "rule_based"})
    return entities
