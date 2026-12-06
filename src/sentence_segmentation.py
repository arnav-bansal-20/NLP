"""Hindi-specific sentence segmentation and evaluation module.

Handles Devanagari sentence boundary markers:
- Purn Viram (।)
- Double Danda (॥)
- Question mark (?)
- Exclamation mark (!)
- Period (.)

Protects non-boundary periods/markers:
- Abbreviations (डॉ., श्री., प्रो., स्व., ए., पी., जे., कि.मी., रु., ई., सं., पृ., मो., आदि.)
- Decimal numbers (e.g., 3.14, 98.6)
- Initials (e.g., ए. पी. जे. अब्दुल कलाम)
- URLs and email addresses
- Numbered list markers (e.g., 1., 2., (1))
- Ellipses (...)
- Quoted text
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

import regex


# Common Hindi & English-in-Hindi abbreviations that end with '.' and do not end a sentence
HINDI_ABBREVIATIONS: Set[str] = {
    "डॉ", "श्री", "श्रीमती", "सुश्री", "प्रो", "स्व", "मो", "पृ", "सं", "ई", "स",
    "कि.मी", "मी", "से.मी", "मि.मी", "रु", "क्र", "प", "नं", "दि", "ता", "वि",
    "अ", "आ", "इ", "ई", "उ", "ऊ", "ए", "ऐ", "ओ", "औ",
    "क", "ख", "ग", "घ", "च", "ज", "ट", "ठ", "ड", "ढ", "त", "थ", "द", "ध", "न",
    "प", "फ", "ब", "भ", "म", "य", "र", "ल", "व", "श", "स", "ह",
    "पी", "जे", "के", "बी", "सी", "डी", "एम", "एस", "आर", "टी", "एन", "एल", "जी",
    "Dr", "Mr", "Mrs", "Ms", "Prof", "St", "No", "Rs", "km", "etc", "e.g", "i.e", "vs",
}

URL_EMAIL_RE = regex.compile(r"(?:https?://\S+|www\.\S+|[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,})")
ELLIPSIS_RE = regex.compile(r"\.{2,}|…")
DECIMAL_RE = regex.compile(r"(?<=[0-9\u0966-\u096F])\.(?=[0-9\u0966-\u096F])")
NUMBERED_LIST_RE = regex.compile(r"(?:^|\n)\s*[0-9\u0966-\u096F]{1,3}\.\s+")

# Placeholder tokens (Private Use Area characters unlikely to appear in real text)
PH_URL = "\uE000"
PH_DEC = "\uE001"
PH_ELLIPSIS = "\uE002"
PH_ABBR = "\uE003"
PH_LIST = "\uE004"


def segment_hindi_sentences(text: str) -> List[str]:
    """Segment Hindi text into sentences, protecting abbreviations, decimals, initials, URLs, and lists."""
    if not text or not text.strip():
        return []

    protected_urls: List[str] = []

    def _mask_url(m: regex.Match) -> str:
        protected_urls.append(m.group(0))
        return f"{PH_URL}{len(protected_urls) - 1}{PH_URL}"

    work = URL_EMAIL_RE.sub(_mask_url, text)
    work = DECIMAL_RE.sub(PH_DEC, work)
    work = ELLIPSIS_RE.sub(lambda m: PH_ELLIPSIS * len(m.group(0)), work)

    # Protect numbered list prefixes at line start or inline: e.g. "1. पहला बिंदु ... 2. दूसरा बिंदु"
    work = regex.sub(
        r"(^|\s)([0-9\u0966-\u096F]{1,3})\.(?=\s+[\p{Devanagari}A-Za-z])",
        lambda m: f"{m.group(1)}{m.group(2)}{PH_LIST}",
        work,
    )

    # Protect known abbreviations and single-letter initials followed by '.'
    # e.g. "डॉ.", "ए. पी. जे.", "कि.मी."
    abbr_pattern = r"\b(" + "|".join(regex.escape(a) for a in sorted(HINDI_ABBREVIATIONS, key=len, reverse=True)) + r")\."
    work = regex.sub(abbr_pattern, lambda m: f"{m.group(1)}{PH_ABBR}", work)

    # Also protect any single Devanagari or Latin letter followed by '.' and space + letter (initials)
    work = regex.sub(
        r"(?<!\p{L})([\p{Devanagari}A-Za-z]\p{M}*)\.(?=\s+[\p{Devanagari}A-Za-z])",
        lambda m: f"{m.group(1)}{PH_ABBR}",
        work,
    )

    # Split on sentence-ending punctuation: ।, ॥, ?, !, .
    # Keep closing quotes/brackets attached to the ending sentence
    split_re = regex.compile(r"([।॥?!.]+(?:[\"'”’)\]]+)?)\s+")

    sentences: List[str] = []
    for para in work.splitlines():
        para = para.strip()
        if not para:
            continue
        parts = split_re.split(para)
        # Recombine text + delimiter pairs
        buf = ""
        i = 0
        while i < len(parts):
            chunk = parts[i]
            if i + 1 < len(parts):
                delim = parts[i + 1]
                sent = (buf + chunk + delim).strip()
                buf = ""
                i += 2
                if sent:
                    sentences.append(sent)
            else:
                buf += chunk
                i += 1
        if buf.strip():
            sentences.append(buf.strip())

    # Restore placeholders
    restored: List[str] = []
    for s in sentences:
        s = s.replace(PH_DEC, ".")
        s = s.replace(PH_ELLIPSIS, ".")
        s = s.replace(PH_ABBR, ".")
        s = s.replace(PH_LIST, ".")
        for idx, u in enumerate(protected_urls):
            s = s.replace(f"{PH_URL}{idx}{PH_URL}", u)
        s = s.strip()
        if s:
            restored.append(s)

    return restored


def evaluate_sentence_segmentation(gold_records: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Evaluate sentence segmentation precision, recall, and F1 against gold-annotated passages.

    Each record in `gold_records` has:
      - `text`: input passage string
      - `expected_sentences`: list of gold segmented sentence strings
    We measure boundary-level (character offset of sentence ends) Precision, Recall, and F1.
    """
    tp = 0
    fp = 0
    fn = 0
    exact_passage_matches = 0
    failures: List[Dict[str, Any]] = []

    for rec in gold_records:
        text = rec["text"]
        gold_sents = [s.strip() for s in rec["expected_sentences"] if s.strip()]
        pred_sents = segment_hindi_sentences(text)

        if pred_sents == gold_sents:
            exact_passage_matches += 1

        gold_boundaries = _sentence_end_offsets(text, gold_sents)
        pred_boundaries = _sentence_end_offsets(text, pred_sents)

        cur_tp = len(gold_boundaries & pred_boundaries)
        cur_fp = len(pred_boundaries - gold_boundaries)
        cur_fn = len(gold_boundaries - pred_boundaries)

        tp += cur_tp
        fp += cur_fp
        fn += cur_fn

        if cur_fp > 0 or cur_fn > 0:
            failures.append(
                {
                    "id": rec.get("id", ""),
                    "text": text,
                    "expected": gold_sents,
                    "predicted": pred_sents,
                }
            )

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    return {
        "total_passages": len(gold_records),
        "total_gold_sentences": sum(len(r["expected_sentences"]) for r in gold_records),
        "exact_passage_matches": exact_passage_matches,
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1_score": round(f1, 4),
        "sample_failures": failures[:10],
    }


def _sentence_end_offsets(full_text: str, sents: List[str]) -> Set[int]:
    """Find character end offsets of each sentence in `full_text`."""
    offsets: Set[int] = set()
    cursor = 0
    for s in sents:
        idx = full_text.find(s, cursor)
        if idx == -1:
            # Fallback: approximate end by length
            end = min(len(full_text), cursor + len(s))
        else:
            end = idx + len(s)
        offsets.add(end)
        cursor = end
    return offsets
