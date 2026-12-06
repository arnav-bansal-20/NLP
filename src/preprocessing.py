"""Hindi-specific multi-stage preprocessing and audit pipeline for CivicLens Phase 1.

Produces two cleaned corpus variants:
1. Linguistically cleaned corpus (preserves sentence punctuation, numerals, and
   meaningful entities for future language modelling and NER).
2. Word-analysis corpus (pure Hindi Devanagari word tokens for vocabulary and
   coverage statistics).
Also optionally produces a stopword-filtered variant for comparative analysis.

Tracks token counts before/after every stage to generate a complete preprocessing
audit table and incremental cleaning experiment statistics.
"""

from __future__ import annotations

import html
import json
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import regex

from src.tokenizer import (
    devanagari_char_ratio,
    is_hindi_word,
    is_non_hindi_word,
    is_number_token,
    is_punctuation_token,
    tokenize_general,
    tokenize_hindi_words,
)
from src.utils import text_hash


# Regex patterns for noise removal
HTML_TAG_RE = regex.compile(r"<[^>]+>")
URL_RE = regex.compile(r"https?://\S+|www\.\S+", regex.IGNORECASE)
EMAIL_RE = regex.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
MENTION_RE = regex.compile(r"(?<!\S)@[\p{L}\p{N}_]+")
HASHTAG_RE = regex.compile(r"(?<!\S)#[\p{L}\p{N}_]+")
# Zero-width space, BOM, soft hyphen, directional marks (preserve ZWJ/ZWNJ only inside conjuncts if needed, strip stray ones)
ZERO_WIDTH_RE = regex.compile(r"[\u200B\u200E\u200F\u202A-\u202E\u2060\uFEFF\u00AD]")
CONTROL_CHAR_RE = regex.compile(r"[\p{Cc}&&[^\n\t]]")
# Emojis and pictographs
EMOJI_RE = regex.compile(
    r"[\U0001F300-\U0001FAFF\U00002600-\U000027BF\U0001F000-\U0001F2FF\uFE0F\u20E3]"
)
# Repeated punctuation (e.g. "!!!!", "....", "----")
REPEATED_PUNCT_RE = regex.compile(r"([!?।॥\-_=*~])\1{2,}")
# Boilerplate / header lines common in web/news/wiki/PIB
BOILERPLATE_RE = regex.compile(
    r"^(?:यह भी पढ़ें|और पढ़ें|पढ़ें पूरा|स्रोत\s*:|फोटो\s*:|डिस्क्लेमर\s*:|ताजा खबरें|श्रेणी\s*:)",
    regex.IGNORECASE,
)
# Orphaned Devanagari combining marks at the start of a word (malformed Devanagari)
ORPHAN_MARK_RE = regex.compile(r"(?<!\p{Devanagari})[\u0900-\u0903\u093A-\u094F\u0951-\u0957\u0962-\u0963]+")
MULTI_SPACE_RE = regex.compile(r"[ \t\u00A0]+")
MULTI_NEWLINE_RE = regex.compile(r"\n{3,}")

# Standard Hindi stopwords (for optional comparative variant only — NOT removed from primary corpus)
HINDI_STOPWORDS: Set[str] = {
    "के", "का", "की", "को", "में", "से", "है", "हैं", "और", "एक", "पर", "ने", "इस",
    "भी", "कर", "हो", "नहीं", "कि", "तो", "ही", "था", "थे", "थी", "किया", "गया",
    "यह", "वह", "जो", "अपनी", "अपने", "होता", "होती", "होते", "गई", "गए", "लिए",
    "तथा", "एवं", "या", "द्वारा", "साथ", "बाद", "जब", "तब", "अब", "तक", "कुछ",
    "बहुत", "कहा", "रहा", "रही", "रहे", "सकता", "सकती", "सकते", "दिया", "दिए",
    "गया", "हुआ", "हुई", "हुए", "उस", "उन", "इन", "हम", "आप", "मैं", "तुम",
    "किसी", "सभी", "कोई", "हर", "अगर", "लेकिन", "मगर", "परंतु", "अथवा", "यदि",
    "क्योंकि", "इसलिए", "जैसे", "वैसे", "जहाँ", "यहाँ", "वहाँ", "कहाँ", "कैसे",
    "कौन", "क्या", "कब", "क्यों", "हूँ", "होगा", "होगी", "होंगे", "रहेगा", "जाता",
    "जाती", "जाते", "करना", "करने", "करते", "करती", "वाले", "वाली", "वाला",
}


@dataclass
class StageStats:
    """Tracks token counts before and after a cleaning operation."""
    stage_name: str
    reason: str
    tokens_before: int = 0
    tokens_after: int = 0
    docs_before: int = 0
    docs_after: int = 0

    @property
    def tokens_removed(self) -> int:
        return max(0, self.tokens_before - self.tokens_after)

    @property
    def pct_removed(self) -> float:
        if self.tokens_before == 0:
            return 0.0
        return (self.tokens_removed / self.tokens_before) * 100.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "cleaning_operation": self.stage_name,
            "tokens_before": self.tokens_before,
            "tokens_after": self.tokens_after,
            "tokens_removed": self.tokens_removed,
            "percentage_removed": round(self.pct_removed, 4),
            "docs_before": self.docs_before,
            "docs_after": self.docs_after,
            "reason_for_cleaning": self.reason,
        }


def clean_unicode_and_formatting(text: str) -> str:
    """Stage 1: Unicode NFC normalization, HTML unescape/tags, control & zero-width chars."""
    if not text:
        return ""
    text = html.unescape(text)
    text = HTML_TAG_RE.sub(" ", text)
    text = ZERO_WIDTH_RE.sub("", text)
    text = CONTROL_CHAR_RE.sub(" ", text)
    # Remove stray ZWJ/ZWNJ not between Devanagari letters
    text = regex.sub(r"(?<!\p{Devanagari})[\u200C\u200D]|[\u200C\u200D](?!\p{Devanagari})", "", text)
    text = unicodedata.normalize("NFC", text)
    # Remove orphaned Devanagari combining marks
    text = ORPHAN_MARK_RE.sub("", text)
    text = MULTI_SPACE_RE.sub(" ", text)
    return text.strip()


def remove_web_noise_and_emojis(text: str) -> str:
    """Stage 2: Remove URLs, emails, social mentions, hashtags, emojis, boilerplate headers."""
    if not text:
        return ""
    text = URL_RE.sub(" ", text)
    text = EMAIL_RE.sub(" ", text)
    text = MENTION_RE.sub(" ", text)
    text = HASHTAG_RE.sub(" ", text)
    text = EMOJI_RE.sub(" ", text)
    text = REPEATED_PUNCT_RE.sub(r"\1", text)

    cleaned_lines = []
    for line in text.splitlines():
        s = line.strip()
        if not s:
            continue
        if BOILERPLATE_RE.match(s):
            continue
        cleaned_lines.append(s)

    text = "\n".join(cleaned_lines)
    text = MULTI_SPACE_RE.sub(" ", text)
    text = MULTI_NEWLINE_RE.sub("\n\n", text)
    return text.strip()


def filter_non_hindi_document(text: str, min_devanagari_ratio: float = 0.40, min_chars: int = 30) -> bool:
    """Return True if document passes Hindi script ratio and minimum length checks."""
    if not text or len(text) < min_chars:
        return False
    return devanagari_char_ratio(text) >= min_devanagari_ratio


def to_word_analysis_tokens(text: str) -> List[str]:
    """Extract pure Hindi Devanagari word tokens (no punctuation, numerals, or Latin words)."""
    return tokenize_hindi_words(text)


def remove_stopwords(tokens: List[str]) -> List[str]:
    """Filter out standard Hindi stopwords (for optional comparative variant only)."""
    return [t for t in tokens if t not in HINDI_STOPWORDS]


class IncrementalCorpusCleaner:
    """Runs the 5-stage incremental cleaning pipeline with full audit logging."""

    def __init__(self, min_devanagari_ratio: float = 0.40, min_chars: int = 30):
        self.min_devanagari_ratio = min_devanagari_ratio
        self.min_chars = min_chars
        self.stages: List[StageStats] = [
            StageStats("1. HTML/Unicode/Control Normalization", "Strip HTML/XML tags, BOM, zero-width & control chars, apply NFC, fix orphaned Devanagari marks"),
            StageStats("2. Web Noise, Emojis & Boilerplate Removal", "Remove URLs, emails, @mentions, #hashtags, emojis, repeated punctuation, and boilerplate headers"),
            StageStats("3. Language & Script Filtering", "Filter out non-Hindi / low-Devanagari-ratio documents (<40% Devanagari) and ultra-short fragments"),
            StageStats("4. Document & Sentence Deduplication", "Remove exact duplicate documents and duplicate sentences within/across documents"),
            StageStats("5. Word-Analysis Filtering (Non-Hindi, Numerals, Punctuation)", "Exclude punctuation, Arabic/Devanagari numerals, and non-Hindi tokens for pure vocabulary analysis"),
        ]
        self._seen_doc_hashes: Set[str] = set()
        self._seen_sent_hashes: Set[str] = set()

    def process_document(self, doc: Dict[str, Any]) -> Tuple[Optional[Dict[str, Any]], Optional[List[str]]]:
        """Process one document through all 5 stages and update audit counters.

        Returns:
            (lm_doc, word_tokens) or (None, None) if filtered/duplicate.
        """
        raw_text = doc.get("text") or ""
        raw_tokens = tokenize_general(raw_text)
        n_raw = len(raw_tokens)

        # Stage 1: Unicode & HTML/control cleaning
        self.stages[0].docs_before += 1
        self.stages[0].tokens_before += n_raw
        s1_text = clean_unicode_and_formatting(raw_text)
        s1_tokens = tokenize_general(s1_text)
        n_s1 = len(s1_tokens)
        self.stages[0].tokens_after += n_s1
        if s1_text:
            self.stages[0].docs_after += 1

        # Stage 2: Web noise, emojis, boilerplate
        self.stages[1].docs_before += 1 if s1_text else 0
        self.stages[1].tokens_before += n_s1
        s2_text = remove_web_noise_and_emojis(s1_text)
        s2_tokens = tokenize_general(s2_text)
        n_s2 = len(s2_tokens)
        self.stages[1].tokens_after += n_s2
        if s2_text:
            self.stages[1].docs_after += 1

        # Stage 3: Language & script filtering
        self.stages[2].docs_before += 1 if s2_text else 0
        self.stages[2].tokens_before += n_s2
        if not filter_non_hindi_document(s2_text, self.min_devanagari_ratio, self.min_chars):
            return None, None
        self.stages[2].docs_after += 1
        self.stages[2].tokens_after += n_s2

        # Stage 4: Document & sentence deduplication
        self.stages[3].docs_before += 1
        self.stages[3].tokens_before += n_s2
        d_hash = text_hash(s2_text)
        if d_hash in self._seen_doc_hashes:
            return None, None
        self._seen_doc_hashes.add(d_hash)

        # Deduplicate repeated lines/paragraphs across corpus
        kept_lines = []
        for line in s2_text.splitlines():
            ls = line.strip()
            if not ls:
                continue
            lh = text_hash(ls)
            if len(ls) > 40 and lh in self._seen_sent_hashes:
                continue
            self._seen_sent_hashes.add(lh)
            kept_lines.append(ls)

        s4_text = "\n".join(kept_lines).strip()
        if len(s4_text) < self.min_chars:
            return None, None
        s4_tokens = tokenize_general(s4_text)
        n_s4 = len(s4_tokens)
        self.stages[3].docs_after += 1
        self.stages[3].tokens_after += n_s4

        # Stage 5: Word-analysis variant (pure Hindi words)
        self.stages[4].docs_before += 1
        self.stages[4].tokens_before += n_s4
        word_tokens = [t for t in s4_tokens if is_hindi_word(t)]
        n_s5 = len(word_tokens)
        if n_s5 == 0:
            return None, None
        self.stages[4].docs_after += 1
        self.stages[4].tokens_after += n_s5

        lm_doc = {
            "doc_id": doc.get("doc_id", ""),
            "source": doc.get("source", ""),
            "domain": doc.get("domain", "general"),
            "title": clean_unicode_and_formatting(doc.get("title") or ""),
            "text": s4_text,
            "num_tokens_lm": n_s4,
            "num_tokens_words": n_s5,
        }
        return lm_doc, word_tokens

    def get_audit_table(self) -> List[Dict[str, Any]]:
        """Return preprocessing audit table as list of dicts."""
        return [s.to_dict() for s in self.stages]
