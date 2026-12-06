"""Hindi-aware tokenization and grapheme segmentation utilities.

Provides:
- Word-level tokenization preserving Devanagari words, combining marks,
  nukta, halant, anusvara, chandrabindu, visarga, and optional punctuation/numbers.
- Grapheme cluster segmentation using Unicode extended grapheme clusters (\\X)
  via the `regex` library.
- Devanagari character ratio and script classification helpers.
"""

from __future__ import annotations

import unicodedata
from typing import List

import regex


# Devanagari Unicode block: U+0900..U+097F
# Devanagari Extended: U+A8E0..U+A8FF
# Vedic Extensions: U+1CD0..U+1CFF
DEVANAGARI_WORD_RE = regex.compile(r"[\p{Devanagari}]+(?:['’\-][\p{Devanagari}]+)*")
GENERAL_TOKEN_RE = regex.compile(
    r"""
    https?://\S+                                  # URLs
    | www\.\S+                                    # www URLs
    | [A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}  # Emails
    | [@#][\p{L}\p{N}_]+                          # Mentions & hashtags
    | [\p{Devanagari}\p{M}]+(?:[-'][\p{Devanagari}\p{M}]+)*  # Devanagari words
    | [0-9\u0966-\u096F]+(?:[.,][0-9\u0966-\u096F]+)*        # Numbers (Arabic & Devanagari)
    | [A-Za-z]+(?:[-'][A-Za-z]+)*                 # Latin words
    | [।॥?!.,;:()\[\]{}"'“”‘’/\\—–-]+             # Punctuation
    | \S                                          # Any other non-space symbol
    """,
    regex.VERBOSE | regex.UNICODE,
)

# Strict Hindi Devanagari word (letters + Devanagari combining marks)
HINDI_WORD_ONLY_RE = regex.compile(
    r"^(?:[\u0900-\u0963\u0970-\u097F])+(?:[-'][\u0900-\u0963\u0970-\u097F]+)*$"
)

# Grapheme cluster regex (\X matches Unicode extended grapheme clusters)
GRAPHEME_RE = regex.compile(r"\X", regex.UNICODE)

# Punctuation token check
PUNCT_ONLY_RE = regex.compile(r"^[\p{P}\p{S}।॥]+$", regex.UNICODE)

# Number token check (ASCII or Devanagari digits)
NUMBER_ONLY_RE = regex.compile(r"^[0-9\u0966-\u096F]+(?:[.,][0-9\u0966-\u096F]+)*$")


def tokenize_general(text: str) -> List[str]:
    """Tokenize text into words, numbers, punctuation, URLs, etc.

    Suitable for raw corpus analysis and linguistically cleaned LM/NER corpus.
    """
    if not text:
        return []
    return GENERAL_TOKEN_RE.findall(text)


def tokenize_hindi_words(text: str) -> List[str]:
    """Extract only Hindi (Devanagari script) word tokens, excluding punctuation and numerals."""
    if not text:
        return []
    tokens = GENERAL_TOKEN_RE.findall(text)
    return [t for t in tokens if is_hindi_word(t)]


def is_devanagari_char(ch: str) -> bool:
    """Return True if character is in Devanagari Unicode block (excluding danda/digits if needed)."""
    cp = ord(ch)
    return (0x0900 <= cp <= 0x097F) or (0xA8E0 <= cp <= 0xA8FF)


def is_hindi_word(token: str) -> bool:
    """Return True if token consists of Devanagari letters/marks (not danda or digits)."""
    if not token:
        return False
    # Exclude pure danda/double-danda and Devanagari digits (U+0964..U+096F)
    return bool(HINDI_WORD_ONLY_RE.match(token))


def is_punctuation_token(token: str) -> bool:
    """Return True if token is purely punctuation or symbols."""
    return bool(PUNCT_ONLY_RE.match(token))


def is_number_token(token: str) -> bool:
    """Return True if token is an Arabic or Devanagari numeral."""
    return bool(NUMBER_ONLY_RE.match(token))


def is_non_hindi_word(token: str) -> bool:
    """Return True if token is a Latin/non-Devanagari word (excluding punctuation/numbers)."""
    if not token or is_punctuation_token(token) or is_number_token(token) or is_hindi_word(token):
        return False
    return any(ch.isalpha() for ch in token)


def devanagari_char_ratio(text: str) -> float:
    """Compute fraction of non-whitespace characters that belong to Devanagari script."""
    if not text:
        return 0.0
    non_ws = [c for c in text if not c.isspace()]
    if not non_ws:
        return 0.0
    deva = sum(1 for c in non_ws if is_devanagari_char(c))
    return deva / len(non_ws)


def count_codepoints(word: str) -> int:
    """Return length in Unicode code points (Python len())."""
    return len(word)


def split_graphemes(word: str) -> List[str]:
    """Split a word into Unicode extended grapheme clusters."""
    if not word:
        return []
    return GRAPHEME_RE.findall(word)


def count_graphemes(word: str) -> int:
    """Return length in Unicode extended grapheme clusters (visually perceived units)."""
    return len(split_graphemes(word))


def normalize_nfc(text: str) -> str:
    """Apply Unicode NFC normalization."""
    return unicodedata.normalize("NFC", text)
