"""Unit tests for Hindi tokenization, Unicode normalization, and grapheme length."""

import unicodedata

from src.tokenizer import (
    count_codepoints,
    count_graphemes,
    devanagari_char_ratio,
    is_hindi_word,
    is_non_hindi_word,
    is_number_token,
    is_punctuation_token,
    normalize_nfc,
    split_graphemes,
    tokenize_general,
    tokenize_hindi_words,
)


def test_nfc_normalization_preserves_devanagari():
    # NFD decomposed nukta vs NFC composed
    nfd = unicodedata.normalize("NFD", "किताबें और सड़कें")
    nfc = normalize_nfc(nfd)
    assert unicodedata.is_normalized("NFC", nfc)
    assert "किताबें" in nfc
    assert "सड़कें" in nfc


def test_hindi_word_classification():
    assert is_hindi_word("बिजली")
    assert is_hindi_word("सड़कें")
    assert is_hindi_word("स्वतंत्रता")
    assert not is_hindi_word("123")
    assert not is_hindi_word("१२३")
    assert not is_hindi_word("।")
    assert not is_hindi_word("CivicLens")
    assert is_punctuation_token("।")
    assert is_punctuation_token("॥")
    assert is_number_token("2026")
    assert is_number_token("२०२६")
    assert is_non_hindi_word("Delhi")


def test_tokenize_general_and_hindi_words():
    text = "वार्ड 12 में बिजली नहीं है! https://example.com पर शिकायत करें।"
    gen = tokenize_general(text)
    assert "12" in gen
    assert "!" in gen
    assert "।" in gen
    words = tokenize_hindi_words(text)
    assert words == ["वार्ड", "में", "बिजली", "नहीं", "है", "पर", "शिकायत", "करें"]


def test_grapheme_vs_codepoint_length():
    # "क" + halant + "ष" + "त्र" + matra etc.
    word = "स्वतंत्रता"
    cp = count_codepoints(word)
    gr = count_graphemes(word)
    assert cp > gr
    assert gr == len(split_graphemes(word))
    assert count_graphemes("नमस्ते") < count_codepoints("नमस्ते")


def test_devanagari_ratio():
    assert devanagari_char_ratio("यह एक हिंदी वाक्य है।") > 0.9
    assert devanagari_char_ratio("This is purely English text.") == 0.0
