"""Unit tests for Hindi preprocessing, noise removal, and deduplication."""

from src.preprocessing import (
    IncrementalCorpusCleaner,
    clean_unicode_and_formatting,
    remove_stopwords,
    remove_web_noise_and_emojis,
)


def test_html_and_zero_width_removal():
    raw = "\ufeff<p>यह\u200b एक <b>परीक्षण</b> है।</p>"
    cleaned = clean_unicode_and_formatting(raw)
    assert "<p>" not in cleaned
    assert "\ufeff" not in cleaned
    assert "\u200b" not in cleaned
    assert "परीक्षण" in cleaned


def test_web_noise_and_emoji_removal():
    raw = "बिजली कटौती की शिकायत https://gov.in पर भेजें @mcd_delhi #BijliCrisis 😡😡 test@example.com"
    cleaned = remove_web_noise_and_emojis(raw)
    assert "https://" not in cleaned
    assert "@mcd_delhi" not in cleaned
    assert "#BijliCrisis" not in cleaned
    assert "test@example.com" not in cleaned
    assert "😡" not in cleaned
    assert "बिजली कटौती की शिकायत" in cleaned


def test_devanagari_linguistic_features_preserved():
    raw = "डॉ. क़िला, चाँद, दुःख, प्रातः, और क्षत्रिय — सभी सुरक्षित हैं।"
    s1 = clean_unicode_and_formatting(raw)
    s2 = remove_web_noise_and_emojis(s1)
    assert "क़िला" in s2   # nukta preserved
    assert "चाँद" in s2     # chandrabindu preserved
    assert "दुःख" in s2    # visarga preserved
    assert "क्षत्रिय" in s2 # halant conjunct preserved


def test_duplicate_document_removal():
    cleaner = IncrementalCorpusCleaner(min_devanagari_ratio=0.4, min_chars=10)
    doc1 = {"doc_id": "1", "source": "test", "domain": "civic", "text": "पानी की टंकी की सफाई कराएं।"}
    doc2 = {"doc_id": "2", "source": "test", "domain": "civic", "text": "पानी की टंकी की सफाई कराएं।"}
    lm1, w1 = cleaner.process_document(doc1)
    lm2, w2 = cleaner.process_document(doc2)
    assert lm1 is not None and len(w1) > 0
    assert lm2 is None and w2 is None


def test_stopword_filtering_optional():
    tokens = ["यह", "बिजली", "की", "समस्या", "है"]
    filtered = remove_stopwords(tokens)
    assert "बिजली" in filtered
    assert "समस्या" in filtered
    assert "है" not in filtered
