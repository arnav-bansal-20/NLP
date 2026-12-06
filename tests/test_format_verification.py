"""Unit tests for UTF-8 verification, CRLF->LF conversion, and audit representative cases."""

from pathlib import Path

from src.format_verification import ensure_utf8_and_lf, verify_utf8_file
from src.preprocessing import clean_unicode_and_formatting, remove_web_noise_and_emojis
from src.sentence_segmentation import segment_hindi_sentences
from src.tokenizer import tokenize_hindi_words


def test_crlf_to_lf_and_bom_removal(tmp_path):
    raw = tmp_path / "sample.txt"
    out = tmp_path / "out.txt"
    raw.write_bytes(b"\xef\xbb\xbf" + "पहली पंक्ति।\r\nदूसरी पंक्ति।\r\n".encode("utf-8"))

    stats = ensure_utf8_and_lf(raw, out)
    assert stats["bom_stripped"] is True
    assert stats["crlf_converted"] is True
    assert verify_utf8_file(out) is True
    content = out.read_bytes()
    assert b"\r\n" not in content
    assert not content.startswith(b"\xef\xbb\xbf")


def test_representative_hindi_words_preserved():
    words = ["हिंदी", "संस्कृति", "स्वास्थ्य", "प्रार्थना", "क्षेत्र", "ज़िम्मेदारी", "विद्यालय", "बच्चों", "स्वच्छता"]
    cleaned = remove_web_noise_and_emojis(clean_unicode_and_formatting(" ".join(words) + "।"))
    assert tokenize_hindi_words(cleaned) == words


def test_audit_sentence_cases():
    assert len(segment_hindi_sentences("डॉ. शर्मा आज अस्पताल गए।")) == 1
    assert len(segment_hindi_sentences("पानी की आपूर्ति कब शुरू होगी?")) == 1
    assert len(segment_hindi_sentences("ए. पी. जे. अब्दुल कलाम भारत के राष्ट्रपति थे।")) == 1
    assert len(segment_hindi_sentences("पानी का स्तर 3.14 मीटर है।")) == 1
    assert len(segment_hindi_sentences("हमारे क्षेत्र में बिजली नहीं है। कृपया समस्या का समाधान करें।")) == 2
