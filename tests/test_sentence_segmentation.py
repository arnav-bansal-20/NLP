"""Unit tests for Hindi sentence segmentation and boundary protection."""

from src.sentence_segmentation import evaluate_sentence_segmentation, segment_hindi_sentences


def test_basic_devanagari_boundaries():
    text = "बिजली नहीं आ रही है। पानी की भी समस्या है॥ क्या कोई अधिकारी सुनेगा? तुरंत कार्रवाई करें!"
    sents = segment_hindi_sentences(text)
    assert len(sents) == 4
    assert sents[0].endswith("।")
    assert sents[1].endswith("॥")
    assert sents[2].endswith("?")
    assert sents[3].endswith("!")


def test_abbreviations_and_initials_not_split():
    text = "डॉ. राजेंद्र प्रसाद और ए. पी. जे. अब्दुल कलाम भारत के महान नेता थे। श्री. शर्मा ने यह जानकारी दी।"
    sents = segment_hindi_sentences(text)
    assert len(sents) == 2
    assert "डॉ. राजेंद्र प्रसाद" in sents[0]
    assert "ए. पी. जे. अब्दुल कलाम" in sents[0]


def test_decimals_urls_and_ellipses_not_split():
    text = "पाई का मान 3.14 है। शिकायत https://pgportal.gov.in पर करें। आगे क्या होगा... किसी को नहीं पता।"
    sents = segment_hindi_sentences(text)
    assert len(sents) == 3
    assert "3.14" in sents[0]
    assert "https://pgportal.gov.in" in sents[1]


def test_numbered_lists_not_split():
    text = "1. सड़क की मरम्मत कराएं। 2. नालियों की सफाई कराएं।"
    sents = segment_hindi_sentences(text)
    assert len(sents) == 2
    assert sents[0].startswith("1.")
    assert sents[1].startswith("2.")


def test_evaluation_metrics():
    gold = [
        {"id": "1", "text": "पहला वाक्य है। दूसरा वाक्य है।", "expected_sentences": ["पहला वाक्य है।", "दूसरा वाक्य है।"]},
    ]
    res = evaluate_sentence_segmentation(gold)
    assert res["precision"] == 1.0
    assert res["recall"] == 1.0
    assert res["f1_score"] == 1.0
