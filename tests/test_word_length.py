"""Unit tests for Hindi word length (code point vs grapheme) analysis."""

from collections import Counter

from src.word_length_analysis import analyze_word_lengths


def test_word_length_analysis_codepoint_vs_grapheme(tmp_path):
    freq = Counter({"कल": 5, "नमस्ते": 3, "स्वतंत्रता": 2})
    csv_dir = tmp_path / "csv"
    json_dir = tmp_path / "json"

    res = analyze_word_lengths(freq, "test", csv_dir, json_dir)
    cp_stats = res["token_codepoint_stats"]
    gr_stats = res["token_grapheme_stats"]

    assert cp_stats["total_items"] == 10
    assert gr_stats["total_items"] == 10
    assert cp_stats["mean"] > gr_stats["mean"]
    assert (csv_dir / "test_word_length_distribution.csv").exists()
    assert (json_dir / "test_word_length_stats.json").exists()
