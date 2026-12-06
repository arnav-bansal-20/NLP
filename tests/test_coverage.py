"""Unit tests for type-token frequency counting and vocabulary coverage invariants."""

from collections import Counter

from src.coverage_analysis import compute_coverage_analysis
from src.type_token_analysis import compute_type_token_analysis


def test_frequency_and_coverage_invariants(tmp_path):
    tokens = ["है", "की", "को", "है", "बिजली", "पानी", "है", "सड़क", "की", "जल"]
    csv_dir = tmp_path / "csv"
    json_dir = tmp_path / "json"

    freq, stats = compute_type_token_analysis(
        tokens,
        prefix="test",
        csv_dir=csv_dir,
        json_dir=json_dir,
        growth_step=5,
        top_ks=[2, 5],
    )

    assert sum(freq.values()) == stats["total_tokens"] == len(tokens)
    assert len(freq) == stats["unique_types"] == 7

    cov = compute_coverage_analysis(freq, "test", csv_dir, json_dir, thresholds=[50, 80, 100])
    assert len(cov) == 3
    # Monotonically increasing min_word_types and actual_coverage_pct
    for i in range(1, len(cov)):
        assert cov[i]["min_word_types"] >= cov[i - 1]["min_word_types"]
        assert cov[i]["actual_coverage_pct"] >= cov[i - 1]["actual_coverage_pct"]
    assert cov[-1]["actual_coverage_pct"] == 100.0
    assert cov[-1]["min_word_types"] == len(freq)
