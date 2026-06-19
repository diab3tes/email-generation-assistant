"""Unit tests for the deterministic hard-token extraction (fact metric)."""

from eval.metrics.fact_coverage import _extract_hard_tokens


def test_strips_trailing_punctuation():
    # 'June 25.' must yield '25' so it still matches 'June 25' in an email body.
    tokens = _extract_hard_tokens("Please reply by June 25.")
    assert "25" in tokens
    assert "25." not in tokens


def test_keeps_percent_and_internal_separators():
    tokens = _extract_hard_tokens("cut reporting time by 40% saving $15,000")
    assert "40%" in tokens
    assert "15,000" in tokens


def test_pure_words_have_no_hard_tokens():
    assert _extract_hard_tokens("no numbers in this sentence") == set()
