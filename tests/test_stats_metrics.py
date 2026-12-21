import pytest

from evalkit.metrics import groundedness, json_valid, keyword_recall, token_f1
from evalkit.stats import bootstrap_ci, paired_bootstrap, spearman, weighted_kappa


def test_kappa_perfect_chance_and_off_by_one():
    assert weighted_kappa([1, 2, 3, 4, 5], [1, 2, 3, 4, 5], [1, 2, 3, 4, 5]) == 1.0
    near = weighted_kappa([1, 2, 3, 4, 5], [2, 3, 4, 5, 5], [1, 2, 3, 4, 5])
    far = weighted_kappa([1, 2, 3, 4, 5], [5, 4, 3, 2, 1], [1, 2, 3, 4, 5])
    assert 0.5 < near < 1 and far < 0


def test_spearman_handles_ties():
    assert spearman([1, 2, 3, 4], [10, 20, 30, 40]) == 1.0
    assert spearman([1, 2, 3, 4], [4, 3, 2, 1]) == -1.0
    assert spearman([1, 1, 2, 3], [1, 1, 2, 3]) == 1.0


def test_bootstrap_is_reproducible_and_contains_the_mean():
    values = [0.2, 0.4, 0.6, 0.8, 1.0] * 4
    low, high = bootstrap_ci(values)
    assert low <= 0.6 <= high
    assert bootstrap_ci(values) == (low, high)
    assert bootstrap_ci([1.0]) is None


def test_paired_bootstrap_detects_a_real_change_only():
    base = [0.5, 0.6, 0.7, 0.8] * 5
    assert paired_bootstrap(base, [v + 0.1 for v in base])["significant"] is True
    noisy = [v + (0.05 if i % 2 else -0.05) for i, v in enumerate(base)]
    assert paired_bootstrap(base, noisy)["significant"] is False


def test_token_f1_and_keywords():
    assert token_f1("Refunds take 5-7 business days", "Refunds take 5-7 business days") == 1.0
    assert token_f1("hello", "goodbye") == 0.0
    assert keyword_recall("Use the status page", ["status page", "engineers"]) == 0.5
    assert keyword_recall("x", []) is None
    assert json_valid('{"a": 1}') == 1.0 and json_valid("{") == 0.0


def test_groundedness_names_the_invented_sentence():
    context = ["Refunds go back to the original payment method within 5-7 business days."]
    result = groundedness("Refunds go back to your original payment method within 5-7 business days. "
                          "We will also send you a 20% discount code.", context)
    assert result["score"] == 0.5
    assert result["unsupported"] == ["We will also send you a 20% discount code."]
    assert groundedness("anything", []) is None
