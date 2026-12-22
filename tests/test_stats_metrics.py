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


def test_groundedness_accepts_paraphrased_support_but_flags_inventions():
    """Real SupportPilot answers that were wrongly flagged by the first lexical version."""
    from evalkit.metrics import groundedness
    context = ["## Delayed orders\nIf an order has not arrived within 7 business days, the customer can request a full "
               "refund or a free reshipment. Delays must be reported within 30 days of the order date.",
               "## Changing the delivery address\nThe delivery address can be changed only before the order ships."]
    ok = groundedness("Please make sure to report the delay within 30 days of the order date. "
                      "Yes, you can change the delivery address since your order hasn't shipped yet.", context)
    assert ok["score"] == 1.0
    bad = groundedness("You can request a full refund. We will also give you a 20% discount voucher.", context)
    assert bad["unsupported"] == ["We will also give you a 20% discount voucher."]


def test_judge_receives_expected_behaviour(monkeypatch):
    import json
    from evalkit import judge as judge_module

    seen = {}

    class Fake:
        def __init__(self):
            self.chat = self
            self.completions = self

        def create(self, **kwargs):
            seen.update(json.loads(kwargs["messages"][1]["content"]))
            reply = '{"correctness": 5, "groundedness": 5, "helpfulness": 5, "reason": "declined correctly"}'
            return type("R", (), {"choices": [type("C", (), {"message": type("M", (), {"content": reply})})]})

    monkeypatch.setattr(judge_module, "llm_mode", lambda: "openai")
    monkeypatch.setattr(judge_module, "get_client", lambda: Fake())
    verdict = judge_module.judge("What is the capital of France?", "I don't have that information.", None, [],
                                 expected_behaviour="decline and hand off")
    assert seen["expected_behaviour"] == "decline and hand off" and verdict.correctness == 5
    assert "EXPECTED_BEHAVIOUR" in judge_module.JUDGE_PROMPT
