"""The reading benchmark must count losses, wrong names and unsafe fallbacks separately."""
from collections import Counter
from dataclasses import replace
import sys

import pytest

from scripts import benchmark_numbered_evidence as probe


def test_generated_question_uses_original_title_even_in_a_combined_summary():
    trials = list(probe.trials())
    assert Counter(t.shape for t in trials) == {
        "reversed": 192, "combined": 192, "shuffled": 192, "grouped": 192,
    }
    assert sum(t.question.endswith("？") for t in trials) == 384
    for t in trials:
        assert sum(v is not None for v in t.expected.items) == 1
        assert t.title in t.expected.render()
        assert t.expected.focus == t.original.focus
        assert "condition=by appointment only" in t.expected.render()
    assert any(t.shape == "combined" and " / " in t.expected.render() for t in trials)


def test_probe_detects_absent_and_wrong_targets(monkeypatch):
    trial = next(probe.trials())
    budget = probe.budget_evidence

    def missing(cards, question, **kwargs):
        if question == trial.question:
            return [], {}
        return budget(cards, question, **kwargs)

    monkeypatch.setattr(probe, "budget_evidence", missing)
    assert probe.measure(trial) == {"n": 1, "missing": 1, "safe_if_too_large": 1}

    def choose(cards, question, **kwargs):
        if question != trial.question:
            return budget(cards, question, **kwargs)
        view = probe.card_for(trial.expected)
        # Keep the correct target even under a smaller limit, simulating a budget bug.
        return [replace(view, id=cards[0].id)], {"evidence_estimated_tokens": 1, "evidence_budget_tokens": 1}

    monkeypatch.setattr(probe, "budget_evidence", choose)
    assert probe.measure(trial) == {"n": 1, "correct": 1, "safe_if_too_large": 0}
    assert probe.measure(replace(trial, title="A different name"))["wrong"] == 1


def test_strict_probe_rejects_missing_group_even_with_a_perfect_total(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["probe", "--strict"])
    monkeypatch.setattr(probe, "run", lambda: dict(groups={}, total=dict(n=768, correct=768)))
    with pytest.raises(SystemExit) as error:
        probe.main()
    assert error.value.code == 1
