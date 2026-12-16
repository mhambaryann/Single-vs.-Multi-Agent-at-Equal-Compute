
"""Tests for historical offline gating evaluation."""

import pytest

from scripts import evaluate_gating as evaluator
from tasks.registry import get_task


def make_run(text, correct, tokens, calls, finish="stop"):
    return {
        "id": "test-question-1",
        "repeat": 0,
        "gold": "Paris",
        "predicted": "Paris" if correct else None,
        "text": text,
        "correct": correct,
        "f1": float(correct),
        "prompt_tokens": tokens // 2,
        "completion_tokens": tokens // 2,
        "total_tokens": tokens,
        "calls": calls,
        "cached_calls": 0,
        "wall_seconds": 2.0,
        "trace": [{"finish_reason": finish}],
    }


def install_pair(monkeypatch, cot, critic):
    task = get_task("hotpotqa")

    config = {
        "task": "hotpotqa",
        "models": ["test-model"],
        "completion_budget": 8000,
    }

    monkeypatch.setattr(
        evaluator,
        "load_pairs",
        lambda: iter([
            (
                task, config, cot, critic,
                "cot.json", "critic.json",
            )
        ]),
    )


@pytest.mark.parametrize(
    "text, correct, finish, escalated",
    [
        ("Answer: Paris", True, "stop", False),
        ("Answer: London", False, "stop", False),
        ("Incomplete reasoning", False, "stop", True),
        ("Answer: Paris", True, "length", True),
    ],
)
def test_offline_decision(
    monkeypatch, text, correct, finish, escalated
):
    cot = make_run(text, correct, 1000, 1, finish)
    critic = make_run("Answer: Paris", True, 3000, 3)

    install_pair(monkeypatch, cot, critic)

    rows = evaluator.evaluate()

    adaptive = next(
        row for row in rows
        if row["method"] == "adaptive_gating"
    )

    assert adaptive["escalated"] is escalated

    expected = critic if escalated else cot

    assert adaptive["text"] == expected["text"]
    assert adaptive["correct"] == expected["correct"]
    assert adaptive["total_tokens"] == (
        4000 if escalated else 1000
    )
    assert adaptive["calls"] == (
        4 if escalated else 1
    )
    assert adaptive["allocated_completion_budget"] == (
        16000 if escalated else 8000
    )


def test_missing_token_metadata():
    cot = make_run("Answer: Paris", True, 1000, 1)
    critic = make_run("Answer: Paris", True, 3000, 3)

    critic["total_tokens"] = None

    combined = evaluator.combine_costs(cot, critic)

    assert combined["total_tokens"] is None
    assert combined["calls"] == 4


def test_reference_mismatch(monkeypatch):
    cot = make_run("Answer: Paris", True, 1000, 1)
    critic = make_run("Answer: Paris", True, 3000, 3)

    critic["gold"] = "London"

    install_pair(monkeypatch, cot, critic)

    with pytest.raises(ValueError, match="Reference mismatch"):
        evaluator.evaluate()


def test_missing_finish_reason(monkeypatch):
    cot = make_run("Answer: Paris", True, 1000, 1, None)
    critic = make_run("Answer: Paris", True, 3000, 3)

    install_pair(monkeypatch, cot, critic)

    with pytest.raises(ValueError, match="termination metadata"):
        evaluator.evaluate()


def test_summary_metrics(monkeypatch):
    cot = make_run("Answer: Paris", True, 1000, 1)
    critic = make_run("Answer: Paris", True, 3000, 3)

    install_pair(monkeypatch, cot, critic)

    summary = evaluator.summarize(evaluator.evaluate())

    adaptive = next(
        row for row in summary
        if row["method"] == "adaptive_gating"
    )

    assert adaptive["accuracy_pct"] == 100
    assert adaptive["escalation_rate_pct"] == 0
    assert adaptive["mean_total_tokens"] == 1000
    assert adaptive["mean_calls"] == 1
    assert adaptive["mean_f1"] == 1

    assert adaptive["token_savings_pct_vs_critic"] == (
        pytest.approx(66.6666667)
    )

    assert adaptive["accuracy_difference_pp_vs_cot"] == 0
    assert adaptive["accuracy_difference_pp_vs_critic"] == 0
