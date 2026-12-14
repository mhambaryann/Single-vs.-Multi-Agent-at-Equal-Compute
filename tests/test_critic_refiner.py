
from types import SimpleNamespace

import pytest

from agents.common import split_budget
from agents.critic_refiner import run_critic_refiner


def test_budget_allocation():

    assert split_budget(3000) == (1200, 600, 1200)

    budgets = split_budget(1001)

    assert sum(budgets) == 1001
    assert all(budget > 0 for budget in budgets)


def test_invalid_budget():

    with pytest.raises(ValueError):
        split_budget(0)


def test_critic_refiner_workflow(monkeypatch):

    recorded_calls = []

    responses = [
        "15 * 12 = 170\nAnswer: 170",
        "The multiplication is incorrect. The answer is 180.",
        "15 * 12 = 180\nAnswer: 180",
    ]

    def fake_chat(messages, **kwargs):

        index = len(recorded_calls)

        recorded_calls.append({
            "messages": messages,
            **kwargs,
        })

        return SimpleNamespace(
            text=responses[index],
            prompt_tokens=100,
            completion_tokens=50,
            seconds=0.1,
            cached=False,
            model="test-model",
        )

    monkeypatch.setattr("agents.common.chat", fake_chat)

    result = run_critic_refiner(
        "What is 15 multiplied by 12?",
        completion_budget=3000,
    )

    # Correct number and order of agent calls.
    assert result["calls"] == 3

    assert [call["role"] for call in result["trace"]] == [
        "solver",
        "critic",
        "refiner",
    ]

    # Correct information passed between agents.
    assert "Answer: 170" in recorded_calls[1]["messages"][1]["content"]

    assert responses[1] in recorded_calls[2]["messages"][1]["content"]

    # Correct final output.
    assert "Answer: 180" in result["text"]

    # Correct token accounting.
    assert result["prompt_tokens"] == 300
    assert result["completion_tokens"] == 150
    assert result["total_tokens"] == 450

    # Correct budget allocation.
    assert [
        call["max_tokens"] for call in recorded_calls
    ] == [1200, 600, 1200]

    assert result["cached_calls"] == 0


def test_context_is_passed_to_agents(monkeypatch):

    recorded_messages = []

    def fake_chat(messages, **kwargs):

        recorded_messages.append(messages)

        return SimpleNamespace(
            text="Answer: Paris",
            prompt_tokens=20,
            completion_tokens=5,
            seconds=0.1,
            cached=False,
            model="test-model",
        )

    monkeypatch.setattr("agents.common.chat", fake_chat)

    run_critic_refiner(
        "What is the capital of France?",
        context="Paris is the capital of France.",
    )

    assert len(recorded_messages) == 3

    for messages in recorded_messages:
        assert "Paris is the capital of France." in messages[1]["content"]
