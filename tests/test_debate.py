
from types import SimpleNamespace

import pytest

from agents.debate import run_debate


def test_debate_workflow(monkeypatch):

    recorded_calls = []

    responses = [
        "Initial solution 1. Answer: 170",
        "Initial solution 2. Answer: 180",
        "Revised solution 1. Answer: 180",
        "Revised solution 2. Answer: 180",
        "Both revised solutions are correct. Answer: 180",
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

    monkeypatch.setattr(
        "agents.common.chat", fake_chat
    )

    result = run_debate(
        "What is 15 multiplied by 12?",
        completion_budget=3000,
        rounds=1,
    )

    assert result["calls"] == 5

    assert result["rounds"] == 1

    assert [
        call["role"] for call in result["trace"]
    ] == [
        "solver_1",
        "solver_2",
        "debater_1_round_1",
        "debater_2_round_1",
        "judge",
    ]

    # Initial solvers must not see each other's answers.
    assert responses[0] not in (
        recorded_calls[1]["messages"][1]["content"]
    )

    # Both debaters receive the initial solutions.
    for index in (2, 3):

        prompt = recorded_calls[index]["messages"][1]["content"]

        assert responses[0] in prompt
        assert responses[1] in prompt

    # Debater 2 must not see Debater 1's new revision.
    assert responses[2] not in (
        recorded_calls[3]["messages"][1]["content"]
    )

    # Judge receives both revised solutions.
    judge_prompt = recorded_calls[4]["messages"][1]["content"]

    assert responses[2] in judge_prompt
    assert responses[3] in judge_prompt

    assert "Answer: 180" in result["text"]

    # Verify token accounting.
    assert result["prompt_tokens"] == 500
    assert result["completion_tokens"] == 250
    assert result["total_tokens"] == 750

    assert sum(
        call["max_tokens"] for call in recorded_calls
    ) == 3000


def test_zero_rounds(monkeypatch):

    def fake_chat(messages, **kwargs):

        return SimpleNamespace(
            text="Answer: 42",
            prompt_tokens=20,
            completion_tokens=5,
            seconds=0.1,
            cached=False,
            model="test-model",
        )

    monkeypatch.setattr(
        "agents.common.chat", fake_chat
    )

    result = run_debate(
        "Test question",
        rounds=0,
    )

    assert result["calls"] == 3

    assert [
        call["role"] for call in result["trace"]
    ] == [
        "solver_1",
        "solver_2",
        "judge",
    ]


def test_multiple_rounds(monkeypatch):

    recorded_calls = []

    def fake_chat(messages, **kwargs):

        recorded_calls.append({
            "messages": messages,
            **kwargs,
        })

        return SimpleNamespace(
            text=f"Response {len(recorded_calls)}",
            prompt_tokens=10,
            completion_tokens=5,
            seconds=0.1,
            cached=False,
            model="test-model",
        )

    monkeypatch.setattr(
        "agents.common.chat", fake_chat
    )

    result = run_debate(
        "Test question",
        context="Test document",
        rounds=2,
        completion_budget=1001,
    )

    assert result["calls"] == 7

    # Round 2 receives both outputs from round 1.
    for index in (4, 5):

        prompt = recorded_calls[index]["messages"][1]["content"]

        assert "Response 3" in prompt
        assert "Response 4" in prompt

    # Every agent receives the document context.
    for call in recorded_calls:

        assert "Test document" in call["messages"][1]["content"]

    # The total budget remains unchanged.
    assert sum(
        call["max_tokens"] for call in recorded_calls
    ) == 1001

    # Every call has a distinct cache sample ID.
    sample_ids = [
        call["sample_id"] for call in recorded_calls
    ]

    assert len(set(sample_ids)) == 7


def test_invalid_configuration():

    with pytest.raises(ValueError):
        run_debate("Test question", rounds=-1)

    with pytest.raises(ValueError):
        run_debate(
            "Test question",
            rounds=2,
            completion_budget=3,
        )
