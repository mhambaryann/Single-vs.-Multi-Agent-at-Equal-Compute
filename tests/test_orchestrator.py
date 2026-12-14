
from threading import Barrier, Lock
from types import SimpleNamespace

import pytest

from agents.orchestrator import (
    parse_plan,
    run_orchestrator,
)


def test_parse_valid_plan():

    tasks, fallback = parse_plan(
        '["Calculate unit price", "Calculate total cost"]',
        2,
    )

    assert tasks == [
        "Calculate unit price",
        "Calculate total cost",
    ]

    assert fallback is False


def test_invalid_plan_fallback():

    tasks, fallback = parse_plan(
        "This is not a valid JSON plan.",
        3,
    )

    assert len(tasks) == 3
    assert all(task.strip() for task in tasks)
    assert fallback is True


def test_orchestrator_workflow(monkeypatch):

    recorded_calls = {}
    lock = Lock()

    responses = {
        "planner": (
            '["Calculate unit price", '
            '"Calculate total cost"]'
        ),
        "worker_1": "The unit price is $2.",
        "worker_2": "25 apples cost $50.",
        "synthesizer": "The final cost is $50.\nAnswer: 50",
    }

    def fake_chat(messages, **kwargs):

        role = kwargs["tag"].split("/")[-1]

        with lock:
            recorded_calls[role] = {
                "messages": messages,
                **kwargs,
            }

        return SimpleNamespace(
            text=responses[role],
            prompt_tokens=100,
            completion_tokens=50,
            seconds=0.1,
            cached=False,
            model="test-model",
        )

    monkeypatch.setattr(
        "agents.common.chat", fake_chat
    )

    result = run_orchestrator(
        "15 apples cost $30. How much do 25 cost?",
        context="All apples have the same price.",
        completion_budget=3000,
        n_workers=2,
    )

    assert result["calls"] == 4

    assert result["n_workers"] == 2

    assert result["planner_fallback"] is False

    assert [
        call["role"] for call in result["trace"]
    ] == [
        "planner",
        "worker_1",
        "worker_2",
        "synthesizer",
    ]

    # Each worker receives its own assigned subtask.
    assert "Calculate unit price" in (
        recorded_calls["worker_1"]["messages"][1]["content"]
    )

    assert "Calculate total cost" in (
        recorded_calls["worker_2"]["messages"][1]["content"]
    )

    # The synthesizer receives all worker findings.
    synthesis_prompt = (
        recorded_calls["synthesizer"]["messages"][1]["content"]
    )

    assert responses["worker_1"] in synthesis_prompt
    assert responses["worker_2"] in synthesis_prompt

    # All agents receive the original document context.
    for call in recorded_calls.values():

        assert "All apples have the same price." in (
            call["messages"][1]["content"]
        )

    assert "Answer: 50" in result["text"]

    # Verify computational costs.
    assert result["prompt_tokens"] == 400
    assert result["completion_tokens"] == 200
    assert result["total_tokens"] == 600

    assert sum(
        call["max_tokens"]
        for call in recorded_calls.values()
    ) == 3000


def test_configurable_worker_count(monkeypatch):

    recorded_calls = []
    lock = Lock()

    def fake_chat(messages, **kwargs):

        role = kwargs["tag"].split("/")[-1]

        with lock:
            recorded_calls.append(kwargs)

        text = (
            '["Task one", "Task two", "Task three"]'
            if role == "planner"
            else "Answer: 42"
        )

        return SimpleNamespace(
            text=text,
            prompt_tokens=20,
            completion_tokens=5,
            seconds=0.1,
            cached=False,
            model="test-model",
        )

    monkeypatch.setattr(
        "agents.common.chat", fake_chat
    )

    result = run_orchestrator(
        "Test question",
        n_workers=3,
        completion_budget=1001,
    )

    assert result["calls"] == 5

    assert result["n_workers"] == 3

    assert len(result["tasks"]) == 3

    assert sum(
        call["max_tokens"] for call in recorded_calls
    ) == 1001

    sample_ids = [
        call["sample_id"] for call in recorded_calls
    ]

    assert len(set(sample_ids)) == 5


def test_parallel_execution(monkeypatch):

    # Both workers must reach the barrier concurrently.
    barrier = Barrier(2)

    def fake_chat(messages, **kwargs):

        role = kwargs["tag"].split("/")[-1]

        if role == "planner":
            text = '["Task one", "Task two"]'

        elif role.startswith("worker_"):
            barrier.wait(timeout=10)
            text = f"{role} completed."

        else:
            text = "Answer: 42"

        return SimpleNamespace(
            text=text,
            prompt_tokens=20,
            completion_tokens=5,
            seconds=0.1,
            cached=False,
            model="test-model",
        )

    monkeypatch.setattr(
        "agents.common.chat", fake_chat
    )

    result = run_orchestrator(
        "Test question",
        n_workers=2,
        max_concurrency=2,
    )

    assert result["calls"] == 4
    assert "Answer: 42" in result["text"]


def test_invalid_configuration():

    with pytest.raises(ValueError):
        run_orchestrator(
            "Test question",
            n_workers=0,
        )

    with pytest.raises(ValueError):
        run_orchestrator(
            "Test question",
            n_workers=3,
            completion_budget=2,
        )

    with pytest.raises(ValueError):
        run_orchestrator(
            "Test question",
            max_concurrency=10,
        )
