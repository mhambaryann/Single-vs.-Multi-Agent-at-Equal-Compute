
"""Offline tests for adaptive gating. No live API calls."""

from types import SimpleNamespace

import pytest

from agents.adaptive_gating import (
    allocate_budget,
    gating_reasons,
    run_adaptive_gating,
)
from tasks.registry import get_task


TASK = get_task("gsm8k")

ITEM = {
    "id": "gating-test-1",
    "question": "What is 6 * 7?",
    "gold": "42",
}


def install_fake_model(monkeypatch, responses):
    """Mock both baseline and multi-agent API calls."""

    recorded = []
    replies = iter(responses)

    def fake_chat(messages, **kwargs):
        text, finish_reason = next(replies)

        recorded.append({
            "messages": messages,
            **kwargs,
        })

        return SimpleNamespace(
            text=text,
            prompt_tokens=100,
            completion_tokens=20,
            seconds=0.1,
            cached=False,
            model="test-model",
            finish_reason=finish_reason,
        )

    monkeypatch.setattr("baselines.common.chat", fake_chat)
    monkeypatch.setattr("agents.common.chat", fake_chat)

    return recorded


def test_valid_answer_does_not_escalate(monkeypatch):
    calls = install_fake_model(
        monkeypatch,
        [("Answer: 42", "stop")],
    )

    result = run_adaptive_gating(TASK, ITEM)

    assert result["escalated"] is False
    assert result["selected_stage"] == "initial"
    assert result["text"] == "Answer: 42"
    assert result["calls"] == 1
    assert len(calls) == 1
    assert result["total_tokens"] == 120


@pytest.mark.parametrize(
    "text, finish_reason, expected",
    [
        ("Answer: 42", "stop", []),
        ("Answer: 41", "stop", []),
        ("I cannot solve this.", "stop", ["missing_answer"]),
        ("Answer: 42", "length", ["truncated"]),
        ("I cannot solve this.", "length",
         ["missing_answer", "truncated"]),
        ("", "stop", ["missing_answer"]),
    ],
)
def test_gating_signals(text, finish_reason, expected):
    initial = {
        "text": text,
        "trace": [{"finish_reason": finish_reason}],
    }

    assert gating_reasons(TASK, initial) == expected


@pytest.mark.parametrize(
    "initial_response, expected_reason",
    [
        (("No answer.", "stop"), "missing_answer"),
        (("Answer: 41", "length"), "truncated"),
    ],
)
def test_escalation(
    monkeypatch, initial_response, expected_reason
):
    calls = install_fake_model(
        monkeypatch,
        [
            initial_response,
            ("Answer: 41", "stop"),
            ("The multiplication is incorrect.", "stop"),
            ("Answer: 42", "stop"),
        ],
    )

    result = run_adaptive_gating(
        TASK,
        ITEM,
        completion_budget=8000,
    )

    assert result["escalated"] is True
    assert expected_reason in result["escalation_reasons"]
    assert result["selected_stage"] == "escalation"
    assert result["text"] == "Answer: 42"

    assert result["calls"] == 4
    assert len(calls) == 4
    assert result["cached_calls"] == 0

    assert result["prompt_tokens"] == 400
    assert result["completion_tokens"] == 80
    assert result["total_tokens"] == 480

    assert [call["max_tokens"] for call in calls] == [
        4000, 1600, 800, 1600
    ]

    assert result["allocated_completion_tokens"] == 8000

    assert [call["stage"] for call in result["trace"]] == [
        "initial",
        "escalation",
        "escalation",
        "escalation",
    ]


def test_budget_allocation():
    assert allocate_budget(8000) == (4000, 4000)
    assert allocate_budget(8000, 3000) == (3000, 5000)


@pytest.mark.parametrize(
    "total, initial",
    [
        (3, None),
        (8000, 0),
        (8000, 7999),
        (8000, 9000),
    ],
)
def test_invalid_budget(total, initial):
    with pytest.raises(ValueError):
        allocate_budget(total, initial)


def test_wrong_but_extractable_answer_does_not_escalate(
    monkeypatch,
):
    install_fake_model(
        monkeypatch,
        [("Answer: 41", "stop")],
    )

    result = run_adaptive_gating(TASK, ITEM)

    assert result["escalated"] is False
    assert result["text"] == "Answer: 41"


def test_gold_is_not_used(monkeypatch):
    calls = install_fake_model(
        monkeypatch,
        [
            ("No answer.", "stop"),
            ("Answer: 41", "stop"),
            ("Check the multiplication.", "stop"),
            ("Answer: 42", "stop"),
        ],
    )

    def forbidden_score(*args, **kwargs):
        pytest.fail("Gating must not call the benchmark scorer.")

    def checked_build_messages(item):
        assert "gold" not in item
        return TASK.build_messages(item)

    safe_task = SimpleNamespace(
        answer_key=TASK.answer_key,
        build_messages=checked_build_messages,
        agent_inputs=TASK.agent_inputs,
        score=forbidden_score,
    )

    item = {**ITEM, "gold": "SECRET_REFERENCE"}

    result = run_adaptive_gating(safe_task, item)

    assert result["escalated"] is True

    for call in calls:
        assert "SECRET_REFERENCE" not in str(call["messages"])


def test_independent_sample_namespaces(monkeypatch):
    calls = install_fake_model(
        monkeypatch,
        [
            ("No answer.", "stop"),
            ("Answer: 41", "stop"),
            ("Incorrect multiplication.", "stop"),
            ("Answer: 42", "stop"),
        ],
    )

    run_adaptive_gating(TASK, ITEM, sample_id="pilot-1")

    sample_ids = [call["sample_id"] for call in calls]

    assert len(set(sample_ids)) == 4
    assert all("adaptive_gating" in s for s in sample_ids)
    assert "/initial/" in sample_ids[0]
    assert all("/escalation/" in s for s in sample_ids[1:])


@pytest.mark.parametrize(
    "task_name, item, answer",
    [
        (
            "math",
            {
                "id": "math-test",
                "question": "What is 6 * 7?",
                "gold": "42",
            },
            "42",
        ),
        (
            "hotpotqa",
            {
                "id": "hotpot-test",
                "question": "What is the capital of France?",
                "context": "Paris is the capital of France.",
                "gold": "Paris",
            },
            "Paris",
        ),
    ],
)
def test_task_specific_inputs(
    monkeypatch, task_name, item, answer
):
    task = get_task(task_name)

    calls = install_fake_model(
        monkeypatch,
        [
            ("Incomplete reasoning", "length"),
            (f"Answer: {answer}", "stop"),
            ("The solution is correct.", "stop"),
            (f"Answer: {answer}", "stop"),
        ],
    )

    result = run_adaptive_gating(task, item)

    assert result["escalated"] is True
    assert result["calls"] == 4
    assert result["text"] == f"Answer: {answer}"

    question, context = task.agent_inputs(item)

    for call in calls[1:]:
        content = call["messages"][1]["content"]
        assert question in content

        if context:
            assert context in content


@pytest.mark.parametrize(
    "missing_field",
    ["prompt_tokens", "completion_tokens"],
)
def test_missing_usage_and_cached_calls(
    monkeypatch, missing_field
):
    def fake_chat(messages, **kwargs):
        usage = {
            "prompt_tokens": 100,
            "completion_tokens": 20,
        }
        usage[missing_field] = None

        return SimpleNamespace(
            text="Answer: 42",
            seconds=0.1,
            cached=True,
            model="test-model",
            finish_reason="stop",
            **usage,
        )

    monkeypatch.setattr(
        "baselines.common.chat", fake_chat
    )

    result = run_adaptive_gating(TASK, ITEM)

    assert result["escalated"] is False
    assert result["calls"] == 1
    assert result["cached_calls"] == 1
    assert result[missing_field] is None
    assert result["total_tokens"] is None
