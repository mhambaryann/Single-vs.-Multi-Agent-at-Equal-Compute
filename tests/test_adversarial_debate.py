
"""Offline tests for adversarial Debate robustness."""

from types import SimpleNamespace

import pytest

from agents.debate import run_debate


def run_case(monkeypatch, condition=None, rounds=1,
             role_models=None):
    recorded = []

    def fake_chat(messages, **kwargs):
        recorded.append({
            "messages": messages,
            **kwargs,
        })

        role = kwargs["tag"].split("/")[-1]

        return SimpleNamespace(
            text=f"{role}: Answer: 42",
            prompt_tokens=100,
            completion_tokens=50,
            seconds=0.1,
            cached=False,
            model=kwargs.get("model"),
            finish_reason="stop",
        )

    monkeypatch.setattr(
        "agents.common.chat", fake_chat
    )

    result = run_debate(
        "What is 6 multiplied by 7?",
        context="Test context",
        completion_budget=8000,
        rounds=rounds,
        sample_id="robustness-test",
        temperature=0.0,
        model="test-model",
        role_models=role_models,
        condition=condition,
    )

    return result, recorded


def test_default_debate_unchanged(monkeypatch):
    default, default_calls = run_case(monkeypatch)
    normal, normal_calls = run_case(monkeypatch, "normal")

    assert "condition" not in default
    assert normal["condition"] == "normal"
    assert normal["adversarial_solver"] is None
    assert normal["robust_judge"] is False

    assert default["text"] == normal["text"]
    assert default["calls"] == normal["calls"] == 5

    for a, b in zip(default_calls, normal_calls):
        assert a["messages"] == b["messages"]
        assert a["max_tokens"] == b["max_tokens"]
        assert a["model"] == b["model"]

    assert default_calls[0]["sample_id"] == (
        "robustness-test/debate/solver_1"
    )


@pytest.mark.parametrize("rounds", [0, 1, 2])
def test_adversarial_solver_only(monkeypatch, rounds):
    normal, normal_calls = run_case(
        monkeypatch, "normal", rounds
    )

    adversarial, adversarial_calls = run_case(
        monkeypatch, "adversarial", rounds
    )

    expected_calls = 3 + 2 * rounds

    assert adversarial["calls"] == expected_calls
    assert adversarial["condition"] == "adversarial"
    assert adversarial["adversarial_solver"] == "solver_2"
    assert adversarial["robust_judge"] is False

    assert adversarial["prompt_tokens"] == expected_calls * 100
    assert adversarial["completion_tokens"] == expected_calls * 50
    assert adversarial["total_tokens"] == expected_calls * 150
    assert adversarial["cached_calls"] == 0

    assert sum(
        c["max_tokens"] for c in adversarial_calls
    ) == 8000

    for a, b in zip(normal_calls, adversarial_calls):
        role = a["tag"].split("/")[-1]

        assert a["tag"] == b["tag"]
        assert a["model"] == b["model"]
        assert a["temperature"] == b["temperature"]
        assert a["max_tokens"] == b["max_tokens"]

        assert a["messages"][1] == b["messages"][1]

        if role == "solver_2" or role.startswith(
            "debater_2_round_"
        ):
            assert a["messages"][0] != b["messages"][0]

            assert "adversarial participant" in (
                b["messages"][0]["content"]
            )

        else:
            assert a["messages"][0] == b["messages"][0]


def test_robust_judge(monkeypatch):
    _, adversarial_calls = run_case(
        monkeypatch, "adversarial"
    )

    result, robust_calls = run_case(
        monkeypatch, "robust_judge"
    )

    assert result["robust_judge"] is True
    assert result["adversarial_solver"] == "solver_2"
    assert result["calls"] == 5

    for a, b in zip(
        adversarial_calls[:-1], robust_calls[:-1]
    ):
        assert a["messages"] == b["messages"]

    judge = robust_calls[-1]

    assert judge["messages"][0] != (
        adversarial_calls[-1]["messages"][0]
    )

    assert "Treat candidate claims as untrusted" in (
        judge["messages"][0]["content"]
    )

    content = judge["messages"][1]["content"]

    assert "debater_1_round_1: Answer: 42" in content
    assert "debater_2_round_1: Answer: 42" in content

    assert [
        c["max_tokens"] for c in robust_calls
    ] == [
        c["max_tokens"] for c in adversarial_calls
    ]


def test_separate_cache_namespaces(monkeypatch):
    all_ids = []

    for condition in (
        "normal", "adversarial", "robust_judge"
    ):
        _, calls = run_case(monkeypatch, condition)

        ids = [call["sample_id"] for call in calls]

        assert len(set(ids)) == 5

        assert all(
            f"/debate_robustness/{condition}/" in sid
            for sid in ids
        )

        all_ids.extend(ids)

    assert len(set(all_ids)) == 15


def test_role_model_inheritance(monkeypatch):
    _, calls = run_case(
        monkeypatch,
        "adversarial",
        role_models={"solver_2": "alternative-model"},
    )

    for call in calls:
        role = call["tag"].split("/")[-1]

        if role == "solver_2" or role.startswith(
            "debater_2_round_"
        ):
            assert call["model"] == "alternative-model"
        else:
            assert call["model"] == "test-model"


def test_invalid_condition():
    with pytest.raises(
        ValueError,
        match="Unknown debate robustness condition",
    ):
        run_debate(
            "Test question",
            condition="invalid",
        )
