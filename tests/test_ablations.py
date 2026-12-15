
"""Tests for multi-agent ablation configurations."""

from types import SimpleNamespace
from threading import Lock

import pytest

from agents.critic_refiner import run_critic_refiner
from agents.debate import run_debate
from agents.orchestrator import run_orchestrator


def make_response(text, model="test-model"):

    return SimpleNamespace(
        text=text,
        prompt_tokens=20,
        completion_tokens=10,
        seconds=0.1,
        cached=False,
        model=model,
    )


def test_critic_strictness(monkeypatch):

    critic_prompts = []
    budgets = []

    def fake_chat(messages, **kwargs):

        role = kwargs["tag"].split("/")[-1]

        if role == "critic":
            critic_prompts.append(
                messages[0]["content"]
            )

        budgets.append(kwargs["max_tokens"])

        return make_response("Answer: 42")

    monkeypatch.setattr(
        "agents.common.chat", fake_chat
    )

    for strictness in ("lenient", "standard", "strict"):

        result = run_critic_refiner(
            "Test question",
            critic_strictness=strictness,
            completion_budget=3000,
        )

        assert result["critic_strictness"] == strictness
        assert result["calls"] == 3

    assert len(set(critic_prompts)) == 3

    assert "major errors" in critic_prompts[0]

    assert "every calculation" in critic_prompts[2]

    # All strictness levels use the same token budget.
    assert budgets == [1200, 600, 1200] * 3


def test_invalid_critic_strictness():

    with pytest.raises(ValueError):

        run_critic_refiner(
            "Test question",
            critic_strictness="invalid",
        )


@pytest.mark.parametrize(
    "method, changed_role",
    [
        (run_critic_refiner, "critic"),
        (run_debate, "judge"),
        (run_orchestrator, "worker_2"),
    ],
)
def test_mixed_models(
    monkeypatch, method, changed_role
):

    recorded_models = {}
    lock = Lock()

    def fake_chat(messages, **kwargs):

        role = kwargs["tag"].split("/")[-1]

        with lock:
            recorded_models[role] = kwargs["model"]

        text = (
            '["First task", "Second task"]'
            if role == "planner"
            else "Answer: 42"
        )

        return make_response(
            text,
            model=kwargs["model"],
        )

    monkeypatch.setattr(
        "agents.common.chat", fake_chat
    )

    result = method(
        "Test question",
        model="base-model",
        role_models={
            changed_role: "alternative-model"
        },
    )

    assert (
        recorded_models[changed_role]
        == "alternative-model"
    )

    for role, model in recorded_models.items():

        if role != changed_role:
            assert model == "base-model"

    for call in result["trace"]:

        assert (
            call["model"]
            == recorded_models[call["role"]]
        )



def test_debate_models_persist_across_rounds(monkeypatch):
    """Each debater should retain its solver's assigned model."""

    recorded_models = {}

    def fake_chat(messages, **kwargs):

        role = kwargs["tag"].split("/")[-1]
        recorded_models[role] = kwargs["model"]

        return make_response(
            "Answer: 42",
            model=kwargs["model"],
        )

    monkeypatch.setattr(
        "agents.common.chat", fake_chat
    )

    result = run_debate(
        "Test question",
        rounds=2,
        completion_budget=3000,
        model="base-model",
        role_models={
            "solver_1": "model-a",
            "solver_2": "model-b",
            "debater_2_round_2": "model-c",
        },
    )

    assert recorded_models == {
        "solver_1": "model-a",
        "solver_2": "model-b",
        "debater_1_round_1": "model-a",
        "debater_2_round_1": "model-b",
        "debater_1_round_2": "model-a",
        "debater_2_round_2": "model-c",
        "judge": "base-model",
    }

    assert result["calls"] == 7

    for call in result["trace"]:
        assert call["model"] == recorded_models[call["role"]]
