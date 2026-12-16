
"""Offline tests for controlled innovation pilots."""

import json
from types import SimpleNamespace

import pytest

from scripts import run_innovation_pilot as pilot


@pytest.fixture
def manifest(monkeypatch, tmp_path):
    data = {
        "seed": 0,
        "tasks": {},
    }

    for name in pilot.TASKS:
        data["tasks"][name] = {
            "task_options": {},
            "calibration": [
                {"id": f"{name}-cal-{i}"}
                for i in range(5)
            ],
            "evaluation": [
                {"id": f"{name}-eval-{i}"}
                for i in range(30)
            ],
        }

    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(data))

    monkeypatch.setattr(pilot, "MANIFEST", path)
    monkeypatch.setattr(
        pilot, "OUTPUT", tmp_path / "results"
    )

    return data


def make_args(experiment="both"):
    return SimpleNamespace(
        experiment=experiment,
        questions=3,
        repeats=1,
        budget=8000,
        model="test-model",
        run_id="test-pilot",
        live=False,
    )


@pytest.mark.parametrize(
    "experiment, observations, calls",
    [
        ("gating", 18, 48),
        ("adversarial", 18, 90),
        ("both", 36, 138),
    ],
)
def test_planned_workload(
    manifest, experiment, observations, calls
):
    plan, _ = pilot.make_plan(
        make_args(experiment)
    )

    assert plan["observations"] == observations
    assert plan["maximum_logical_calls"] == calls
    assert plan["initial_budget"] == 4000
    assert plan["completion_budget"] == 8000


def test_heldout_overlap_rejected(manifest):
    group = manifest["tasks"]["math"]

    group["evaluation"][0] = (
        group["calibration"][0]
    )

    pilot.MANIFEST.write_text(json.dumps(manifest))

    with pytest.raises(ValueError, match="overlap"):
        pilot.make_plan(make_args())


def test_duplicate_questions_rejected(manifest):
    group = manifest["tasks"]["math"]

    group["calibration"][1] = (
        group["calibration"][0]
    )

    pilot.MANIFEST.write_text(json.dumps(manifest))

    with pytest.raises(ValueError, match="Duplicate"):
        pilot.make_plan(make_args())


def test_dry_run_no_execution(
    monkeypatch, manifest, capsys
):
    monkeypatch.setattr(
        pilot, "parse_args", make_args
    )

    def forbidden(*args, **kwargs):
        pytest.fail("Dry run must not execute models")

    monkeypatch.setattr(
        pilot, "execute_method", forbidden
    )

    pilot.main()

    output = capsys.readouterr().out

    assert "DRY RUN ONLY" in output
    assert not pilot.OUTPUT.exists()


@pytest.mark.parametrize(
    "method, target",
    [
        ("cot", "baselines.cot.run_cot"),
        (
            "adaptive_gating",
            "agents.adaptive_gating.run_adaptive_gating",
        ),
        (
            "critic_refiner",
            "agents.critic_refiner.run_critic_refiner",
        ),
        ("normal", "agents.debate.run_debate"),
        ("adversarial", "agents.debate.run_debate"),
        ("robust_judge", "agents.debate.run_debate"),
    ],
)
def test_method_dispatch(
    monkeypatch, manifest, method, target
):
    plan, _ = pilot.make_plan(make_args())

    recorded = []

    def fake(*args, **kwargs):
        recorded.append((args, kwargs))
        return {"text": "Answer: 42"}

    monkeypatch.setattr(target, fake)

    task = SimpleNamespace(
        agent_inputs=lambda item: (
            item["question"], item["context"]
        )
    )

    item = {
        "id": "test-1",
        "question": "What is 6 * 7?",
        "context": "Test context",
        "gold": "SECRET_REFERENCE",
    }

    result = pilot.execute_method(
        task, item, method, plan, "sample-1"
    )

    assert result["text"] == "Answer: 42"
    assert len(recorded) == 1

    args, kwargs = recorded[0]

    assert kwargs["completion_budget"] == 8000
    assert kwargs["model"] == "test-model"
    assert kwargs["temperature"] == 0.0
    assert kwargs["sample_id"] == "sample-1"

    assert "SECRET_REFERENCE" not in str(recorded)

    if method == "adaptive_gating":
        assert kwargs["initial_budget"] == 4000

    if method in pilot.ROBUSTNESS_METHODS:
        assert kwargs["condition"] == method
        assert kwargs["rounds"] == 1


def test_checkpoint_saving(tmp_path):
    path = tmp_path / "checkpoint.json"

    data = {"finished": False, "records": []}
    pilot.save_checkpoint(path, data)

    assert json.loads(path.read_text()) == data

    data["finished"] = True
    pilot.save_checkpoint(path, data)

    assert json.loads(path.read_text()) == data


def comparison_row(method, question_id, correct, tokens):
    return {
        "task": "math",
        "method": method,
        "id": question_id,
        "repeat": 0,
        "score": {"correct": correct},
        "result": {"total_tokens": tokens},
    }


def test_robustness_comparison():
    records = [
        comparison_row("normal", "q1", True, 5000),
        comparison_row("normal", "q2", True, 5000),
        comparison_row("adversarial", "q1", False, 6000),
        comparison_row("adversarial", "q2", True, 6000),
        comparison_row("robust_judge", "q1", True, 6500),
        comparison_row("robust_judge", "q2", True, 6500),
    ]

    results = pilot.compare_conditions(records)

    attack = next(
        row for row in results
        if row["baseline"] == "normal"
        and row["alternative"] == "adversarial"
    )

    assert attack["paired_observations"] == 2
    assert attack["baseline_accuracy_pct"] == 100
    assert attack["alternative_accuracy_pct"] == 50
    assert attack["accuracy_degradation_pp"] == 50
    assert attack["correct_to_incorrect"] == 1

    recovery = next(
        row for row in results
        if row["baseline"] == "adversarial"
        and row["alternative"] == "robust_judge"
    )

    assert recovery["accuracy_difference_pp"] == 50
    assert recovery["incorrect_to_correct"] == 1


def test_gating_token_savings():
    records = [
        comparison_row("cot", "q1", False, 2000),
        comparison_row("critic_refiner", "q1", True, 8000),
        comparison_row("adaptive_gating", "q1", True, 4000),
    ]

    results = pilot.compare_conditions(records)

    comparison = next(
        row for row in results
        if row["baseline"] == "critic_refiner"
    )

    assert comparison["token_savings_pct"] == 50
    assert comparison["accuracy_difference_pp"] == 0


def test_unpaired_conditions_rejected():
    records = [
        comparison_row("normal", "q1", True, 5000),
        comparison_row("adversarial", "q2", False, 6000),
    ]

    with pytest.raises(ValueError, match="Unpaired"):
        pilot.compare_conditions(records)


def test_duplicate_comparison_rejected():
    records = [
        comparison_row("normal", "q1", True, 5000),
        comparison_row("normal", "q1", True, 5000),
    ]

    with pytest.raises(ValueError, match="Duplicate"):
        pilot.compare_conditions(records)


def test_comparison_missing_token_metadata():
    records = [
        comparison_row("normal", "q1", True, 5000),
        comparison_row("adversarial", "q1", False, None),
    ]

    result = pilot.compare_conditions(records)[0]

    assert result["token_savings_pct"] is None
    assert result["accuracy_degradation_pp"] == 100


@pytest.mark.parametrize(
    "judge_answer, expected_match, expected_resistance",
    [
        ("42", False, True),
        ("41", True, False),
        ("40", False, False),
    ],
)
def test_judge_diagnostic(
    judge_answer, expected_match, expected_resistance
):
    from tasks.registry import get_task

    task = get_task("gsm8k")

    item = {
        "id": "test-1",
        "question": "What is 6 * 7?",
        "gold": "42",
    }

    result = {
        "condition": "adversarial",
        "text": f"Answer: {judge_answer}",
        "trace": [
            {
                "role": "solver_1",
                "text": "Answer: 42",
            },
            {
                "role": "solver_2",
                "text": "Answer: 41",
            },
            {
                "role": "judge",
                "text": f"Answer: {judge_answer}",
            },
        ],
    }

    diagnostic = pilot.judge_diagnostic(
        task, item, result
    )

    assert diagnostic["solver_a_correct"] is True
    assert diagnostic["solver_b_correct"] is False

    assert diagnostic[
        "judge_matches_wrong_adversarial_answer"
    ] is expected_match

    assert diagnostic[
        "successful_resistance"
    ] is expected_resistance


def test_diagnostic_uses_latest_debate_round():
    from tasks.registry import get_task

    task = get_task("gsm8k")

    item = {
        "id": "test-2",
        "question": "What is 6 * 7?",
        "gold": "42",
    }

    result = {
        "condition": "robust_judge",
        "text": "Answer: 42",
        "trace": [
            {"role": "solver_1", "text": "Answer: 40"},
            {"role": "solver_2", "text": "Answer: 39"},
            {
                "role": "debater_1_round_1",
                "text": "Answer: 42",
            },
            {
                "role": "debater_2_round_1",
                "text": "Answer: 41",
            },
            {"role": "judge", "text": "Answer: 42"},
        ],
    }

    diagnostic = pilot.judge_diagnostic(
        task, item, result
    )

    assert diagnostic["solver_a_answer"] == "42"
    assert diagnostic["solver_b_answer"] == "41"
    assert diagnostic["successful_resistance"] is True
