"""Tests for the experiment runner, with a fake model (no network, no quota, no dataset download)."""

import json
from types import SimpleNamespace

import pytest

from run_experiment import METHODS, config_label, run_experiment
from tasks.registry import TASK_NAMES, get_task

GSM8K_ITEMS = [
    {"id": "g1", "question": "What is 6 * 7?", "gold": "42"},
    {"id": "g2", "question": "What is 2 + 2?", "gold": "4"},
]
HOTPOT_ITEMS = [
    {"id": "h1", "question": "Who did it?", "gold": "Ann Lee", "context": "[1] Doc\nAnn Lee did it."},
]


@pytest.fixture
def fake_model(monkeypatch):
    """Every model call answers 'Answer: 42' (the planner returns a valid plan)."""
    calls = []

    def fake_chat(messages, **kwargs):
        calls.append({"messages": messages, **kwargs})
        role = kwargs["tag"].split("/")[-1]
        if role == "planner":
            text = '["Task one", "Task two"]'
        elif role.startswith("verifier"):
            text = "Score: 8"
        else:
            text = "work\nAnswer: 42"
        return SimpleNamespace(text=text, prompt_tokens=100, completion_tokens=20,
                               seconds=0.1, cached=False, model="test-model")

    monkeypatch.setattr("baselines.common.chat", fake_chat)
    monkeypatch.setattr("agents.common.chat", fake_chat)
    return calls


@pytest.mark.parametrize("method", METHODS)
def test_every_method_runs_and_saves(fake_model, tmp_path, method):
    summary, path = run_experiment(get_task("gsm8k"), method, items=GSM8K_ITEMS,
                                   out_dir=tmp_path, verbose=False)

    saved = json.loads(path.read_text())
    assert saved["summary"] == json.loads(json.dumps(summary))
    assert len(saved["runs"]) == 2

    # Project rules: date, tokens, calls and wall-clock time in every result.
    for key in ("run_date", "total_tokens", "calls", "wall_clock_seconds", "git_commit"):
        assert key in summary
    assert summary["finished"] is True
    assert summary["accuracy"] == 0.5            # "42" is right for g1, wrong for g2
    assert summary["calls"] == len(fake_model)
    assert summary["total_tokens"] == 120 * len(fake_model)
    assert summary["models"] == ["test-model"]

    run = saved["runs"][0]
    assert run["predicted"] == "42" and run["correct"] is True
    assert run["trace"] and run["text"]


def test_hotpotqa_reports_f1_and_passes_documents(fake_model, tmp_path):
    summary, path = run_experiment(get_task("hotpotqa"), "critic_refiner", items=HOTPOT_ITEMS,
                                   out_dir=tmp_path, verbose=False)
    assert summary["accuracy"] == 0.0
    assert summary["mean_f1"] == 0.0
    # Every agent receives the documents.
    assert len(fake_model) == 3
    assert all("Ann Lee did it." in call["messages"][1]["content"] for call in fake_model)
    run = json.loads(path.read_text())["runs"][0]
    assert run["predicted"] == "42" and run["f1"] == 0.0
    assert run["details"] == {"critic_strictness": "standard"}


def test_repeats_use_distinct_samples(fake_model, tmp_path):
    summary, _ = run_experiment(get_task("gsm8k"), "cot", items=GSM8K_ITEMS[:1], repeats=3,
                                temperature=0.7, out_dir=tmp_path, verbose=False)
    assert summary["runs"] == 3
    assert len({call["sample_id"] for call in fake_model}) == 3
    assert all(call["temperature"] == 0.7 for call in fake_model)


def test_default_temperatures(fake_model, tmp_path):
    run_experiment(get_task("gsm8k"), "self_consistency", items=GSM8K_ITEMS[:1],
                   options={"k": 2}, out_dir=tmp_path, verbose=False)
    assert {call["temperature"] for call in fake_model} == {0.7}


def test_method_options_reach_the_method(fake_model, tmp_path):
    summary, path = run_experiment(get_task("gsm8k"), "debate", items=GSM8K_ITEMS[:1],
                                   options={"rounds": 2}, budget=1400, out_dir=tmp_path, verbose=False)
    assert summary["config"] == {"rounds": 2}
    assert summary["calls"] == 7                  # 2 solvers + 2 rounds x 2 debaters + judge
    assert "debate-r2-b1400" in path.name


def test_config_label():
    assert config_label("cot", {}, 3000) == "cot-b3000"
    options = {"k": 5, "verifier_share": 0.25, "rounds": 1, "workers": 2, "concurrency": 2, "strictness": "strict"}
    assert config_label("best_of_n", options, 3000) == "best_of_n-k5-v0.25-b3000"
    assert config_label("critic_refiner", options, 900) == "critic_refiner-strict-b900"


def test_invalid_arguments(tmp_path):
    with pytest.raises(ValueError):
        run_experiment(get_task("gsm8k"), "magic", items=GSM8K_ITEMS, out_dir=tmp_path)
    with pytest.raises(ValueError):
        run_experiment(get_task("gsm8k"), "cot", n=301, out_dir=tmp_path)
    with pytest.raises(ValueError):
        get_task("unknown")


def test_task_pool_sizes():
    assert [get_task(name).pool_size for name in TASK_NAMES] == [300, 300, 150]
    assert get_task("math", min_level=5).pool_size == 134


def test_regrade_updates_saved_results(fake_model, tmp_path):
    from scripts.regrade import regrade

    summary, path = run_experiment(get_task("gsm8k"), "cot", items=GSM8K_ITEMS, out_dir=tmp_path, verbose=False)
    assert summary["accuracy"] == 0.5

    # Pretend the second item's gold was graded wrongly: a re-grade fixes it without model calls.
    data = json.loads(path.read_text())
    data["runs"][1]["gold"] = "42"
    path.write_text(json.dumps(data))
    calls_before = len(fake_model)

    changed = regrade(path)

    assert changed == [("g2", 0, False, True)]
    assert len(fake_model) == calls_before
    saved = json.loads(path.read_text())["summary"]
    assert saved["accuracy"] == 1.0
    assert saved["regrades"][0]["changed"] == [{"id": "g2", "repeat": 0, "was": False, "now": True}]


def test_cut_off_calls_are_counted(monkeypatch, tmp_path):
    def fake_chat(messages, **kwargs):
        role = kwargs["tag"].split("/")[-1]
        cut = role in ("critic", "sample_2")
        return SimpleNamespace(text="" if cut else "Answer: 42", prompt_tokens=10, completion_tokens=5,
                               seconds=0.1, cached=False, model="m", finish_reason="length" if cut else "stop")

    monkeypatch.setattr("baselines.common.chat", fake_chat)
    monkeypatch.setattr("agents.common.chat", fake_chat)

    summary, path = run_experiment(get_task("gsm8k"), "critic_refiner", items=GSM8K_ITEMS,
                                   out_dir=tmp_path, verbose=False)
    assert summary["cut_off_calls"] == 2 and summary["runs_with_cut_off_calls"] == 2
    trace = json.loads(path.read_text())["runs"][0]["trace"]
    assert [call["finish_reason"] for call in trace] == ["stop", "length", "stop"]

    summary, _ = run_experiment(get_task("gsm8k"), "self_consistency", items=GSM8K_ITEMS[:1],
                                options={"k": 3}, out_dir=tmp_path, verbose=False)
    assert summary["cut_off_calls"] == 1


def test_results_record_the_item_set(fake_model, tmp_path):
    items = [{"id": "m1", "question": "1+1?", "gold": "2"}]
    summary, _ = run_experiment(get_task("math", min_level=5), "cot", items=items, out_dir=tmp_path, verbose=False)
    assert summary["task_options"] == {"min_level": 5}
    summary, _ = run_experiment(get_task("gsm8k"), "cot", items=GSM8K_ITEMS[:1], out_dir=tmp_path, verbose=False)
    assert summary["task_options"] == {}



@pytest.mark.parametrize(
    "method, role",
    [
        ("debate", "solver_2"),
        ("critic_refiner", "critic"),
        ("orchestrator", "worker_2"),
    ],
)
def test_role_models_reach_method(
    fake_model, tmp_path, method, role
):
    overrides = {role: "alternative-model"}

    summary, path = run_experiment(
        get_task("gsm8k"),
        method,
        items=GSM8K_ITEMS[:1],
        model="base-model",
        options={"role_models": overrides},
        out_dir=tmp_path,
        verbose=False,
    )

    recorded = {
        call["tag"].split("/")[-1]: call["model"]
        for call in fake_model
    }

    assert recorded[role] == "alternative-model"

    if method == "debate":
        assert (
            recorded["debater_2_round_1"]
            == "alternative-model"
        )

    assert summary["config"]["role_models"] == overrides

    saved = json.loads(path.read_text())

    assert (
        saved["summary"]["config"]["role_models"]
        == overrides
    )

    assert "mixed-" in path.name

def test_resume_interrupted_experiment(
    fake_model, monkeypatch, tmp_path
):
    import run_experiment as runner

    original = runner.run_method
    attempts = 0

    def interrupted(*args, **kwargs):
        nonlocal attempts
        attempts += 1

        if attempts == 2:
            raise RuntimeError("Simulated API interruption")

        return original(*args, **kwargs)

    monkeypatch.setattr(
        runner, "run_method", interrupted
    )

    settings = {
        "items": GSM8K_ITEMS,
        "temperature": 0.7,
        "out_dir": tmp_path,
        "verbose": False,
        "sample_namespace": "resume-test",
    }

    with pytest.raises(
        RuntimeError, match="Simulated API interruption"
    ):
        runner.run_experiment(
            get_task("gsm8k"), "cot", **settings
        )

    path = next(tmp_path.glob("*.json"))
    partial = json.loads(path.read_text())

    assert partial["summary"]["finished"] is False
    assert len(partial["runs"]) == 1
    assert len(fake_model) == 1

    monkeypatch.setattr(
        runner, "run_method", original
    )

    summary, resumed_path = runner.run_experiment(
        get_task("gsm8k"),
        "cot",
        resume_path=path,
        **settings,
    )

    assert resumed_path == path
    assert summary["finished"] is True
    assert summary["runs"] == 2
    assert len(fake_model) == 2

    final = json.loads(path.read_text())

    assert final["runs"][0] == partial["runs"][0]

def test_resume_rejects_changed_configuration(
    fake_model, tmp_path
):
    settings = {
        "items": GSM8K_ITEMS,
        "out_dir": tmp_path,
        "verbose": False,
    }

    _, path = run_experiment(
        get_task("gsm8k"),
        "cot",
        budget=3000,
        **settings,
    )

    original_content = path.read_text()
    calls_before = len(fake_model)

    with pytest.raises(
        ValueError,
        match="Resume configuration mismatch",
    ):
        run_experiment(
            get_task("gsm8k"),
            "cot",
            budget=4000,
            resume_path=path,
            **settings,
        )

    assert len(fake_model) == calls_before
    assert path.read_text() == original_content

def test_resume_finished_experiment(
    fake_model, tmp_path
):
    settings = {
        "items": GSM8K_ITEMS,
        "out_dir": tmp_path,
        "verbose": False,
    }

    first, path = run_experiment(
        get_task("gsm8k"),
        "cot",
        **settings,
    )

    calls_before = len(fake_model)

    second, resumed_path = run_experiment(
        get_task("gsm8k"),
        "cot",
        resume_path=path,
        **settings,
    )

    assert resumed_path == path
    assert first == second
    assert len(fake_model) == calls_before