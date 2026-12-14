"""Tests for the single-agent baselines, with a fake model (no network, no quota)."""

from types import SimpleNamespace

import pytest

from baselines.best_of_n import parse_score, run_best_of_n, split_budget
from baselines.cot import run_cot
from baselines.self_consistency import majority_vote, run_self_consistency
from tasks.registry import get_task

GSM8K = get_task("gsm8k")
HOTPOT = get_task("hotpotqa")
ITEM = {"id": "gsm8k-test-1", "question": "What is 6 * 7?", "gold": "42"}


def fake_model(monkeypatch, reply):
    """Replace llm.chat inside the baselines. reply(messages, kwargs, call_index) -> text."""
    calls = []

    def fake_chat(messages, **kwargs):
        calls.append({"messages": messages, **kwargs})
        return SimpleNamespace(
            text=reply(messages, kwargs, len(calls) - 1),
            prompt_tokens=100,
            completion_tokens=20,
            seconds=0.1,
            cached=False,
            model=kwargs.get("model") or "test-model",
        )

    monkeypatch.setattr("baselines.common.chat", fake_chat)
    return calls


# ---------------------------------------------------------------- chain of thought

def test_cot_is_one_call_with_the_task_prompt(monkeypatch):
    calls = fake_model(monkeypatch, lambda m, k, i: "6 * 7 = 42\nAnswer: 42")

    result = run_cot(GSM8K, ITEM, completion_budget=2048)

    assert result["method"] == "cot"
    assert result["calls"] == 1
    assert len(calls) == 1
    assert calls[0]["max_tokens"] == 2048
    assert calls[0]["temperature"] == 0.0
    assert calls[0]["messages"][1]["content"] == ITEM["question"]
    assert "Answer: <number>" in calls[0]["messages"][0]["content"]
    assert result["total_tokens"] == 120
    assert GSM8K.score(ITEM, result["text"])["correct"]


# ---------------------------------------------------------------- self-consistency

def test_majority_vote():
    assert majority_vote(["5", "7", "7", None]) == ("7", {"7": 2, "5": 1})
    assert majority_vote(["5", "7"])[0] == "5"          # tie: first answer wins
    assert majority_vote([None, None])[0] is None


def test_self_consistency_votes(monkeypatch):
    answers = ["41", "42", "42.0", "no idea", "42"]
    calls = fake_model(monkeypatch, lambda m, k, i: f"work\nAnswer: {answers[i]}" if i != 3 else "no idea")

    result = run_self_consistency(GSM8K, ITEM, n=5, completion_budget=3000, temperature=0.7)

    assert result["calls"] == 5
    assert [call["max_tokens"] for call in calls] == [600] * 5
    assert all(call["temperature"] == 0.7 for call in calls)
    assert len({call["sample_id"] for call in calls}) == 5          # independent cached samples
    assert result["sample_answers"] == ["41", "42", "42", None, "42"]  # 42.0 counts as 42
    assert result["votes"] == {"42": 3, "41": 1}
    assert result["agreement"] == 0.6
    assert GSM8K.score(ITEM, result["text"])["correct"]
    assert result["total_tokens"] == 5 * 120


def test_self_consistency_without_answers(monkeypatch):
    fake_model(monkeypatch, lambda m, k, i: "I give up")
    result = run_self_consistency(GSM8K, ITEM, n=3)
    assert result["votes"] == {}
    assert result["agreement"] == 0.0
    assert GSM8K.score(ITEM, result["text"])["predicted"] is None


def test_self_consistency_invalid():
    with pytest.raises(ValueError):
        run_self_consistency(GSM8K, ITEM, n=0)
    with pytest.raises(ValueError):
        run_self_consistency(GSM8K, ITEM, n=5, completion_budget=4)


# ---------------------------------------------------------------- best-of-N

@pytest.mark.parametrize("text, expected", [
    ("Looks right.\nScore: 9", 9.0),
    ("**Score:** 7", 7.0),
    ("Score: 3\nOn reflection...\nScore: 8", 8.0),
    ("Score: 15", 10.0),
    ("<think>Score: 1</think>Score: 6", 6.0),
    ("no score here", None),
    (None, None),
])
def test_parse_score(text, expected):
    assert parse_score(text) == expected


def test_split_budget():
    per_sample, per_verifier = split_budget(3000, 5, 0.25)
    assert (per_sample, per_verifier) == (450, 150)
    assert 5 * per_sample + 5 * per_verifier <= 3000
    with pytest.raises(ValueError):
        split_budget(3000, 5, 1.5)
    with pytest.raises(ValueError):
        split_budget(5, 5, 0.25)


def verifier_or_sample(sample_texts, scores):
    """Fake replies: samples first, then one verifier reply per answered sample."""
    verifier_replies = iter(scores)

    def reply(messages, kwargs, index):
        if kwargs["tag"].endswith(tuple(f"sample_{i}" for i in range(1, 10))):
            return sample_texts[int(kwargs["tag"].rsplit("_", 1)[1]) - 1]
        return next(verifier_replies)

    return reply


def test_best_of_n_picks_highest_verifier_score(monkeypatch):
    samples = ["Answer: 42", "Answer: 41", "no answer", "Answer: 41"]
    calls = fake_model(monkeypatch, verifier_or_sample(samples, ["Score: 9", "Score: 4", "Score: 5"]))

    result = run_best_of_n(GSM8K, ITEM, n=4, completion_budget=2000, verifier_share=0.25)

    # 4 samples + 3 verifier calls (the sample without an answer is not verified).
    assert result["calls"] == 7
    roles = [call["tag"].split("/")[-1] for call in calls]
    assert roles == ["sample_1", "sample_2", "sample_3", "sample_4", "verifier_1", "verifier_2", "verifier_4"]
    assert result["verifier_scores"] == [9.0, 4.0, None, 5.0]
    assert result["chosen_index"] == 0
    assert GSM8K.score(ITEM, result["text"])["correct"]

    # Budgets: samples share 75%, verifier calls 25%; the verifier is greedy.
    assert [call["max_tokens"] for call in calls[:4]] == [375] * 4
    assert all(call["max_tokens"] == 125 and call["temperature"] == 0.0 for call in calls[4:])
    assert sum(call["max_tokens"] for call in calls) <= 2000

    # The verifier sees the question and the candidate, never the gold answer.
    verifier_prompt = calls[4]["messages"][1]["content"]
    assert ITEM["question"] in verifier_prompt
    assert "Answer: 42" in verifier_prompt


def test_best_of_n_tie_goes_to_majority_answer(monkeypatch):
    samples = ["Answer: 41", "Answer: 42", "Answer: 42"]
    fake_model(monkeypatch, verifier_or_sample(samples, ["Score: 8", "Score: 8", "Score: 8"]))

    result = run_best_of_n(GSM8K, ITEM, n=3)

    assert result["chosen_index"] == 1
    assert GSM8K.score(ITEM, result["text"])["correct"]


def test_best_of_n_unreadable_scores_count_as_lowest(monkeypatch):
    samples = ["Answer: 42", "Answer: 41"]
    fake_model(monkeypatch, verifier_or_sample(samples, ["cannot decide", "Score: 2"]))

    result = run_best_of_n(GSM8K, ITEM, n=2)

    assert result["verifier_parse_failures"] == 1
    assert result["chosen_index"] == 1


def test_best_of_n_verifier_model_and_documents(monkeypatch):
    item = {"id": "h1", "question": "Who?", "gold": "Ann", "context": "[1] Doc\nAnn did it."}
    calls = fake_model(monkeypatch, verifier_or_sample(["Answer: Ann"], ["Score: 10"]))

    run_best_of_n(HOTPOT, item, n=1, model="base", verifier_model="judge")

    assert calls[0]["model"] == "base"
    assert calls[1]["model"] == "judge"
    assert "Ann did it." in calls[1]["messages"][1]["content"]
