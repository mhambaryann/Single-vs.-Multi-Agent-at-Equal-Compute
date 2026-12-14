"""Tests for the HotpotQA prompt, answer extraction and EM/F1 metrics (no network, no model)."""

import pytest

from tasks.hotpot_task import (
    agent_inputs,
    answer_key,
    build_messages,
    exact_match,
    extract_answer,
    f1,
    format_context,
    normalize_answer,
    score,
)

RAW_CONTEXT = {
    "title": ["Ed Wood", "Scott Derrickson"],
    "sentences": [
        ["Ed Wood was an American filmmaker.", " He made low-budget films."],
        ["Scott Derrickson is an American director."],
    ],
}

ITEM = {
    "id": "hotpotqa-x",
    "question": "Were Scott Derrickson and Ed Wood of the same nationality?",
    "gold": "yes",
    "context": format_context(RAW_CONTEXT),
}


def test_format_context():
    text = format_context(RAW_CONTEXT)
    assert text == (
        "[1] Ed Wood\nEd Wood was an American filmmaker. He made low-budget films.\n\n"
        "[2] Scott Derrickson\nScott Derrickson is an American director."
    )


def test_prompts_contain_documents_and_question():
    user = build_messages(ITEM)[1]["content"]
    assert "Scott Derrickson is an American director." in user
    assert ITEM["question"] in user

    question, context = agent_inputs(ITEM)
    assert question.startswith(ITEM["question"])
    assert "Answer: <short answer>" in question
    assert context == ITEM["context"]


@pytest.mark.parametrize("text, expected", [
    ("Both are American.\nAnswer: yes", "yes"),
    ("...\n**Answer:** \"The Beatles\".", "The Beatles"),
    ("Answer: 1990\nAnswer: 1991", "1991"),
    ("<think>Answer: no</think>Answer: yes", "yes"),
])
def test_extract_answer(text, expected):
    assert extract_answer(text) == expected


@pytest.mark.parametrize("text", [None, "", "I could not find it."])
def test_extract_answer_none(text):
    assert extract_answer(text) is None


def test_normalize_answer():
    assert normalize_answer("The  Beatles!") == "beatles"
    assert normalize_answer("an Apple, a day") == "apple day"


def test_exact_match_and_f1():
    assert exact_match("the Beatles", "Beatles")
    assert not exact_match("Beatles band", "Beatles")
    assert f1("Beatles", "Beatles") == 1.0
    assert f1("the Beatles band", "Beatles") == pytest.approx(2 * 0.5 * 1.0 / 1.5)
    assert f1("Paris", "London") == 0.0


def test_f1_yes_no_gets_no_partial_credit():
    assert f1("yes", "no") == 0.0
    assert f1("yes it is", "yes") == 0.0     # official rule: gold is yes/no, prediction differs
    assert f1("no", "no") == 1.0


def test_score():
    assert score(ITEM, "Answer: Yes.") == {"predicted": "Yes", "correct": True, "f1": 1.0}
    assert score(ITEM, "no answer line") == {"predicted": None, "correct": False, "f1": 0.0}


def test_answer_key():
    assert answer_key("Answer: The Beatles") == answer_key("Answer: beatles") == "beatles"
    assert answer_key("Answer: the") is None   # nothing left after normalization
    assert answer_key("nothing") is None
