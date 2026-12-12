import pytest

from tasks.math_task import _parse_gold, build_messages, extract_answer, verify


@pytest.mark.parametrize(
    "text, expected",
    [
        ("3 + 4 = 7\nAnswer: 7", "7"),
        ("Answer: 1,234", "1234"),
        ("Answer: $18", "18"),
        ("Answer: $1,234.50", "1234.50"),
        ("Answer: 0.5", "0.5"),
        ("Answer: -12", "-12"),
        ("Answer: 42.", "42"),
        ("answer:  **42**", "42"),
        ("Answer: 5\nWait, I made a mistake.\nAnswer: 6", "6"),
        ("The total is 12 apples, so she has 30 left.", "30"),
        ("So the cost is $1,000.", "1000"),
        ("Answer: unknown, but the total was 9", "9"),
        ("I am not sure.", None),
        ("", None),
        (None, None),
        ("<think>Maybe 99? No, 100.</think>\nAnswer: 100", "100"),
        ("<think>The answer is 77</think>\nThe total is 8.", "8"),
        ("<think>let me compute 5 * 5 = 25 and then", None),
        ("<THINK>answer: 3</THINK> Answer: 4", "4"),
    ],
)
def test_extract_answer(text, expected):
    assert extract_answer(text) == expected


@pytest.mark.parametrize(
    "gold, text, expected",
    [
        ("18", "Answer: 18", True),
        ("18", "Answer: 18.0", True),
        ("18", "Answer: 18.00", True),
        ("18", "Answer: 17", False),
        ("1234", "Answer: 1,234", True),
        ("1234", "Answer: $1,234", True),
        ("0.5", "Answer: 0.50", True),
        ("2.25", "Answer: $2.25.", True),
        ("-3", "Answer: -3", True),
        ("18", "I don't know.", False),
        ("18", None, False),
        ("18", "<think>Answer: 18</think>", False),
        ("18", "<think>Answer: 17</think>\nAnswer: 18", True),
    ],
)
def test_verify(gold, text, expected):
    assert verify({"id": "x", "question": "q", "gold": gold}, text) is expected


def test_parse_gold():
    assert _parse_gold("blah <<9*2=18>>18\n#### 1,018") == "1018"


def test_build_messages():
    msgs = build_messages("What is 2 + 2?")
    assert msgs[-1] == {"role": "user", "content": "What is 2 + 2?"}
    assert "Answer:" in msgs[0]["content"]
