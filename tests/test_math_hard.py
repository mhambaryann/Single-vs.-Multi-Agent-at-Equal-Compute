"""Tests for the MATH-500 answer extraction and LaTeX-aware grading (no network, no model)."""

import pytest

from tasks.math_hard import answer_key, extract_answer, is_equiv, last_boxed, normalize, verify


# ---------------------------------------------------------------- extraction

@pytest.mark.parametrize("text, expected", [
    ("work...\nAnswer: 42", "42"),
    ("work...\nAnswer: $\\frac{3}{4}$.", "\\frac{3}{4}"),
    ("work...\n**Answer:** $\\boxed{2\\sqrt{5}}$", "2\\sqrt{5}"),
    ("so the answer is $\\boxed{\\frac{\\sqrt{3}}{2}}$.", "\\frac{\\sqrt{3}}{2}"),     # nested braces
    ("first \\boxed{1}, then \\boxed{2}", "2"),                                        # last box wins
    ("Answer: 1\nmore work\nAnswer: (0,9) \\cup (9,36)", "(0,9) \\cup (9,36)"),         # last marker wins
    ("<think>Answer: 7</think>\nAnswer: 8", "8"),                                       # thinking ignored
    ("Answer:\n\n$12$", "12"),                                                          # answer on next line
    ("Answer: \\(x+1\\)", "x+1"),
])
def test_extract_answer(text, expected):
    assert extract_answer(text) == expected


@pytest.mark.parametrize("text", [None, "", "no final answer here", "<think>Answer: 3", "\\boxed{unclosed"])
def test_extract_answer_none(text):
    assert extract_answer(text) is None


def test_last_boxed_without_braces():
    assert last_boxed("so \\boxed 5 is it") == "5"
    assert last_boxed("\\fbox{9}") == "9"


# ---------------------------------------------------------------- equivalence

@pytest.mark.parametrize("pred, gold", [
    ("\\dfrac{1}{2}", "\\frac{1}{2}"),
    ("0.5", "\\frac{1}{2}"),
    ("1/2", "\\frac12"),
    ("-\\frac{3}{4}", "-0.75"),
    ("10,080", "10080"),
    ("\\$36", "36"),
    ("75^\\circ", "75"),
    ("75^{\\circ}", "75"),
    ("x = 5", "5"),
    ("\\left( 3, \\frac{\\pi}{2} \\right)", "(3,\\frac{\\pi}{2})"),
    ("2 \\sqrt{5}", "2\\sqrt5"),
    ("\\text{Evelyn}", "Evelyn"),
    ("5\\text{ cm}", "5"),
    ("12.0", "12"),
    (".5", "0.5"),
])
def test_equivalent(pred, gold):
    assert is_equiv(pred, gold)


@pytest.mark.parametrize("pred, gold", [
    ("5", "6"),
    ("\\frac{1}{2}", "\\frac{1}{3}"),
    ("(1,2)", "(2,1)"),
    ("2\\sqrt{5}", "2\\sqrt{3}"),
    ("x+1", "x-1"),
    ("-5", "5"),
    (None, "5"),
])
def test_not_equivalent(pred, gold):
    assert not is_equiv(pred, gold)


def test_normalize_removes_layout_only():
    assert normalize("\\left[ 1, 2 \\right]") == "[1,2]"
    assert normalize("$\\tfrac{1}{3}$.") == "\\frac{1}{3}"


# ---------------------------------------------------------------- task interface

def test_verify_uses_gold():
    item = {"gold": "\\frac{14}{3}"}
    assert verify(item, "...\nAnswer: $\\dfrac{14}{3}$")
    assert not verify(item, "...\nAnswer: 14/4")
    assert not verify(item, "I am not sure.")


def test_answer_key_merges_equal_numbers():
    assert answer_key("Answer: 0.5") == answer_key("Answer: \\frac{1}{2}") == "1/2"
    assert answer_key("Answer: 12.0") == answer_key("\\boxed{12}") == "12"
    assert answer_key("Answer: (1, 2)") == "(1,2)"
    assert answer_key("no answer") is None


# ---------------------------------------------------------------- sets, lists and \pm

@pytest.mark.parametrize("pred, gold", [
    ("\\{-2, 1+\\sqrt{5}, 1-\\sqrt{5}\\}", "\\{1\\pm\\sqrt{5},-2\\}"),   # level-5 pilot, problem 2
    ("\\{3, 1\\}", "\\{1, 3\\}"),
    ("-2, 1+\\sqrt{5}, 1-\\sqrt{5}", "1\\pm\\sqrt{5}, -2"),             # bare list of solutions
    ("1 + \\sqrt{5}, 1 - \\sqrt{5}", "1\\pm\\sqrt{5}"),                 # \pm on its own
    ("\\pm 2", "2, -2"),
    ("3, 0.5", "\\frac{1}{2}, 3"),                                     # numbers by value
    ("1\\mp\\sqrt{2}", "1+\\sqrt{2}, 1-\\sqrt{2}"),
])
def test_equal_sets(pred, gold):
    assert is_equiv(pred, gold)


@pytest.mark.parametrize("pred, gold", [
    ("(2,1)", "(1,2)"),                        # ordered pair: order matters
    ("[2,1]", "[1,2]"),                        # interval: order matters
    ("\\{1, 2\\}", "\\{1, 2, 3\\}"),            # missing element
    ("1+\\sqrt{5}", "1\\pm\\sqrt{5}"),          # only one of the two values
    ("\\{1, 1, 2\\}", "\\{1, 2\\}"),            # repeated element
])
def test_different_sets(pred, gold):
    assert not is_equiv(pred, gold)


def test_answer_key_ignores_set_order():
    assert answer_key("Answer: \\{3, 1\\}") == answer_key("Answer: 1, 3") == "{1,3}"
    assert answer_key("Answer: 1\\pm\\sqrt{5}") == answer_key("Answer: 1-\\sqrt{5}, 1+\\sqrt{5}")
    assert answer_key("Answer: (1, 3)") == "(1,3)"
