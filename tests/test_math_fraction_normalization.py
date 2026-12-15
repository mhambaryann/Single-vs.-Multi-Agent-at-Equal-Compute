"""Regression tests for equivalent LaTeX fraction formats."""

import pytest

from tasks.math_hard import normalize, is_equiv, answer_key


@pytest.mark.parametrize("answer", [
    r"\frac9{19}",
    r"\frac{9}{19}",
    r"\dfrac9{19}",
])
def test_fraction_normalization(answer):
    assert normalize(answer) == r"\frac{9}{19}"


@pytest.mark.parametrize("a,b", [
    (r"\frac9{19}", r"\frac{9}{19}"),
    (r"\frac12", r"\frac{1}{2}"),
    (r"\frac{1}2", r"\frac{1}{2}"),
    (r"\frac{2}{4}", r"\frac{1}{2}"),
    (r"\frac{1}{2}", "0.5"),
])
def test_equivalent_fractions(a, b):
    assert is_equiv(a, b)


def test_different_fractions():
    assert not is_equiv(r"\frac9{19}", r"\frac{8}{19}")


def test_fraction_voting_consistency():
    a = answer_key(r"Answer: \frac9{19}")
    b = answer_key(r"Answer: \frac{9}{19}")
    assert a is not None
    assert a == b
