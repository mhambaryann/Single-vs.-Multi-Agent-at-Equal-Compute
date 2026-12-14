"""Text helpers shared by the task graders."""

from __future__ import annotations

import re

_THINK_BLOCK = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_THINK_OPEN = re.compile(r"<think>.*", re.DOTALL | re.IGNORECASE)
_ANSWER = re.compile(r"answer\s*:", re.IGNORECASE)


def strip_think(text: str) -> str:
    """Remove <think>...</think> blocks, and everything after an unclosed <think>."""
    text = _THINK_BLOCK.sub("", text)
    return _THINK_OPEN.sub("", text)


def answer_line(text: str | None) -> str | None:
    """The text after the last 'Answer:' marker, up to the end of its line.

    If the marker ends its line, the next non-empty line is used. Markdown bold
    (**) and surrounding whitespace are removed. None if there is no marker or
    nothing follows it.
    """
    if not text:
        return None
    text = strip_think(text)
    markers = list(_ANSWER.finditer(text))
    if not markers:
        return None
    rest = text[markers[-1].end():]
    for line in rest.splitlines():
        line = line.strip().strip("*").strip()
        if line:
            return line
    return None
