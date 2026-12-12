"""Task 1: grade-school math (GSM8K test split) with a programmatic verifier."""

from __future__ import annotations

import random
import re
from decimal import Decimal, InvalidOperation

DATASET = "openai/gsm8k"
CONFIG = "main"
SPLIT = "test"

SYSTEM_PROMPT = (
    "You are solving a math word problem. Reason step by step, showing your work. "
    "Finish with a final line of the form:\n"
    "Answer: <number>\n"
    "The number must be written with digits only, without units."
)

# Optional minus, optional $, digits with optional thousands commas, optional decimals.
_NUMBER = re.compile(r"-?\$?\s?-?\d[\d,]*(?:\.\d+)?")
_THINK_BLOCK = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_THINK_OPEN = re.compile(r"<think>.*", re.DOTALL | re.IGNORECASE)
_ANSWER = re.compile(r"answer\s*:", re.IGNORECASE)


def _parse_gold(answer: str) -> str:
    return answer.split("####")[-1].strip().replace(",", "").replace(" ", "")


def load_items(n: int = 300, seed: int = 0) -> list[dict]:
    """Sample n GSM8K test items with a fixed seed. Same (n, seed) -> same items."""
    from datasets import load_dataset  # imported here so tests don't need it

    ds = load_dataset(DATASET, CONFIG, split=SPLIT)
    indices = random.Random(seed).sample(range(len(ds)), n)
    return [
        {"id": f"gsm8k-test-{i}", "question": ds[i]["question"], "gold": _parse_gold(ds[i]["answer"])}
        for i in indices
    ]


def build_messages(question: str) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]


def _clean(raw: str) -> str | None:
    s = raw.replace("$", "").replace(",", "").replace(" ", "").rstrip(".")
    if s.startswith("--"):
        s = s[1:]
    return s if re.fullmatch(r"-?\d+(?:\.\d+)?", s) else None


def extract_answer(text: str | None) -> str | None:
    """Number after the last 'Answer:', else the last number; None if there is none.

    <think>...</think> blocks are removed first; an unclosed <think> (reply cut off
    while reasoning) removes everything after it.
    """
    if not text:
        return None
    text = _THINK_BLOCK.sub("", text)
    text = _THINK_OPEN.sub("", text)

    markers = list(_ANSWER.finditer(text))
    if markers:
        match = _NUMBER.search(text, markers[-1].end())
        if match:
            cleaned = _clean(match.group())
            if cleaned is not None:
                return cleaned

    for match in reversed(list(_NUMBER.finditer(text))):
        cleaned = _clean(match.group())
        if cleaned is not None:
            return cleaned
    return None


def verify(item: dict, text: str | None) -> bool:
    """True if the extracted answer equals item['gold'] numerically."""
    predicted = extract_answer(text)
    if predicted is None:
        return False
    try:
        return Decimal(predicted) == Decimal(str(item["gold"]).replace(",", ""))
    except InvalidOperation:
        return False
