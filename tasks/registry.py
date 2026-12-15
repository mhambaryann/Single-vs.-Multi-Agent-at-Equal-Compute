"""One interface for every task, so baselines and the experiment runner work on any of them.

A Task gives:
  load_items(n, seed)    -> list of items ({"id", "question", "gold", ...})
  build_messages(item)   -> chat messages for single-agent methods
  agent_inputs(item)     -> (question, context) for the multi-agent designs,
                            with the same answer-format instruction
  answer_key(text)       -> canonical final answer for voting (None if no answer)
  score(item, text)      -> {"predicted", "correct", and "f1" for HotpotQA}
"""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from functools import partial
from typing import Callable

from tasks import hotpot_task, math_hard, math_task


@dataclass(frozen=True)
class Task:
    name: str
    pool_size: int
    load_items: Callable[[int, int], list[dict]]
    build_messages: Callable[[dict], list[dict[str, str]]]
    agent_inputs: Callable[[dict], tuple[str, str]]
    answer_key: Callable[[str | None], str | None]
    score: Callable[[dict, str | None], dict]
    options: dict = field(default_factory=dict)   # what defines the item set, e.g. {"min_level": 5}


# ---------------------------------------------------------------- GSM8K adapter (tasks/math_task.py)

GSM8K_ANSWER_FORMAT = (
    "Finish with a final line of the form: Answer: <number>. "
    "Write the number with digits only, without units."
)


def _gsm8k_build_messages(item: dict) -> list[dict[str, str]]:
    return math_task.build_messages(item["question"])


def _gsm8k_agent_inputs(item: dict) -> tuple[str, str]:
    return item["question"] + "\n\n" + GSM8K_ANSWER_FORMAT, ""


def _gsm8k_answer_key(text: str | None) -> str | None:
    ans = math_task.extract_answer(text)
    if ans is None:
        return None
    try:
        return format(Decimal(ans).normalize(), "f")   # "18.00" and "18" -> "18"
    except InvalidOperation:
        return None


def _gsm8k_score(item: dict, text: str | None) -> dict:
    return {"predicted": math_task.extract_answer(text), "correct": math_task.verify(item, text)}


# ---------------------------------------------------------------- registry

TASK_NAMES = ("gsm8k", "math", "hotpotqa")


def get_task(name: str, *, min_level: int = math_hard.MIN_LEVEL) -> Task:
    """The task called name. min_level applies to 'math' only."""
    if name == "gsm8k":
        return Task(
            name="gsm8k",
            pool_size=300,
            load_items=math_task.load_items,
            build_messages=_gsm8k_build_messages,
            agent_inputs=_gsm8k_agent_inputs,
            answer_key=_gsm8k_answer_key,
            score=_gsm8k_score,
        )
    if name == "math":
        return Task(
            name="math",
            pool_size=math_hard.pool_size(min_level),
            load_items=partial(math_hard.load_items, min_level=min_level),
            build_messages=math_hard.build_messages,
            agent_inputs=math_hard.agent_inputs,
            answer_key=math_hard.answer_key,
            score=math_hard.score,
            options={"min_level": min_level},
        )
    if name == "hotpotqa":
        return Task(
            name="hotpotqa",
            pool_size=hotpot_task.POOL_SIZE,
            load_items=hotpot_task.load_items,
            build_messages=hotpot_task.build_messages,
            agent_inputs=hotpot_task.agent_inputs,
            answer_key=hotpot_task.answer_key,
            score=hotpot_task.score,
        )
    raise ValueError(f"Unknown task {name!r}. Choose from {', '.join(TASK_NAMES)}.")
