"""Chain-of-thought baseline: one model call that reasons step by step and answers."""

from __future__ import annotations

import time

from agents.common import summarize_run
from baselines.common import call_model
from tasks.registry import Task


def run_cot(
    task: Task,
    item: dict,
    *,
    completion_budget: int = 3000,
    sample_id: int | str = 0,
    temperature: float = 0.0,
    model: str | None = None,
) -> dict:
    """One chain-of-thought call. The whole completion budget is its max_tokens."""
    if completion_budget < 1:
        raise ValueError("Completion budget must be at least 1.")

    start = time.perf_counter()
    call = call_model(
        task.build_messages(item),
        method="cot",
        role="solver",
        max_tokens=completion_budget,
        sample_id=sample_id,
        temperature=temperature,
        model=model,
    )
    wall_seconds = time.perf_counter() - start

    return summarize_run(
        method="cot",
        final_answer=call["text"],
        trace=[call],
        wall_seconds=wall_seconds,
        completion_budget=completion_budget,
    )
