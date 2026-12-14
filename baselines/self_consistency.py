"""Self-consistency@N: N independent chain-of-thought samples, then a majority vote on the final answer."""

from __future__ import annotations

import time
from collections import Counter

from agents.common import summarize_run
from baselines.common import call_model
from tasks.registry import Task


def majority_vote(keys: list[str | None]) -> tuple[str | None, Counter]:
    """The most common non-None answer; ties go to the answer that appeared first."""
    counts = Counter(key for key in keys if key is not None)
    if not counts:
        return None, counts
    best = max(counts.values())
    winner = next(key for key in keys if key is not None and counts[key] == best)
    return winner, counts


def run_self_consistency(
    task: Task,
    item: dict,
    *,
    n: int = 5,
    completion_budget: int = 3000,
    sample_id: int | str = 0,
    temperature: float = 0.7,
    model: str | None = None,
) -> dict:
    """N samples of the chain-of-thought prompt, each with max_tokens = completion_budget // n.

    The final text is the first sample whose answer won the vote, so it can be
    graded with task.score() like any other method's output. Temperature must
    be above 0, or the samples are (nearly) identical.
    """
    if n < 1:
        raise ValueError("n must be at least 1.")
    per_sample = completion_budget // n
    if per_sample < 1:
        raise ValueError("Completion budget must allow at least one token per sample.")

    messages = task.build_messages(item)
    start = time.perf_counter()
    trace, keys = [], []
    for k in range(n):
        call = call_model(
            messages,
            method="self_consistency",
            role=f"sample_{k + 1}",
            max_tokens=per_sample,
            sample_id=sample_id,
            temperature=temperature,
            model=model,
        )
        trace.append(call)
        keys.append(task.answer_key(call["text"]))
    wall_seconds = time.perf_counter() - start

    winner, counts = majority_vote(keys)
    final_text = trace[keys.index(winner)]["text"] if winner is not None else trace[0]["text"]

    result = summarize_run(
        method="self_consistency",
        final_answer=final_text,
        trace=trace,
        wall_seconds=wall_seconds,
        completion_budget=completion_budget,
    )
    result.update({
        "n": n,
        "temperature": temperature,
        "sample_answers": keys,
        "votes": dict(counts.most_common()),
        "agreement": counts[winner] / n if winner is not None else 0.0,
    })
    return result
