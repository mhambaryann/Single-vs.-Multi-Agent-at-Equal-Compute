"""Best-of-N with a verifier: N chain-of-thought samples, a model verifier scores each, the best is kept.

The verifier is a model call (it never sees the gold answer). It checks one
candidate solution and ends with 'Score: <0-10>'. The candidate with the
highest score wins; ties go to the answer more candidates agree on, then to the
earlier candidate. Candidates with no final answer are not sent to the verifier.
"""

from __future__ import annotations

import re
import time
from collections import Counter

from agents.common import summarize_run
from baselines.common import call_model
from tasks.common import strip_think
from tasks.registry import Task

VERIFIER_SYSTEM_PROMPT = (
    "You are a careful verifier. You are given a question and one candidate "
    "solution. Check the reasoning, the calculations and the final answer; "
    "use the supplied documents when relevant. Be brief. "
    "Finish with a final line of the form: Score: <integer from 0 to 10>, "
    "where 10 means the final answer is certainly correct and 0 means it is "
    "certainly wrong."
)

_SCORE = re.compile(r"score\s*:\s*\**\s*(\d+(?:\.\d+)?)", re.IGNORECASE)


def parse_score(text: str | None) -> float | None:
    """The number after the last 'Score:', clamped to 0-10. None if there is none."""
    if not text:
        return None
    matches = list(_SCORE.finditer(strip_think(text)))
    if not matches:
        return None
    return min(10.0, max(0.0, float(matches[-1].group(1))))


def split_budget(completion_budget: int, n: int, verifier_share: float) -> tuple[int, int]:
    """(max_tokens per sample, max_tokens per verifier call); n of each fit in the budget."""
    if n < 1:
        raise ValueError("n must be at least 1.")
    if not 0.0 < verifier_share < 1.0:
        raise ValueError("verifier_share must be between 0 and 1.")
    per_sample = int(completion_budget * (1.0 - verifier_share)) // n
    per_verifier = (completion_budget - per_sample * n) // n
    if per_sample < 1 or per_verifier < 1:
        raise ValueError("Completion budget is too small for this n.")
    return per_sample, per_verifier


def run_best_of_n(
    task: Task,
    item: dict,
    *,
    n: int = 5,
    completion_budget: int = 3000,
    verifier_share: float = 0.25,
    sample_id: int | str = 0,
    temperature: float = 0.7,
    model: str | None = None,
    verifier_model: str | None = None,
) -> dict:
    """N samples, then one verifier call per sample that has a final answer.

    verifier_share of the completion budget goes to the verifier calls, the
    rest to the samples. Samples use temperature; the verifier uses 0.
    verifier_model defaults to model.
    """
    per_sample, per_verifier = split_budget(completion_budget, n, verifier_share)
    messages = task.build_messages(item)
    question, context = task.agent_inputs(item)
    problem = f"Question:\n{question}"
    if context:
        problem += f"\n\nContext documents:\n{context}"

    start = time.perf_counter()
    trace, candidates, keys = [], [], []
    for k in range(n):
        call = call_model(
            messages,
            method="best_of_n",
            role=f"sample_{k + 1}",
            max_tokens=per_sample,
            sample_id=sample_id,
            temperature=temperature,
            model=model,
        )
        trace.append(call)
        candidates.append(call["text"])
        keys.append(task.answer_key(call["text"]))

    scores: list[float | None] = [None] * n
    verified = 0
    for k in range(n):
        if keys[k] is None:
            continue
        verdict = call_model(
            [
                {"role": "system", "content": VERIFIER_SYSTEM_PROMPT},
                {"role": "user", "content": problem + "\n\nCandidate solution:\n" + candidates[k]},
            ],
            method="best_of_n",
            role=f"verifier_{k + 1}",
            max_tokens=per_verifier,
            sample_id=sample_id,
            temperature=0.0,
            model=verifier_model or model,
        )
        trace.append(verdict)
        scores[k] = parse_score(verdict["text"])
        verified += 1
    wall_seconds = time.perf_counter() - start

    counts = Counter(key for key in keys if key is not None)
    answered = [k for k in range(n) if keys[k] is not None]
    if answered:
        chosen = max(
            answered,
            key=lambda k: (scores[k] if scores[k] is not None else -1.0, counts[keys[k]], -k),
        )
    else:
        chosen = 0

    result = summarize_run(
        method="best_of_n",
        final_answer=candidates[chosen],
        trace=trace,
        wall_seconds=wall_seconds,
        completion_budget=completion_budget,
    )
    result.update({
        "n": n,
        "temperature": temperature,
        "verifier_share": verifier_share,
        "sample_answers": keys,
        "verifier_scores": scores,
        "verifier_parse_failures": sum(1 for k in answered if scores[k] is None),
        "chosen_index": chosen,
    })
    return result
