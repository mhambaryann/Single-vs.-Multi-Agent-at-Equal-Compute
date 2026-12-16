

"""Adaptive escalation from CoT to Critic-Refiner."""

from __future__ import annotations

import time

from agents.common import summarize_run
from agents.critic_refiner import run_critic_refiner
from baselines.cot import run_cot
from tasks.registry import Task


def gating_reasons(task: Task, initial: dict) -> list[str]:
    """Detect observable failure signals without ground truth."""

    reasons = []

    answer = task.answer_key(initial["text"])

    if answer is None or not str(answer).strip():
        reasons.append("missing_answer")

    if any(
        call.get("finish_reason") == "length"
        for call in initial["trace"]
    ):
        reasons.append("truncated")

    return reasons


def allocate_budget(
    completion_budget: int,
    initial_budget: int | None = None,
) -> tuple[int, int]:
    """Reserve completion budgets for both stages in advance."""

    if initial_budget is None:
        initial_budget = completion_budget // 2

    escalation_budget = completion_budget - initial_budget

    if initial_budget < 1 or escalation_budget < 3:
        raise ValueError(
            "Adaptive gating requires at least one initial token "
            "and three escalation tokens."
        )

    return initial_budget, escalation_budget


def run_adaptive_gating(
    task: Task,
    item: dict,
    *,
    completion_budget: int = 8000,
    initial_budget: int | None = None,
    sample_id: int | str = 0,
    temperature: float = 0.0,
    model: str | None = None,
) -> dict:
    """Run CoT and escalate only on observable failure signals."""

    initial_budget, escalation_budget = allocate_budget(
        completion_budget, initial_budget
    )

    # Only inference-relevant fields are passed to the models.
    safe_item = {
        key: item[key]
        for key in ("id", "question", "context")
        if key in item
    }

    start = time.perf_counter()

    initial = run_cot(
        task,
        safe_item,
        completion_budget=initial_budget,
        sample_id=f"{sample_id}/adaptive_gating/initial",
        temperature=temperature,
        model=model,
    )

    reasons = gating_reasons(task, initial)

    trace = [
        {**call, "stage": "initial"}
        for call in initial["trace"]
    ]

    final = initial
    selected_stage = "initial"

    if reasons:
        question, context = task.agent_inputs(safe_item)

        final = run_critic_refiner(
            question,
            context=context,
            completion_budget=escalation_budget,
            sample_id=f"{sample_id}/adaptive_gating/escalation",
            temperature=temperature,
            model=model,
        )

        trace.extend(
            {**call, "stage": "escalation"}
            for call in final["trace"]
        )

        selected_stage = "escalation"

    result = summarize_run(
        method="adaptive_gating",
        final_answer=final["text"],
        trace=trace,
        wall_seconds=time.perf_counter() - start,
        completion_budget=completion_budget,
    )

    result.update({
        "escalated": bool(reasons),
        "escalation_reasons": reasons,
        "escalation_reason": ", ".join(reasons) if reasons else None,
        "initial_budget": initial_budget,
        "escalation_budget": escalation_budget,
        "initial_method": "cot",
        "escalation_method": "critic_refiner",
        "selected_stage": selected_stage,
        "initial_response": initial["text"],
        "allocated_completion_tokens": sum(
            call["max_tokens"] for call in trace
        ),
    })

    return result
