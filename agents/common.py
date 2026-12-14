
"""Shared utilities for multi-agent architectures."""

from __future__ import annotations

from llm import chat


def call_agent(
    *,
    method: str,
    role: str,
    system_prompt: str,
    user_prompt: str,
    max_tokens: int,
    sample_id: int | str = 0,
    temperature: float = 0.0,
    model: str | None = None,
) -> dict:
    """Call an LLM agent and record its response and usage."""

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]

    result = chat(
        messages,
        tag=f"{method}/{role}",
        sample_id=f"{sample_id}/{method}/{role}",
        temperature=temperature,
        max_tokens=max_tokens,
        model=model,
    )

    return {
        "role": role,
        "text": result.text,
        "prompt_tokens": result.prompt_tokens,
        "completion_tokens": result.completion_tokens,
        "seconds": result.seconds,
        "cached": result.cached,
        "model": result.model,
        "max_tokens": max_tokens,
        "finish_reason": getattr(result, "finish_reason", None),   # "length" = cut off by max_tokens
    }


def split_budget(completion_budget: int) -> tuple[int, int, int]:
    """Split the generation budget between solver, critic and refiner."""

    if completion_budget < 3:
        raise ValueError("Completion budget must be at least 3.")

    solver = max(1, int(completion_budget * 0.4))
    critic = max(1, int(completion_budget * 0.2))
    refiner = completion_budget - solver - critic

    return solver, critic, refiner


def summarize_run(
    method: str,
    final_answer: str,
    trace: list[dict],
    wall_seconds: float,
    completion_budget: int,
) -> dict:
    """Combine agent outputs and computational cost metrics."""

    def sum_usage(key):
        values = [call[key] for call in trace]

        if any(value is None for value in values):
            return None

        return sum(values)

    prompt_tokens = sum_usage("prompt_tokens")
    completion_tokens = sum_usage("completion_tokens")

    total_tokens = (
        prompt_tokens + completion_tokens
        if prompt_tokens is not None
        and completion_tokens is not None
        else None
    )

    return {
        "method": method,
        "text": final_answer,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": total_tokens,
        "completion_budget": completion_budget,
        "calls": len(trace),
        "cached_calls": sum(call["cached"] for call in trace),
        "wall_seconds": wall_seconds,
        "trace": trace,
    }
