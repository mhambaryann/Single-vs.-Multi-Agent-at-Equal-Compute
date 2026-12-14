"""Shared helper for the single-agent baselines."""

from __future__ import annotations

from llm import chat


def call_model(
    messages: list[dict[str, str]],
    *,
    method: str,
    role: str,
    max_tokens: int,
    sample_id: int | str = 0,
    temperature: float = 0.0,
    model: str | None = None,
) -> dict:
    """One model call through llm.chat(), recorded in the same format as agents.common.call_agent().

    The cache sample_id includes the method and role, so every sample of a
    method is a separate, independently cached call.
    """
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
