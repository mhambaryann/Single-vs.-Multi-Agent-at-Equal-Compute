
"""Solver-Critic-Refiner architecture implemented with LangGraph."""

from __future__ import annotations

import time
from typing import TypedDict

from langgraph.graph import StateGraph, START, END

from agents.common import (
    call_agent,
    split_budget,
    summarize_run,
)


class CriticRefinerState(TypedDict, total=False):
    problem: str
    solution: str
    critique: str
    final_answer: str
    trace: list[dict]


def run_critic_refiner(
    question: str,
    *,
    context: str = "",
    completion_budget: int = 3000,
    sample_id: int | str = 0,
    temperature: float = 0.0,
    model: str | None = None,
    critic_strictness: str = "standard",
    role_models: dict[str, str] | None = None,
) -> dict:
    """Run the solver-critic-refiner multi-agent workflow."""
    strictness_prompts = {
        "lenient": (
            " Focus only on major errors that could "
            "change the final answer. Ignore minor issues."
        ),
        "standard": "",
        "strict": (
            " Examine every calculation, assumption "
            "and supporting claim. Independently verify "
            "each important reasoning step. Flag even "
            "subtle errors, but do not invent mistakes."
        ),
    }

    if critic_strictness not in strictness_prompts:
        raise ValueError(
            "Critic strictness must be lenient, "
            "standard or strict."
        )
    
    solver_budget, critic_budget, refiner_budget = split_budget(
        completion_budget
    )

    problem = f"Question:\n{question}"

    if context:
        problem += f"\n\nContext documents:\n{context}"

    def solver(state: CriticRefinerState):
        """Generate the initial solution."""

        response = call_agent(
            method="critic_refiner",
            role="solver",
            system_prompt=(
                "You are a careful problem solver. "
                "Analyze the question and any supplied documents. "
                "Show concise reasoning and finish with a line "
                "of the form: Answer: <final answer>."
            ),
            user_prompt=state["problem"],
            max_tokens=solver_budget,
            sample_id=sample_id,
            temperature=temperature,
            model=(role_models or {}).get("solver", model),
        )

        return {
            "solution": response["text"],
            "trace": state["trace"] + [response],
        }

    def critic(state: CriticRefinerState):
        """Evaluate the initial solution and identify mistakes."""

        response = call_agent(
            method="critic_refiner",
            role="critic",
            system_prompt=(
                "You are a critical reviewer. "
                "Check the proposed solution for mathematical errors, "
                "logical inconsistencies and unsupported claims. "
                "Identify specific mistakes and suggest corrections. "
                "If the solution is correct, explain why. "
                "Do not invent errors."
                + strictness_prompts[critic_strictness]
            ),
            user_prompt=(
                state["problem"]
                + "\n\nProposed solution:\n"
                + state["solution"]
            ),
            max_tokens=critic_budget,
            sample_id=sample_id,
            temperature=temperature,
            model=(role_models or {}).get("critic", model),
        )

        return {
            "critique": response["text"],
            "trace": state["trace"] + [response],
        }

    def refiner(state: CriticRefinerState):
        """Produce the final answer using the critic's feedback."""

        response = call_agent(
            method="critic_refiner",
            role="refiner",
            system_prompt=(
                "You are a solution refiner. "
                "Review the original question, proposed solution "
                "and critic's feedback. "
                "Independently assess whether the criticism is valid. "
                "Correct genuine mistakes while preserving valid reasoning. "
                "Finish with a line of the form: Answer: <final answer>."
            ),
            user_prompt=(
                state["problem"]
                + "\n\nInitial solution:\n"
                + state["solution"]
                + "\n\nCritic feedback:\n"
                + state["critique"]
            ),
            max_tokens=refiner_budget,
            sample_id=sample_id,
            temperature=temperature,
            model=(role_models or {}).get("refiner", model),
        )

        return {
            "final_answer": response["text"],
            "trace": state["trace"] + [response],
        }

    workflow = StateGraph(CriticRefinerState)

    workflow.add_node("solver", solver)
    workflow.add_node("critic", critic)
    workflow.add_node("refiner", refiner)

    workflow.add_edge(START, "solver")
    workflow.add_edge("solver", "critic")
    workflow.add_edge("critic", "refiner")
    workflow.add_edge("refiner", END)

    graph = workflow.compile()

    start = time.perf_counter()

    final_state = graph.invoke({
        "problem": problem,
        "trace": [],
    })

    wall_seconds = time.perf_counter() - start

    result = summarize_run(
        method="critic_refiner",
        final_answer=final_state["final_answer"],
        trace=final_state["trace"],
        wall_seconds=wall_seconds,
        completion_budget=completion_budget,
    )

    result["critic_strictness"] = critic_strictness

    return result
