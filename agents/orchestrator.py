
"""Orchestrator with parallel sub-agents, implemented using LangGraph."""

from __future__ import annotations

import json
import operator
import time
from typing import Annotated, TypedDict

from langgraph.graph import StateGraph, START, END

from agents.common import call_agent, summarize_run


class OrchestratorState(TypedDict, total=False):
    problem: str
    tasks: list[str]
    planner_response: dict
    planner_fallback: bool

    worker_results: Annotated[list[dict], operator.add]

    synthesizer_response: dict
    final_answer: str


def parse_plan(text: str, n_workers: int) -> tuple[list[str], bool]:
    """Extract the planner's JSON task list, with a fallback."""

    try:
        start = text.index("[")
        end = text.rindex("]") + 1

        tasks = json.loads(text[start:end])

        if (
            isinstance(tasks, list)
            and len(tasks) == n_workers
            and all(
                isinstance(task, str) and task.strip()
                for task in tasks
            )
        ):
            return tasks, False

    except (ValueError, TypeError):
        pass

    # Fallback if the model fails to produce a valid plan.
    strategies = [
        "Identify the relevant facts and relationships.",
        "Solve the problem independently and verify calculations.",
        "Check assumptions, supporting evidence and alternative interpretations.",
    ]

    tasks = [
        f"Subtask {i + 1}: {strategies[i % len(strategies)]}"
        for i in range(n_workers)
    ]

    return tasks, True


def run_orchestrator(
    question: str,
    *,
    context: str = "",
    completion_budget: int = 3000,
    n_workers: int = 2,
    sample_id: int | str = 0,
    temperature: float = 0.0,
    model: str | None = None,
    max_concurrency: int = 2,
    role_models: dict[str, str] | None = None,
) -> dict:
    """Run a planner, parallel workers and a synthesizer."""

    if n_workers < 1:
        raise ValueError("At least one worker is required.")

    if max_concurrency not in (1, 2):
        raise ValueError("Concurrency must be 1 or 2.")

    n_calls = n_workers + 2

    if completion_budget < n_calls:
        raise ValueError(
            "Completion budget must allow at least "
            "one token per agent call."
        )

    # Allocate the fixed generation budget.
    base_budget, remainder = divmod(
        completion_budget, n_calls
    )

    budgets = [
        base_budget + int(i < remainder)
        for i in range(n_calls)
    ]

    problem = f"Question:\n{question}"

    if context:
        problem += f"\n\nContext documents:\n{context}"

    def ask(role, system_prompt, user_prompt, index):

        return call_agent(
            method="orchestrator",
            role=role,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            max_tokens=budgets[index],
            sample_id=sample_id,
            temperature=temperature,
            model=(role_models or {}).get(role, model),
        )

    def planner(state: OrchestratorState):
        """Decompose the question into independent subtasks."""

        response = ask(
            "planner",
            (
                "You are a planning agent coordinating a team. "
                f"Decompose the question into exactly {n_workers} "
                "complementary subtasks that can be investigated "
                "independently and in parallel. "
                "Use the supplied documents when relevant. "
                "Do not solve the entire problem yourself. "
                "Return only a valid JSON array containing "
                f"exactly {n_workers} task descriptions as strings."
            ),
            state["problem"],
            0,
        )

        tasks, fallback = parse_plan(
            response["text"], n_workers
        )

        return {
            "tasks": tasks,
            "planner_response": response,
            "planner_fallback": fallback,
        }

    def make_worker(worker_index):
        """Create a worker node for one assigned subtask."""

        def worker(state: OrchestratorState):

            task = state["tasks"][worker_index]

            response = ask(
                f"worker_{worker_index + 1}",
                (
                    "You are a specialist working within a team. "
                    "Complete your assigned subtask using the "
                    "original question and supplied documents. "
                    "Provide concise findings, calculations or "
                    "supporting evidence. "
                    "State any uncertainty explicitly. "
                    "Focus on your assigned responsibility."
                ),
                (
                    state["problem"]
                    + "\n\nAssigned subtask:\n"
                    + task
                ),
                worker_index + 1,
            )

            return {
                "worker_results": [
                    {
                        "worker_index": worker_index,
                        "task": task,
                        "response": response,
                    }
                ]
            }

        return worker

    def synthesizer(state: OrchestratorState):
        """Combine all worker findings into the final answer."""

        # Parallel workers may finish in different orders.
        # Sorting gives us a consistent synthesis prompt.
        worker_results = sorted(
            state["worker_results"],
            key=lambda item: item["worker_index"],
        )

        findings = []

        for item in worker_results:

            findings.append(
                f"Worker {item['worker_index'] + 1}\n"
                f"Task: {item['task']}\n"
                f"Findings: {item['response']['text']}"
            )

        response = ask(
            "synthesizer",
            (
                "You are the final synthesis agent. "
                "Combine the workers' findings to answer "
                "the original question. "
                "Check for contradictions, incorrect "
                "calculations and unsupported claims. "
                "Resolve disagreements using the original "
                "question and supplied evidence. "
                "Finish with a line of the form: "
                "Answer: <final answer>."
            ),
            (
                state["problem"]
                + "\n\nWorker findings:\n"
                + "\n\n".join(findings)
            ),
            n_calls - 1,
        )

        return {
            "final_answer": response["text"],
            "synthesizer_response": response,
        }

    # Build the graph.
    workflow = StateGraph(OrchestratorState)

    workflow.add_node("planner", planner)
    workflow.add_node("synthesizer", synthesizer)

    workflow.add_edge(START, "planner")

    worker_names = []

    for i in range(n_workers):

        worker_name = f"worker_{i + 1}"

        workflow.add_node(
            worker_name,
            make_worker(i),
        )

        # Fan-out: the planner activates all workers.
        workflow.add_edge("planner", worker_name)

        worker_names.append(worker_name)

    # Fan-in: wait for every worker before synthesis.
    workflow.add_edge(worker_names, "synthesizer")

    workflow.add_edge("synthesizer", END)

    graph = workflow.compile()

    start = time.perf_counter()

    final_state = graph.invoke(
        {
            "problem": problem,
            "worker_results": [],
        },
        config={
            "max_concurrency": max_concurrency,
        },
    )

    wall_seconds = time.perf_counter() - start

    ordered_workers = sorted(
        final_state["worker_results"],
        key=lambda item: item["worker_index"],
    )

    trace = (
        [final_state["planner_response"]]
        + [item["response"] for item in ordered_workers]
        + [final_state["synthesizer_response"]]
    )

    result = summarize_run(
        method="orchestrator",
        final_answer=final_state["final_answer"],
        trace=trace,
        wall_seconds=wall_seconds,
        completion_budget=completion_budget,
    )

    result["n_workers"] = n_workers
    result["tasks"] = final_state["tasks"]
    result["planner_fallback"] = final_state["planner_fallback"]

    return result
