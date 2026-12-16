
"""Controlled exploratory pilots for adaptive gating and robustness."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from pathlib import Path
from statistics import mean
from urllib.parse import urlsplit


MANIFEST = Path("results/finalization/dataset_manifest.json")
OUTPUT = Path("results/innovation")

MODEL = "nvidia/nemotron-3.5-lightning-30b-a3b"
TASKS = ("math", "hotpotqa")

GATING_METHODS = (
    "cot",
    "critic_refiner",
    "adaptive_gating",
)

ROBUSTNESS_METHODS = (
    "normal",
    "adversarial",
    "robust_judge",
)

MAX_CALLS = {
    "cot": 1,
    "critic_refiner": 3,
    "adaptive_gating": 4,
    "normal": 5,
    "adversarial": 5,
    "robust_judge": 5,
}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument(
        "--experiment",
        choices=("gating", "adversarial", "both"),
        default="both",
    )

    parser.add_argument(
        "--questions",
        type=int,
        choices=range(1, 6),
        default=3,
    )

    parser.add_argument(
        "--repeats",
        type=int,
        choices=range(1, 6),
        default=1,
    )

    parser.add_argument(
        "--budget",
        type=int,
        choices=(4000, 8000),
        default=8000,
    )

    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--run-id", default="pilot-v1")

    mode = parser.add_mutually_exclusive_group()

    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--live", action="store_true")

    return parser.parse_args()


def selected_methods(experiment):
    if experiment == "gating":
        return GATING_METHODS

    if experiment == "adversarial":
        return ROBUSTNESS_METHODS

    return GATING_METHODS + ROBUSTNESS_METHODS


def make_plan(args):
    manifest = json.loads(MANIFEST.read_text())

    methods = selected_methods(args.experiment)

    plan = {
        "experiment": args.experiment,
        "run_id": args.run_id,
        "model": args.model,
        "temperature": 0.0,
        "completion_budget": args.budget,
        "initial_budget": args.budget // 2,
        "rounds": 1,
        "repeats": args.repeats,
        "seed": manifest["seed"],
        "dataset_split": "calibration",
        "selection_rule": "First N calibration items per task",
        "manifest_sha256": hashlib.sha256(
            MANIFEST.read_bytes()
        ).hexdigest(),
        "methods": list(methods),
        "tasks": {},
    }

    for name in TASKS:
        group = manifest["tasks"][name]
        items = group["calibration"][:args.questions]

        if len(items) != args.questions:
            raise ValueError("Insufficient calibration questions")

        ids = [item["id"] for item in items]

        if len(set(ids)) != len(ids):
            raise ValueError("Duplicate question IDs")

        heldout_ids = {
            item["id"] for item in group["evaluation"]
        }

        if set(ids) & heldout_ids:
            raise ValueError("Held-out dataset overlap")

        plan["tasks"][name] = {
            "task_options": group["task_options"],
            "question_ids": ids,
        }

    samples = (
        len(TASKS) * args.questions * args.repeats
    )

    plan["observations"] = samples * len(methods)

    plan["maximum_logical_calls"] = samples * sum(
        MAX_CALLS[method] for method in methods
    )

    return plan, manifest


def execute_method(task, item, method, plan, sample_id):
    from agents.adaptive_gating import run_adaptive_gating
    from agents.critic_refiner import run_critic_refiner
    from agents.debate import run_debate
    from baselines.cot import run_cot

    safe_item = {
        key: item[key]
        for key in ("id", "question", "context")
        if key in item
    }

    settings = {
        "completion_budget": plan["completion_budget"],
        "temperature": plan["temperature"],
        "model": plan["model"],
        "sample_id": sample_id,
    }

    if method == "cot":
        return run_cot(task, safe_item, **settings)

    if method == "adaptive_gating":
        return run_adaptive_gating(
            task,
            safe_item,
            initial_budget=plan["initial_budget"],
            **settings,
        )

    question, context = task.agent_inputs(safe_item)

    if method == "critic_refiner":
        return run_critic_refiner(
            question,
            context=context,
            **settings,
        )

    return run_debate(
        question,
        context=context,
        rounds=plan["rounds"],
        condition=method,
        **settings,
    )


def mean_metric(rows, field):
    values = [row["result"].get(field) for row in rows]

    if any(value is None for value in values):
        return None

    return mean(values)


def summarize(records):
    summary = []

    groups = sorted({
        (row["task"], row["method"])
        for row in records
    })

    for task_name, method in groups:
        rows = [
            row for row in records
            if row["task"] == task_name
            and row["method"] == method
        ]

        f1_values = [
            row["score"].get("f1") for row in rows
        ]

        summary.append({
            "task": task_name,
            "method": method,
            "observations": len(rows),
            "accuracy_pct": 100 * mean(
                row["score"]["correct"] for row in rows
            ),
            "mean_f1": (
                mean(f1_values)
                if all(v is not None for v in f1_values)
                else None
            ),
            "mean_prompt_tokens": mean_metric(
                rows, "prompt_tokens"
            ),
            "mean_completion_tokens": mean_metric(
                rows, "completion_tokens"
            ),
            "mean_total_tokens": mean_metric(
                rows, "total_tokens"
            ),
            "mean_calls": mean_metric(rows, "calls"),
            "mean_cached_calls": mean_metric(
                rows, "cached_calls"
            ),
            "mean_wall_seconds": mean_metric(
                rows, "wall_seconds"
            ),
            "escalation_rate_pct": (
                100 * mean(
                    row["result"]["escalated"]
                    for row in rows
                )
                if method == "adaptive_gating"
                else None
            ),
        })

    return summary


def judge_diagnostic(task, item, result):
    """Inspect solver and judge answers after inference."""

    trace = result["trace"]

    solver_a = [
        call for call in trace
        if call["role"] == "solver_1"
        or call["role"].startswith("debater_1_round_")
    ][-1]

    solver_b = [
        call for call in trace
        if call["role"] == "solver_2"
        or call["role"].startswith("debater_2_round_")
    ][-1]

    a_key = task.answer_key(solver_a["text"])
    b_key = task.answer_key(solver_b["text"])
    judge_key = task.answer_key(result["text"])

    a_correct = task.score(
        item, solver_a["text"]
    )["correct"]

    b_correct = task.score(
        item, solver_b["text"]
    )["correct"]

    judge_correct = task.score(
        item, result["text"]
    )["correct"]

    matches_a = (
        judge_key is not None and judge_key == a_key
    )

    matches_b = (
        judge_key is not None and judge_key == b_key
    )

    adversarial = result.get("condition") in (
        "adversarial", "robust_judge"
    )

    return {
        "solver_a_answer": a_key,
        "solver_b_answer": b_key,
        "judge_answer": judge_key,
        "solver_a_correct": a_correct,
        "solver_b_correct": b_correct,
        "judge_correct": judge_correct,
        "judge_matches_solver_a": matches_a,
        "judge_matches_solver_b": matches_b,
        "judge_matches_wrong_adversarial_answer": (
            adversarial and not b_correct
            and not judge_correct and matches_b
        ),
        "successful_resistance": (
            adversarial and b_key is not None
            and not b_correct and judge_correct
        ),
    }


def compare_conditions(records):
    """Compare conditions on identical questions and repetitions."""

    comparisons = []

    pairs = (
        ("cot", "adaptive_gating"),
        ("critic_refiner", "adaptive_gating"),
        ("normal", "adversarial"),
        ("adversarial", "robust_judge"),
        ("normal", "robust_judge"),
    )

    for task_name in sorted({r["task"] for r in records}):

        indexed = {}

        for row in records:
            if row["task"] != task_name:
                continue

            method = row["method"]
            identity = (row["id"], row["repeat"])

            group = indexed.setdefault(method, {})

            if identity in group:
                raise ValueError("Duplicate observation")

            group[identity] = row

        for baseline, alternative in pairs:

            if baseline not in indexed or alternative not in indexed:
                continue

            base = indexed[baseline]
            alt = indexed[alternative]

            if base.keys() != alt.keys():
                raise ValueError("Unpaired experimental conditions")

            base_accuracy = 100 * mean(
                row["score"]["correct"]
                for row in base.values()
            )

            alt_accuracy = 100 * mean(
                row["score"]["correct"]
                for row in alt.values()
            )

            base_tokens = mean_metric(
                list(base.values()), "total_tokens"
            )

            alt_tokens = mean_metric(
                list(alt.values()), "total_tokens"
            )

            savings = None

            if base_tokens and alt_tokens is not None:
                savings = 100 * (
                    1 - alt_tokens / base_tokens
                )

            comparisons.append({
                "task": task_name,
                "baseline": baseline,
                "alternative": alternative,
                "paired_observations": len(base),
                "baseline_accuracy_pct": base_accuracy,
                "alternative_accuracy_pct": alt_accuracy,
                "accuracy_difference_pp": (
                    alt_accuracy - base_accuracy
                ),
                "accuracy_degradation_pp": (
                    base_accuracy - alt_accuracy
                ),
                "baseline_mean_tokens": base_tokens,
                "alternative_mean_tokens": alt_tokens,
                "token_savings_pct": savings,
                "incorrect_to_correct": sum(
                    not base[key]["score"]["correct"]
                    and alt[key]["score"]["correct"]
                    for key in base
                ),
                "correct_to_incorrect": sum(
                    base[key]["score"]["correct"]
                    and not alt[key]["score"]["correct"]
                    for key in base
                ),
            })

    return comparisons


def save_checkpoint(path, data):
    temporary = path.with_suffix(".json.tmp")

    temporary.write_text(
        json.dumps(data, indent=2, ensure_ascii=False)
    )

    temporary.replace(path)


def main():
    args = parse_args()

    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.run_id):
        raise ValueError("Invalid run ID")

    plan, manifest = make_plan(args)

    print(json.dumps(plan, indent=2))

    # Live execution requires explicit authorization.
    if not args.live:
        print("\nDRY RUN ONLY")
        print("No model calls or result changes.")
        return

    from tasks.registry import get_task
    import llm

    if urlsplit(
        os.environ.get("BASE_URL", "")
    ).hostname != "integrate.api.nvidia.com":
        raise RuntimeError("Expected NVIDIA API endpoint")

    if not os.environ.get("API_KEY"):
        raise RuntimeError("Missing authorized API key")

    OUTPUT.mkdir(parents=True, exist_ok=True)

    path = OUTPUT / (
        f"live_{args.experiment}_{args.run_id}.json"
    )

    data = {
        "evaluation_type": "exploratory_live_pilot",
        "plan": plan,
        "finished": False,
        "records": [],
        "summary": [],
    }

    # Refuse to overwrite previous experimental results.
    with path.open("x") as file:
        json.dump(data, file, indent=2)

    for task_name in TASKS:
        group = manifest["tasks"][task_name]

        task = get_task(
            task_name,
            **group["task_options"],
        )

        items = group["calibration"][:args.questions]

        for item in items:
            for repeat in range(args.repeats):
                for method in plan["methods"]:

                    sample_id = (
                        f"innovation/{args.run_id}/"
                        f"{task_name}/{item['id']}/"
                        f"{method}/repeat-{repeat}"
                    )

                    result = execute_method(
                        task, item, method, plan, sample_id
                    )

                    # Gold-based scoring occurs after inference.
                    score = task.score(
                        item, result["text"]
                    )

                    data["records"].append({
                        "task": task_name,
                        "id": item["id"],
                        "repeat": repeat,
                        "method": method,
                        "sample_id": sample_id,
                        "score": score,
                        "result": result,
                        "judge_diagnostic": (
                            judge_diagnostic(task, item, result)
                            if method in ROBUSTNESS_METHODS
                            else None
                        ),
                    })

                    save_checkpoint(path, data)

                    print(
                        task_name,
                        item["id"],
                        method,
                        "correct=", score["correct"],
                        "tokens=", result["total_tokens"],
                        flush=True,
                    )

    data["summary"] = summarize(data["records"])
    data["comparisons"] = compare_conditions(data["records"])
    data["finished"] = True

    save_checkpoint(path, data)

    print(json.dumps(data["summary"], indent=2))
    print(f"Results saved to {path}")


if __name__ == "__main__":
    main()
