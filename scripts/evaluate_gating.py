
"""Offline evaluation of adaptive gating using saved responses."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from statistics import mean

from agents.adaptive_gating import gating_reasons
from tasks.registry import get_task


MANIFEST = Path("results/final/evaluation_manifest.json")
OUTPUT = Path("results/innovation")

METHODS = ("cot", "critic_refiner", "adaptive_gating")

COST_FIELDS = (
    "prompt_tokens",
    "completion_tokens",
    "total_tokens",
    "calls",
    "cached_calls",
    "wall_seconds",
)


def load_pairs():
    """Load and validate compatible historical experiment batches."""

    manifest = json.loads(MANIFEST.read_text())
    batches = {}

    for filename in manifest["experiment_files"]:
        path = Path(filename)
        data = json.loads(path.read_text())
        summary = data["summary"]

        method = summary["method"]

        if method not in ("cot", "critic_refiner"):
            continue

        if not summary["finished"]:
            raise ValueError(f"Incomplete experiment: {path}")

        if method == "critic_refiner":
            if summary["config"].get("strictness") != "standard":
                raise ValueError(f"Unexpected critic configuration: {path}")

        signature = {
            key: summary[key]
            for key in (
                "task",
                "task_options",
                "models",
                "model_override",
                "temperature",
                "completion_budget",
                "seed",
                "offset",
                "n_items",
                "repeats",
                "git_commit",
            )
        }

        batch_key = json.dumps(signature, sort_keys=True)
        batch = batches.setdefault(batch_key, {})

        if method in batch:
            raise ValueError(f"Duplicate experiment: {path}")

        records = {}

        for run in data["runs"]:
            key = (run["id"], run["repeat"])

            if key in records:
                raise ValueError(f"Duplicate observation: {key}")

            records[key] = run

        expected = summary["n_items"] * summary["repeats"]

        if len(records) != expected:
            raise ValueError(f"Unexpected observation count: {path}")

        batch[method] = (path, records)

    seen = set()
    dataset_settings = {}

    for batch_key, batch in batches.items():
        config = json.loads(batch_key)
        task_name = config["task"]

        if set(batch) != {"cot", "critic_refiner"}:
            raise ValueError(f"Unmatched experiment batch: {config}")

        settings = {
            key: config[key]
            for key in (
                "task_options", "models", "temperature",
                "completion_budget",
            )
        }

        if task_name in dataset_settings:
            if dataset_settings[task_name] != settings:
                raise ValueError("Incompatible dataset configurations")

        dataset_settings[task_name] = settings

        cot_path, cot_runs = batch["cot"]
        critic_path, critic_runs = batch["critic_refiner"]

        if cot_runs.keys() != critic_runs.keys():
            raise ValueError(f"Question mismatch: {cot_path}")

        task = get_task(task_name, **config["task_options"])

        for key in sorted(cot_runs):
            identity = (task_name, *key)

            if identity in seen:
                raise ValueError(f"Duplicate paired observation: {identity}")

            seen.add(identity)

            yield (
                task, config, cot_runs[key], critic_runs[key],
                str(cot_path), str(critic_path),
            )


def combine_costs(*runs):
    """Account for every executed stage without treating missing usage as zero."""

    costs = {}

    for field in COST_FIELDS:
        values = [run[field] for run in runs]

        costs[field] = (
            None if any(value is None for value in values)
            else sum(values)
        )

    return costs


def evaluate():
    """Simulate the escalation policy without making API calls."""

    predictions = []

    for task, config, cot, critic, cot_path, critic_path in load_pairs():

        if len(cot["trace"]) != 1:
            raise ValueError("Expected one initial CoT call")

        if cot["trace"][0].get("finish_reason") is None:
            raise ValueError("Missing CoT termination metadata")

        # Decision uses observable information only.
        reasons = gating_reasons(
            task,
            {
                "text": cot["text"],
                "trace": cot["trace"],
            },
        )

        escalated = bool(reasons)
        selected = critic if escalated else cot

        # Reference answers are checked only after the decision.
        if cot["gold"] != critic["gold"]:
            raise ValueError(f"Reference mismatch: {cot['id']}")

        for method in METHODS:

            if method == "cot":
                response = cot
                stages = (cot,)

            elif method == "critic_refiner":
                response = critic
                stages = (critic,)

            else:
                response = selected
                stages = (cot, critic) if escalated else (cot,)

            predictions.append({
                "task": config["task"],
                "id": cot["id"],
                "repeat": cot["repeat"],
                "method": method,
                "model": config["models"],
                "gold": cot["gold"],
                "predicted": response["predicted"],
                "text": response["text"],
                "correct": response["correct"],
                "f1": response.get("f1"),
                "escalated": (
                    escalated if method == "adaptive_gating" else None
                ),
                "escalation_reasons": (
                    reasons if method == "adaptive_gating" else []
                ),
                "allocated_completion_budget": (
                    config["completion_budget"] * len(stages)
                ),
                "cot_source": cot_path,
                "critic_source": critic_path,
                **combine_costs(*stages),
            })

    return predictions


def mean_field(rows, field):
    values = [row[field] for row in rows]

    if any(value is None for value in values):
        return None

    return mean(values)


def summarize(predictions):
    results = []

    for task_name in sorted({r["task"] for r in predictions}):

        dataset = [r for r in predictions if r["task"] == task_name]

        cot = [r for r in dataset if r["method"] == "cot"]
        critic = [r for r in dataset if r["method"] == "critic_refiner"]

        cot_accuracy = mean(r["correct"] for r in cot) * 100
        critic_accuracy = mean(r["correct"] for r in critic) * 100
        critic_tokens = mean_field(critic, "total_tokens")

        for method in METHODS:
            rows = [r for r in dataset if r["method"] == method]

            accuracy = mean(r["correct"] for r in rows) * 100
            tokens = mean_field(rows, "total_tokens")

            savings = None

            if tokens is not None and critic_tokens:
                savings = 100 * (1 - tokens / critic_tokens)

            results.append({
                "task": task_name,
                "method": method,
                "observations": len(rows),
                "accuracy_pct": accuracy,
                "mean_f1": mean_field(rows, "f1"),
                "mean_prompt_tokens": mean_field(rows, "prompt_tokens"),
                "mean_completion_tokens": mean_field(rows, "completion_tokens"),
                "mean_total_tokens": tokens,
                "mean_calls": mean_field(rows, "calls"),
                "mean_cached_calls": mean_field(rows, "cached_calls"),
                "mean_simulated_wall_seconds": mean_field(rows, "wall_seconds"),
                "escalation_rate_pct": (
                    100 * mean(r["escalated"] for r in rows)
                    if method == "adaptive_gating" else None
                ),
                "token_savings_pct_vs_critic": savings,
                "accuracy_difference_pp_vs_cot": accuracy - cot_accuracy,
                "accuracy_difference_pp_vs_critic": accuracy - critic_accuracy,
            })

    return results


def plot_comparison(summary):
    """Plot historical accuracy versus mean total tokens."""

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = {
        "cot": "Chain-of-Thought",
        "critic_refiner": "Critic-Refiner",
        "adaptive_gating": "Adaptive Gating",
    }

    colors = {
        "cot": "#427eaa",
        "critic_refiner": "#e0a12b",
        "adaptive_gating": "#159b9c",
    }

    markers = {
        "cot": "o",
        "critic_refiner": "s",
        "adaptive_gating": "D",
    }

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    for ax, task_name in zip(axes, ["hotpotqa", "math"]):

        rows = [
            row for row in summary
            if row["task"] == task_name
        ]

        for row in rows:
            method = row["method"]

            ax.scatter(
                row["mean_total_tokens"],
                row["accuracy_pct"],
                color=colors[method],
                marker=markers[method],
                s=110,
                label=labels[method],
            )

            ax.annotate(
                f"{row['accuracy_pct']:.1f}%",
                (
                    row["mean_total_tokens"],
                    row["accuracy_pct"],
                ),
                xytext=(0, 10),
                textcoords="offset points",
                ha="center",
            )

        ax.set_title(
            "HotpotQA (n=22)"
            if task_name == "hotpotqa"
            else "MATH-500 (n=11)"
        )

        ax.set_xlabel("Mean total tokens per question")
        ax.set_ylabel("Accuracy (%)")
        ax.set_ylim(0, 105)
        ax.grid(alpha=0.25)
        ax.legend(loc="lower right", fontsize=9)

    fig.suptitle(
        "Adaptive Gating: Historical Offline Evaluation",
        fontsize=14,
        fontweight="bold",
    )

    fig.text(
        0.5, 0.02,
        "Historical stages have separate completion budgets. "
        "Not a shared-budget live evaluation.",
        ha="center",
        fontsize=9,
    )

    fig.tight_layout(rect=[0, 0.07, 1, 0.93])

    fig.savefig(
        OUTPUT / "gating_comparison.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)


def main():
    predictions = evaluate()

    if not predictions:
        raise ValueError("No compatible historical observations found")

    summary = summarize(predictions)

    OUTPUT.mkdir(parents=True, exist_ok=True)

    with (OUTPUT / "gating_predictions.json").open("w") as file:
        json.dump({
            "evaluation_type": "historical_offline_simulation",
            "limitation": (
                "Each historical stage has its own completion budget. "
                "This is not a shared-budget live evaluation."
            ),
            "predictions": predictions,
        }, file, indent=2)

    with (OUTPUT / "gating_summary.csv").open("w", newline="") as file:
        writer = csv.DictWriter(
        file,
        fieldnames=list(summary[0]),
        lineterminator="\n",
    )
        writer.writeheader()
        writer.writerows(summary)

    print("\nOFFLINE ADAPTIVE GATING EVALUATION")
    print("No live API calls were made.\n")

    for row in summary:
        print(
            f"{row['task']:10s} | "
            f"{row['method']:17s} | "
            f"n={row['observations']:2d} | "
            f"accuracy={row['accuracy_pct']:.2f}% | "
            f"tokens={row['mean_total_tokens']} | "
            f"escalation={row['escalation_rate_pct']}%"
        )

    plot_comparison(summary)

    print(f"\nResults saved to {OUTPUT}")


if __name__ == "__main__":
    main()
