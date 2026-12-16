"""Run one method on one task and save accuracy, tokens, model calls and wall-clock time.

Every method gets the same items (same task, seed and slice), the same
completion budget and the same answer-format instruction, so results are
directly comparable. Results go to results/runs/<date>_<task>_<method config>.json
and are re-saved after every item, so a crash keeps everything done so far
(and the model-call cache makes a re-run cheap).

Examples (from the project root):
  python run_experiment.py --task gsm8k --method cot --n 20
  python run_experiment.py --task math --method self_consistency --k 5 --n 50
  python run_experiment.py --task math --method best_of_n --k 5 --n 50
  python run_experiment.py --task hotpotqa --method debate --rounds 1 --n 20
  python run_experiment.py --task hotpotqa --method orchestrator --workers 3
  python run_experiment.py --task math --method critic_refiner --strictness strict
"""

from __future__ import annotations

import os
import argparse
import hashlib
import json
import subprocess
import time
from datetime import datetime
from pathlib import Path

from agents.critic_refiner import run_critic_refiner
from agents.debate import run_debate
from agents.orchestrator import run_orchestrator
from baselines.best_of_n import run_best_of_n
from baselines.cot import run_cot
from baselines.self_consistency import run_self_consistency
from tasks.registry import TASK_NAMES, Task, get_task

ROOT = Path(__file__).resolve().parent
RUNS_DIR = ROOT / "results" / "runs"

METHODS = ("cot", "self_consistency", "best_of_n", "debate", "orchestrator", "critic_refiner")

# Sampling methods need temperature > 0; the rest default to greedy decoding.
DEFAULT_TEMPERATURE = {
    "cot": 0.0,
    "self_consistency": 0.7,
    "best_of_n": 0.7,
    "debate": 0.0,
    "orchestrator": 0.0,
    "critic_refiner": 0.0,
}

DEFAULT_OPTIONS = {
    "k": 5,
    "verifier_share": 0.25,
    "rounds": 1,
    "workers": 2,
    "concurrency": 2,
    "strictness": "standard",
    "role_models": None,
}

# Fields every method returns (agents.common.summarize_run); everything else is method-specific.
STANDARD_FIELDS = {
    "method", "text", "prompt_tokens", "completion_tokens", "total_tokens",
    "completion_budget", "calls", "cached_calls", "wall_seconds", "trace",
}


def run_method(
    method: str,
    task: Task,
    item: dict,
    *,
    budget: int,
    sample_id: int | str,
    temperature: float,
    model: str | None,
    options: dict,
) -> dict:
    """Run one method on one item and return its result dict."""
    common = {"completion_budget": budget, "sample_id": sample_id, "temperature": temperature, "model": model}

    if method == "cot":
        return run_cot(task, item, **common)
    if method == "self_consistency":
        return run_self_consistency(task, item, n=options["k"], **common)
    if method == "best_of_n":
        return run_best_of_n(task, item, n=options["k"], verifier_share=options["verifier_share"], **common)


    question, context = task.agent_inputs(item)

    common["role_models"] = options.get("role_models")

    if method == "debate":
        return run_debate(
            question,
            context=context,
            rounds=options["rounds"],
            **common,
        )

    if method == "orchestrator":
        return run_orchestrator(
            question,
            context=context,
            n_workers=options["workers"],
            max_concurrency=options["concurrency"],
            **common,
        )

    if method == "critic_refiner":
        return run_critic_refiner(
            question,
            context=context,
            critic_strictness=options["strictness"],
            **common,
        )

    raise ValueError(
        f"Unknown method {method!r}. "
        f"Choose from {', '.join(METHODS)}."
    )




def method_config(method: str, options: dict) -> dict:
    """The options that matter for this method."""

    keys = {
        "self_consistency": ("k",),
        "best_of_n": ("k", "verifier_share"),
        "debate": ("rounds",),
        "orchestrator": ("workers", "concurrency"),
        "critic_refiner": ("strictness",),
    }.get(method, ())

    config = {key: options[key] for key in keys}

    if method in (
        "debate",
        "orchestrator",
        "critic_refiner",
    ) and options.get("role_models"):
        config["role_models"] = options["role_models"]

    return config


def config_label(method: str, options: dict, budget: int) -> str:
    """Short and filesystem-safe experiment label."""

    short = {
        "k": "k",
        "verifier_share": "v",
        "rounds": "r",
        "workers": "w",
        "concurrency": "c",
        "strictness": "",
    }

    config = method_config(method, options)

    parts = [method]

    for key, value in config.items():
        if key == "role_models":
            encoded = json.dumps(
                value, sort_keys=True
            ).encode("utf-8")

            digest = hashlib.sha256(
                encoded
            ).hexdigest()[:12]

            parts.append(f"mixed-{digest}")
        else:
            parts.append(f"{short[key]}{value}")

    return "-".join(parts + [f"b{budget}"])


def _git_commit() -> str | None:
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                             capture_output=True, text=True, timeout=10)
        return out.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def _sum(rows: list[dict], key: str) -> int:
    return sum(row[key] or 0 for row in rows)


def summarize(rows: list[dict], header: dict, wall_clock_seconds: float, finished: bool) -> dict:
    """Accuracy and cost over all finished runs."""
    n = len(rows)
    summary = dict(header)
    summary.update({
        "finished": finished,
        "runs": n,
        "accuracy": sum(row["correct"] for row in rows) / n if n else 0.0,
        "no_answer": sum(row["predicted"] is None for row in rows),
        "cut_off_calls": sum(row["cut_off_calls"] for row in rows),
        "runs_with_cut_off_calls": sum(row["cut_off_calls"] > 0 for row in rows),
        "prompt_tokens": _sum(rows, "prompt_tokens"),
        "completion_tokens": _sum(rows, "completion_tokens"),
        "total_tokens": _sum(rows, "prompt_tokens") + _sum(rows, "completion_tokens"),
        "mean_total_tokens_per_run": (_sum(rows, "prompt_tokens") + _sum(rows, "completion_tokens")) / n if n else 0.0,
        "runs_missing_token_counts": sum(row["total_tokens"] is None for row in rows),
        "calls": _sum(rows, "calls"),
        "cached_calls": _sum(rows, "cached_calls"),
        "wall_clock_seconds": round(wall_clock_seconds, 2),
        "models": sorted({call["model"] for row in rows for call in row["trace"]}),
    })
    if rows and "f1" in rows[0]:
        summary["mean_f1"] = sum(row["f1"] for row in rows) / n
    return summary


def run_experiment(
    task: Task,
    method: str,
    *,
    n: int = 20,
    offset: int = 0,
    seed: int = 0,
    repeats: int = 1,
    budget: int = 3000,
    temperature: float | None = None,
    model: str | None = None,
    options: dict | None = None,
    items: list[dict] | None = None,
    out_dir: Path = RUNS_DIR,
    verbose: bool = True,
    resume_path: Path | None = None,
    sample_namespace: str | None = None,
) -> tuple[dict, Path]:
    """Run method on n items (repeats times each) and save the results. Returns (summary, path).

    Items are items[offset:offset + n] of the task's fixed evaluation pool
    (task.load_items(task.pool_size, seed)), so every method sees the same items.
    Pass items to skip loading the dataset (used by the tests).
    """
    if method not in METHODS:
        raise ValueError(f"Unknown method {method!r}. Choose from {', '.join(METHODS)}.")
    if repeats < 1:
        raise ValueError("repeats must be at least 1.")
    options = {**DEFAULT_OPTIONS, **(options or {})}
    if temperature is None:
        temperature = DEFAULT_TEMPERATURE[method]
    if repeats > 1 and temperature == 0.0 and verbose:
        print("warning: repeats > 1 with temperature 0 gives (nearly) identical repeats")

    if items is None:
        if offset + n > task.pool_size:
            raise ValueError(f"offset + n = {offset + n} is more than the {task.pool_size}-item pool.")
        items = task.load_items(task.pool_size, seed)[offset:offset + n]

    items_sha256 = hashlib.sha256(
        json.dumps(
            items,
            sort_keys=True,
            ensure_ascii=False,
            default=str,
        ).encode("utf-8")
    ).hexdigest()

    provider_fingerprint = hashlib.sha256(
        os.environ.get("BASE_URL", "").encode("utf-8")
    ).hexdigest()

    run_date = datetime.now().astimezone()
    header = {
        "run_date": run_date.isoformat(timespec="seconds"),
        "task": task.name,
        "task_options": task.options,
        "method": method,
        "config": method_config(method, options),
        "completion_budget": budget,
        "temperature": temperature,
        "model_override": model,
        "seed": seed,
        "offset": offset,
        "n_items": len(items),
        "repeats": repeats,
        "git_commit": _git_commit(),
        "items_sha256": items_sha256,
        "resolved_model": model or os.environ.get("MODEL_ID"),
        "provider_fingerprint": provider_fingerprint,
        "sample_namespace": sample_namespace,
    }
    rows: list[dict] = []
    previous_seconds = 0.0

    expected_keys = [
        (item["id"], repeat)
        for item in items
        for repeat in range(repeats)
    ]

    if len(set(expected_keys)) != len(expected_keys):
        raise ValueError("Evaluation items must have unique IDs.")

    if resume_path is not None:
        path = Path(resume_path)

        if not path.is_file():
            raise FileNotFoundError(
                f"Resume file does not exist: {path}"
            )

        saved = json.loads(path.read_text(encoding="utf-8"))
        old_header = saved["summary"]

        mismatches = [
            key
            for key, value in header.items()
            if key != "run_date"
            and old_header.get(key) != value
        ]

        if mismatches:
            raise ValueError(
                "Resume configuration mismatch: "
                + ", ".join(mismatches)
            )

        rows = saved["runs"]

        saved_keys = [
            (row["id"], row["repeat"])
            for row in rows
        ]

        if saved_keys != expected_keys[:len(rows)]:
            raise ValueError(
                "Saved observations do not match "
                "the expected evaluation sequence."
            )

        header["run_date"] = old_header["run_date"]

        previous_seconds = float(
            old_header.get("wall_clock_seconds", 0)
        )

        if old_header.get("finished"):
            if len(rows) != len(expected_keys):
                raise ValueError(
                    "Finished experiment has missing observations."
                )

            if verbose:
                print("Experiment is already complete.")
                print_summary(old_header, path)

            return old_header, path

        if verbose:
            print(
                f"Resuming {path.name}: "
                f"{len(rows)}/{len(expected_keys)} "
                "observations already completed."
            )

    else:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        timestamp = run_date.strftime("%Y%m%d-%H%M%S-%f")

        path = out_dir / (
            f"{timestamp}_{task.name}_"
            f"{config_label(method, options, budget)}.json"
        )

    completed = {
        (row["id"], row["repeat"])
        for row in rows
    }

    start = time.perf_counter()

    def save(finished: bool) -> dict:
        elapsed = (
            previous_seconds
            + time.perf_counter()
            - start
        )

        summary = summarize(
            rows, header, elapsed, finished
        )

        temporary_path = path.with_suffix(".json.tmp")

        temporary_path.write_text(
            json.dumps(
                {"summary": summary, "runs": rows},
                indent=1,
                ensure_ascii=False,
                default=str,
            ),
            encoding="utf-8",
        )

        temporary_path.replace(path)

        return summary

    total = len(expected_keys)

    save(finished=False)
    if verbose:
        print(f"Checkpoint: {path}", flush=True)

    for item in items:
        for repeat in range(repeats):

            if (item["id"], repeat) in completed:
                continue

            sample_id = repeat

            if sample_namespace is not None:
                sample_id = (
                    f"{sample_namespace}/"
                    f"{item['id']}/{repeat}"
                )

            result = run_method(
                method,
                task,
                item,
                budget=budget,
                sample_id=sample_id,
                temperature=temperature,
                model=model,
                options=options,
            )
            graded = task.score(item, result["text"])
            row = {"id": item["id"], "repeat": repeat, "gold": item["gold"], **graded}
            row.update({key: result[key] for key in (
                "prompt_tokens", "completion_tokens", "total_tokens", "calls", "cached_calls", "wall_seconds")})
            row["cut_off_calls"] = sum(call.get("finish_reason") == "length" for call in result["trace"])
            row["details"] = {key: value for key, value in result.items() if key not in STANDARD_FIELDS}
            row["text"] = result["text"]
            row["trace"] = result["trace"]
            rows.append(row)
            save(finished=False)
            if verbose:
                f1_text = f" f1={row['f1']:.2f}" if "f1" in row else ""
                f1_text += f" cut_off={row['cut_off_calls']}" if row["cut_off_calls"] else ""
                print(f"[{len(rows)}/{total}] {item['id']} r{repeat}: gold={item['gold']!r} "
                      f"pred={row['predicted']!r} {'OK' if row['correct'] else 'WRONG'}{f1_text} "
                      f"tokens={row['total_tokens']} calls={row['calls']}")

    summary = save(finished=True)
    if verbose:
        print_summary(summary, path)
    return summary, path


def print_summary(summary: dict, path: Path) -> None:
    correct = round(summary["accuracy"] * summary["runs"])
    print(f"\nrun date: {summary['run_date']}   task: {summary['task']}   method: {summary['method']} "
          f"{summary['config']}   models: {', '.join(summary['models'])}")
    print(f"accuracy: {summary['accuracy']:.1%} ({correct}/{summary['runs']}), "
          f"no answer extracted: {summary['no_answer']}, "
          f"cut off by max_tokens: {summary['cut_off_calls']} call(s) in {summary['runs_with_cut_off_calls']} run(s)"
          + (f", mean F1: {summary['mean_f1']:.3f}" if "mean_f1" in summary else ""))
    print(f"total tokens: {summary['total_tokens']} (prompt {summary['prompt_tokens']}, "
          f"completion {summary['completion_tokens']}), {summary['mean_total_tokens_per_run']:.0f} per run")
    print(f"calls: {summary['calls']} ({summary['cached_calls']} cached)   "
          f"wall-clock: {summary['wall_clock_seconds']:.1f}s")
    print(f"saved: {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--task", required=True, choices=TASK_NAMES)
    parser.add_argument("--method", required=True, choices=METHODS)
    parser.add_argument("--n", type=int, default=20, help="number of items (default 20)")
    parser.add_argument("--offset", type=int, default=0, help="first item in the evaluation pool (default 0)")
    parser.add_argument("--seed", type=int, default=0, help="seed that fixes the evaluation pool (default 0)")
    parser.add_argument("--repeats", type=int, default=1, help="independent runs per item (default 1)")
    parser.add_argument("--budget", type=int, default=3000, help="completion-token budget per run (default 3000)")
    parser.add_argument("--temperature", type=float, help="default: 0.7 for self_consistency/best_of_n, else 0")
    parser.add_argument("--model", help="model ID override (default: MODEL_ID from .env)")
    parser.add_argument("--min-level", type=int, default=3, choices=range(1, 6),
                        help="math only: lowest MATH difficulty level (default 3)")
    parser.add_argument("--k", type=int, default=DEFAULT_OPTIONS["k"], help="samples for self_consistency/best_of_n")
    parser.add_argument("--verifier-share", type=float, default=DEFAULT_OPTIONS["verifier_share"],
                        help="best_of_n: share of the budget for verifier calls")
    parser.add_argument("--rounds", type=int, default=DEFAULT_OPTIONS["rounds"], help="debate rounds")
    parser.add_argument("--workers", type=int, default=DEFAULT_OPTIONS["workers"], help="orchestrator workers")
    parser.add_argument("--concurrency", type=int, default=DEFAULT_OPTIONS["concurrency"], choices=(1, 2),
                        help="orchestrator: workers run in parallel (1 or 2)")
    parser.add_argument("--strictness", default=DEFAULT_OPTIONS["strictness"],
                        choices=("lenient", "standard", "strict"), help="critic_refiner: critic strictness")

    parser.add_argument(
        "--role-models",
        type=json.loads,
        default=None,
        help="JSON mapping of agent roles to model IDs",
    )

    parser.add_argument(
        "--resume",
        type=Path,
        default=None,
        help="Path to an interrupted experiment JSON file",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=RUNS_DIR,
        help="Directory for experiment results",
    )
    parser.add_argument(
        "--sample-namespace",
        default=None,
        help="Unique namespace for independent experiment samples",
    )

    args = parser.parse_args()

    if args.role_models is not None:
        if args.method not in (
            "debate",
            "orchestrator",
            "critic_refiner",
        ):
            parser.error(
                "--role-models requires a multi-agent method"
            )

        if not isinstance(args.role_models, dict) or not all(
            isinstance(role, str)
            and role.strip()
            and isinstance(model_id, str)
            and model_id.strip()
            for role, model_id in args.role_models.items()
        ):
            parser.error(
                "--role-models must map role names to model IDs"
            )


    run_experiment(
        get_task(args.task, min_level=args.min_level),
        args.method,
        n=args.n,
        offset=args.offset,
        seed=args.seed,
        repeats=args.repeats,
        budget=args.budget,
        temperature=args.temperature,
        model=args.model,
        resume_path=args.resume,
        out_dir=args.out_dir,
        sample_namespace=args.sample_namespace,
        options={
            "k": args.k,
            "verifier_share": args.verifier_share,
            "rounds": args.rounds,
            "workers": args.workers,
            "concurrency": args.concurrency,
            "strictness": args.strictness,
            "role_models": args.role_models,
        },

    )


if __name__ == "__main__":
    main()
