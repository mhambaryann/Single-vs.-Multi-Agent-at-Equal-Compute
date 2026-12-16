"""Freeze token-based budget choices and run the held-out repeated benchmark.

From the repo root: python -m scripts.run_heldout_evaluation --dry-run
Then: python -u -m scripts.run_heldout_evaluation --batches 6
Use the same command to resume; --batches is a cumulative prefix, not extra batches.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
from urllib.parse import urlsplit

from run_experiment import METHODS, run_experiment
from tasks.registry import get_task
from scripts.calibrate_budgets import (
    OUT, MANIFEST, MODEL, TEMPERATURE, OPTIONS, SINGLE, MULTI,
    MAX_CALLS, TOLERANCE, load_manifest,
)

TASKS = ("math", "hotpotqa")
BATCH_SIZE = 5
REPEATS = 5
CALIBRATION_CSV = OUT / "calibration_summary.csv"
PLAN_PATH = OUT / "heldout_plan.json"
RUN_DIR = OUT / "heldout"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def choose_budgets(rows, task):
    """Enumerate one budget per method; use only token costs, never accuracy."""
    costs = {m: {} for m in METHODS}
    for row in rows:
        if row["task"] != task:
            continue
        if int(row["missing_token_counts"]) != 0:
            continue
        if int(row["items"]) != 5:
            raise ValueError(f"Incomplete calibration for {task}: {row}")
        method, budget = row["method"], int(row["budget"])
        tokens = float(row["mean_total_tokens"])
        if not math.isfinite(tokens) or tokens <= 0:
            raise ValueError(f"Invalid token cost for {task}/{method}/b{budget}")
        if budget in costs[method]:
            raise ValueError(f"Duplicate calibration: {task}/{method}/b{budget}")
        costs[method][budget] = tokens
    if any(set(costs[m]) != {4000, 8000} for m in METHODS):
        raise ValueError(f"Need both complete calibration budgets for all methods: {task}")

    best = None
    for combo in itertools.product(*(sorted(costs[m]) for m in METHODS)):
        budgets = dict(zip(METHODS, combo))
        tokens = {m: costs[m][budgets[m]] for m in METHODS}
        pairs = [
            {"single": s, "multi": m,
             "relative_gap": abs(tokens[m] - tokens[s]) / tokens[s]}
            for s in SINGLE for m in MULTI
        ]
        matched = [p for p in pairs if p["relative_gap"] <= TOLERANCE]
        nearest = [min(p["relative_gap"] for p in pairs if p["multi"] == m)
                   for m in MULTI]
        # Prioritize covering multi-agent designs, then distinct baselines,
        # then total matched pairs, then smaller gaps and smaller budgets.
        rank = (len({p["multi"] for p in matched}),
                len({p["single"] for p in matched}), len(matched),
                -sum(nearest), -sum(p["relative_gap"] for p in pairs),
                -sum(combo))
        if best is None or rank > best[0]:
            best = (rank, {"budgets": budgets, "calibration_mean_tokens": tokens,
                           "calibration_pairs": pairs,
                           "calibration_matches": len(matched)})
    return best[1]


def make_plan(manifest):
    with CALIBRATION_CSV.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    if len(rows) != 24:
        raise ValueError("Expected the 24 completed calibration configurations.")
    if any(len(manifest["tasks"][t]["evaluation"]) != 30 for t in TASKS):
        raise ValueError("Expected the fixed 30 held-out items per task.")
    return {
        "dataset_sha256": digest(MANIFEST),
        "calibration_sha256": digest(CALIBRATION_CSV),
        "selection_rule": "maximize matched multi-agent methods, then matched single-agent methods, then matched pairs; minimize nearest multi-agent gaps, all gaps, then total budget; no accuracy used",
        "model": MODEL, "temperature": TEMPERATURE, "options": OPTIONS,
        "tolerance": TOLERANCE, "seed": manifest["seed"],
        "batch_size": BATCH_SIZE, "repeats": REPEATS,
        "tasks": {t: choose_budgets(rows, t) for t in TASKS},
    }


def print_plan(plan, batches):
    for task in TASKS:
        p = plan["tasks"][task]
        print(f"\n{task}: frozen budgets selected without accuracy")
        for method in METHODS:
            print(f"  {method:18s} b{p['budgets'][method]}  calibration tokens={p['calibration_mean_tokens'][method]:,.0f}")
        print("  Candidate matched pairs in selected configuration:")
        for pair in sorted(p["calibration_pairs"], key=lambda p: p["relative_gap"]):
            if pair["relative_gap"] <= TOLERANCE:
                print(f"    {pair['single']} vs {pair['multi']}: {pair['relative_gap']:.1%}")
        print(f"  {p['calibration_matches']}/9 pairs within tolerance (calibration only)")
    n = batches * BATCH_SIZE * len(TASKS)
    print(f"\nTarget: {batches} cumulative batches, {n} unique questions, "
          f"{n * REPEATS * len(METHODS)} observations, "
          f"up to {n * REPEATS * sum(MAX_CALLS[m] for m in METHODS)} logical calls.")


def save_plan(plan):
    OUT.mkdir(parents=True, exist_ok=True)
    tmp = PLAN_PATH.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    tmp.replace(PLAN_PATH)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batches", type=int, choices=range(1, 7), default=6)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    manifest = load_manifest()
    plan = make_plan(manifest)
    if PLAN_PATH.exists() and json.loads(PLAN_PATH.read_text(encoding="utf-8")) != plan:
        raise RuntimeError("Existing held-out plan differs. Do not overwrite or mix conditions.")
    if RUN_DIR.exists() and not PLAN_PATH.exists() and any(RUN_DIR.rglob("*.json")):
        raise RuntimeError("Held-out checkpoints exist without their frozen plan.")
    print_plan(plan, args.batches)
    if args.dry_run:
        print("Dry run only: no model calls or result changes.")
        return
    if urlsplit(os.environ.get("BASE_URL", "")).hostname != "integrate.api.nvidia.com":
        raise RuntimeError("Expected NVIDIA endpoint in .env.")
    if not os.environ.get("API_KEY"):
        raise RuntimeError("Configure an authorized NVIDIA API key in .env.")
    if not PLAN_PATH.exists():
        save_plan(plan)
    for batch in range(args.batches):
        start = batch * BATCH_SIZE
        for name in TASKS:
            group = manifest["tasks"][name]
            task = get_task(name, min_level=group["task_options"].get("min_level", 3))
            items = group["evaluation"][start:start + BATCH_SIZE]
            for method in METHODS:
                budget = plan["tasks"][name]["budgets"][method]
                folder = RUN_DIR / f"batch_{batch + 1:02d}" / name / method
                checkpoints = sorted(folder.glob("*.json"))
                if len(checkpoints) > 1:
                    raise RuntimeError(f"Multiple checkpoints in {folder}; resolve before continuing.")
                print(f"\nBatch {batch + 1}/{args.batches} | {name} | {method} | b{budget}", flush=True)
                summary, path = run_experiment(
                    task, method, items=items, n=len(items), offset=start,
                    seed=manifest["seed"], repeats=REPEATS, budget=budget,
                    temperature=TEMPERATURE, model=MODEL, options=OPTIONS,
                    out_dir=folder, resume_path=checkpoints[0] if checkpoints else None,
                    sample_namespace=f"heldout-v1/{name}/{method}/b{budget}",
                )
                if not summary["finished"] or summary["runs"] != len(items) * REPEATS:
                    raise RuntimeError(f"Incomplete job: {path}")
        print(f"\nCOMPLETE BATCH {batch + 1}: all six methods, both tasks, five repeats each.", flush=True)
    print(f"\nFinished target prefix of {args.batches} batches. Raw results: {RUN_DIR}")


if __name__ == "__main__":
    main()
