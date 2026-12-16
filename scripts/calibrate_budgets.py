"""Calibrate realized token consumption on a fixed, disjoint question set.

Run from the repository root: python -m scripts.calibrate_budgets
Use --dry-run for an offline plan. Rerun the same command to resume.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
from urllib.parse import urlsplit

from run_experiment import METHODS, run_experiment
from tasks.registry import get_task

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "finalization"
MANIFEST = OUT / "dataset_manifest.json"
MODEL = "nvidia/nemotron-3.5-lightning-30b-a3b"
TEMPERATURE = 0.7
TOLERANCE = 0.10
OPTIONS = {
    "k": 3, "verifier_share": 0.4, "rounds": 1,
    "workers": 2, "concurrency": 1, "strictness": "standard",
    "role_models": None,
}
SINGLE = ("cot", "self_consistency", "best_of_n")
MULTI = ("debate", "orchestrator", "critic_refiner")
MAX_CALLS = {"cot": 1, "self_consistency": 3, "best_of_n": 6,
             "debate": 5, "orchestrator": 4, "critic_refiner": 3}


def load_manifest():
    data = json.loads(MANIFEST.read_text(encoding="utf-8"))
    for name in ("math", "hotpotqa"):
        group = data["tasks"][name]
        calibration = [x["id"] for x in group["calibration"]]
        evaluation = [x["id"] for x in group["evaluation"]]
        assert len(calibration) == len(set(calibration)) == data["calibration_items_per_task"]
        assert len(evaluation) == len(set(evaluation)) == data["evaluation_items_per_task"]
        assert not set(calibration) & set(evaluation)
        assert not (set(calibration) | set(evaluation)) & set(group["excluded_ids"])
    return data


def write_csv(path, rows, fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".csv.tmp")
    with tmp.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def summarize_checkpoint(name, method, budget, path):
    data = json.loads(path.read_text(encoding="utf-8"))
    rows = data["runs"]
    missing = sum(r.get("total_tokens") is None for r in rows)
    # Never count missing usage as zero. Incomplete token data cannot establish a match.
    mean = None if missing or not rows else sum(r["total_tokens"] for r in rows) / len(rows)
    return {
        "task": name, "method": method, "budget": budget,
        "items": len(rows), "mean_total_tokens": mean,
        "missing_token_counts": missing,
        "cut_off_calls": sum(r["cut_off_calls"] for r in rows),
        "calls": sum(r["calls"] for r in rows),
        "file": str(path.relative_to(ROOT)),
    }


def compare(rows):
    pairs = []
    for s in rows:
        if s["method"] not in SINGLE or not s["mean_total_tokens"]:
            continue
        for m in rows:
            if (m["method"] not in MULTI or m["task"] != s["task"]
                    or m["mean_total_tokens"] is None):
                continue
            gap = abs(m["mean_total_tokens"] - s["mean_total_tokens"]) / s["mean_total_tokens"]
            pairs.append({
                "task": s["task"], "single_method": s["method"],
                "single_budget": s["budget"], "single_tokens": s["mean_total_tokens"],
                "multi_method": m["method"], "multi_budget": m["budget"],
                "multi_tokens": m["mean_total_tokens"], "relative_gap": gap,
                "within_10_percent": gap <= TOLERANCE,
            })
    return sorted(pairs, key=lambda p: (p["task"], p["relative_gap"], p["single_method"], p["multi_method"]))


SUMMARY_FIELDS = ["task", "method", "budget", "items", "mean_total_tokens",
                  "missing_token_counts", "cut_off_calls", "calls", "file"]
PAIR_FIELDS = ["task", "single_method", "single_budget", "single_tokens",
               "multi_method", "multi_budget", "multi_tokens", "relative_gap", "within_10_percent"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--budgets", nargs="+", type=int, default=[4000, 8000])
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    budgets = sorted(set(args.budgets))
    if any(b < 1000 for b in budgets):
        parser.error("Use completion budgets of at least 1000 tokens.")
    manifest = load_manifest()
    jobs = [(name, method, budget) for budget in budgets
            for name in ("math", "hotpotqa") for method in METHODS]
    observations = sum(len(manifest["tasks"][n]["calibration"]) for n, _, _ in jobs)
    upper_calls = sum(len(manifest["tasks"][n]["calibration"]) * MAX_CALLS[m] for n, m, _ in jobs)
    print(f"Calibration jobs: {len(jobs)}; observations: {observations}; logical calls at most: {upper_calls}", flush=True)
    print(f"Model: {MODEL}; temperature: {TEMPERATURE}; budgets: {budgets}", flush=True)
    print("Held-out questions will NOT be passed to any model.", flush=True)
    if args.dry_run:
        for name, method, budget in jobs:
            print(f"  {name:9s} {method:18s} budget={budget}")
        return
    if urlsplit(os.environ.get("BASE_URL", "")).hostname != "integrate.api.nvidia.com":
        raise RuntimeError("Expected the NVIDIA API endpoint in .env.")
    if not os.environ.get("API_KEY"):
        raise RuntimeError("Configure an authorized NVIDIA API key in .env.")
    rows = []
    for i, (name, method, budget) in enumerate(jobs, 1):
        group = manifest["tasks"][name]
        task = get_task(name, min_level=group["task_options"].get("min_level", 3))
        items = group["calibration"]
        folder = OUT / "calibration" / name / method / f"b{budget}"
        checkpoints = sorted(folder.glob("*.json"))
        if len(checkpoints) > 1:
            raise RuntimeError(f"Multiple checkpoints in {folder}; select the correct file before continuing.")
        print(f"\n[{i}/{len(jobs)}] {name} / {method} / {budget}", flush=True)
        _, path = run_experiment(
            task, method, items=items, n=len(items), seed=manifest["seed"],
            repeats=1, budget=budget, temperature=TEMPERATURE, model=MODEL,
            options=OPTIONS, out_dir=folder,
            resume_path=checkpoints[0] if checkpoints else None,
            sample_namespace=f"calibration-v1/{name}/{method}/b{budget}",
        )
        rows.append(summarize_checkpoint(name, method, budget, path))
        write_csv(OUT / "calibration_summary.csv", rows, SUMMARY_FIELDS)
        write_csv(OUT / "calibration_pairs.csv", compare(rows), PAIR_FIELDS)
    pairs = compare(rows)
    print(f"\nCalibration complete. {sum(p['within_10_percent'] for p in pairs)} of {len(pairs)} candidate pairs within 10%.")
    for name in ("math", "hotpotqa"):
        print(f"\n{name}: closest candidate pairs (selected by token gap, not accuracy)")
        for p in [x for x in pairs if x["task"] == name][:5]:
            print(f"  {p['single_method']} b{p['single_budget']} vs {p['multi_method']} b{p['multi_budget']}: {p['relative_gap']:.1%}")
    print(f"\nSummary: {OUT / 'calibration_summary.csv'}")
    print(f"Pairs: {OUT / 'calibration_pairs.csv'}")


if __name__ == "__main__":
    main()
