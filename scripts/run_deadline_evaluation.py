"""Time-limited benchmark evaluation and ablation experiments."""

import json
import subprocess
import sys
import time
from pathlib import Path

MODEL = "nvidia/nemotron-3.5-lightning-30b-a3b"
ULTRA = "nvidia/nemotron-3-ultra-550b-a55b"

TIME_LIMIT = 120 * 60

METHODS = [
    "cot",
    "self_consistency",
    "best_of_n",
    "debate",
    "orchestrator",
    "critic_refiner",
]

DEFAULTS = {
    "k": 3,
    "verifier-share": 0.4,
    "rounds": 1,
    "workers": 2,
    "concurrency": 1,
    "strictness": "standard",
}

RUNS = Path("results/runs")
OUT = Path("results/deadline")
OUT.mkdir(parents=True, exist_ok=True)

started = time.monotonic()
manifest = []


def remaining():
    return TIME_LIMIT - (time.monotonic() - started)


def run(group, task, method, n, offset,
        budget=8000, **overrides):

    if remaining() < 60:
        print("Time limit reached.", flush=True)
        return

    options = DEFAULTS.copy()
    options.update(overrides)

    command = [
        sys.executable, "-u", "run_experiment.py",
        "--task", task,
        "--method", method,
        "--n", str(n),
        "--offset", str(offset),
        "--seed", "0",
        "--budget", str(budget),
        "--model", MODEL,
    ]

    if task == "math":
        command += ["--min-level", "3"]

    for key, value in options.items():
        command += [
            f"--{key}",
            json.dumps(value) if isinstance(value, dict)
            else str(value),
        ]

    print("\n" + "=" * 65, flush=True)
    print(f"{group}: {task} / {method}", flush=True)
    print(f"Remaining: {remaining()/60:.1f} minutes",
          flush=True)
    print("=" * 65, flush=True)

    before = set(RUNS.glob("*.json"))

    try:
        result = subprocess.run(
            command,
            timeout=max(1, remaining()),
        )
        status = (
            "completed" if result.returncode == 0
            else "failed"
        )
    except subprocess.TimeoutExpired:
        status = "time_limit"

    after = set(RUNS.glob("*.json"))

    manifest.append({
        "group": group,
        "task": task,
        "method": method,
        "n": n,
        "offset": offset,
        "budget": budget,
        "options": options,
        "status": status,
        "files": sorted(str(p) for p in after - before),
    })

    (OUT / "manifest.json").write_text(
        json.dumps(manifest, indent=2)
    )

    print(f"Status: {status}", flush=True)


# PHASE 1: Larger HotpotQA evaluation
for method in METHODS:
    run("main_hotpotqa", "hotpotqa",
        method, n=12, offset=30)


# PHASE 2: Larger MATH evaluation
for method in METHODS:
    run("main_math", "math",
        method, n=8, offset=23)


# PHASE 3: Controlled ablations

run("ablation", "hotpotqa",
    "self_consistency", n=10, offset=20, k=5)

run("ablation", "hotpotqa",
    "debate", n=3, offset=20, rounds=2)

run("ablation", "hotpotqa",
    "critic_refiner", n=3, offset=20,
    strictness="strict")

run("ablation", "hotpotqa",
    "orchestrator", n=3, offset=20,
    workers=3)

run("ablation", "hotpotqa",
    "best_of_n", n=3, offset=20,
    **{"verifier-share": 0.25})

run("ablation", "hotpotqa",
    "debate", n=3, offset=20,
    **{"role-models": {"judge": ULTRA}})


# PHASE 4: Generate separate analysis reports

for group in ["main_hotpotqa", "main_math", "ablation"]:

    files = [
        filename
        for entry in manifest
        if entry["group"] == group
        and entry["status"] == "completed"
        for filename in entry["files"]
    ]

    if files:
        subprocess.run([
            sys.executable,
            "-m", "scripts.analyze",
            *files,
            "--out", str(OUT / group),
        ])


print("\n" + "=" * 65)
print("DEADLINE EVALUATION FINISHED")
print(f"Elapsed: {(time.monotonic()-started)/60:.1f} minutes")
print(f"Results: {OUT}")
print("=" * 65)
