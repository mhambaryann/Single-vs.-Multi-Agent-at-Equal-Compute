"""Select the held-out checkpoints that NeMo Gym replay may verify.

Runs in the PRIMARY project environment (Python 3.13), not the NeMo Gym one.
It reuses scripts.analyze_heldout.load_campaign, so the replay covers exactly
the contiguous, fully balanced batch prefix that enters the statistical
analysis: partial batches and unfinished jobs are excluded, and an invalid
snapshot (changed manifest, mixed commits, bad repeat sequence ...) is rejected.

Usage (prints JSON on stdout):
    .venv/bin/python -m nemo_gym_integration.heldout_selection SOURCE [--max-batches N]
where SOURCE is a fixed snapshot of results/finalization.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from scripts.analyze_heldout import load_campaign


def select(source, max_batches=6):
    source = Path(source).resolve()
    _, _, coverage = load_campaign(source, max_batches)
    files = [
        {"path": str(source / job["path"]), "sha256": job["sha256"],
         "batch": batch["batch"], "task": job["task"], "method": job["method"],
         "rows": job["rows"]}
        for batch in coverage["batches"] if batch["included"]
        for job in batch["jobs"]
    ]
    return {
        "source": str(source),
        "complete_batches": coverage["complete_batches"],
        "included_questions": coverage["included_questions"],
        "included_observations": coverage["included_observations"],
        "saved_observations_in_scan": coverage["saved_observations_in_scan"],
        "git_commits": coverage["git_commits"],
        "dataset_sha256": coverage["dataset_sha256"],
        "plan_sha256": coverage["plan_sha256"],
        "files": files,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--max-batches", type=int, choices=range(1, 7), default=6)
    args = parser.parse_args()
    print(json.dumps(select(args.source, args.max_batches)))


if __name__ == "__main__":
    main()
