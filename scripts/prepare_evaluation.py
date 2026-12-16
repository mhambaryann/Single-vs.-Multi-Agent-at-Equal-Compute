
"""Prepare disjoint calibration and held-out evaluation datasets."""

import json
from pathlib import Path

from tasks.registry import get_task


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUT = RESULTS / "finalization"

SEED = 0
N_CALIBRATION = 5
N_EVALUATION = 30

TASKS = ("math", "hotpotqa")


def collect_used_ids():
    """Collect question IDs from previous experiments."""

    used = {name: set() for name in TASKS}

    for path in RESULTS.rglob("*.json"):
        try:
            data = json.loads(
                path.read_text(encoding="utf-8")
            )
        except (OSError, json.JSONDecodeError):
            continue

        if not isinstance(data, dict):
            continue

        summary = data.get("summary", {})

        if not isinstance(summary, dict):
            continue

        task_name = summary.get("task")

        if task_name not in used:
            continue

        for row in data.get("runs", []):
            if isinstance(row, dict) and "id" in row:
                used[task_name].add(row["id"])

    return used


def prepare_datasets():

    used = collect_used_ids()

    manifest = {
        "seed": SEED,
        "calibration_items_per_task": N_CALIBRATION,
        "evaluation_items_per_task": N_EVALUATION,
        "tasks": {},
    }

    OUT.mkdir(parents=True, exist_ok=True)

    for name in TASKS:

        task = get_task(name, min_level=3)

        pool = task.load_items(
            task.pool_size,
            SEED,
        )

        # Exclude previously requested experimental slices,
        # including questions in interrupted runs.
        if name == "math":

            used[name].update(
                item["id"] for item in pool[:31]
            )

            hard_task = get_task("math", min_level=5)

            hard_pool = hard_task.load_items(
                hard_task.pool_size,
                SEED,
            )

            used[name].update(
                item["id"] for item in hard_pool[:20]
            )

        else:

            used[name].update(
                item["id"] for item in pool[:42]
            )

        unused = [
            item for item in pool
            if item["id"] not in used[name]
        ]

        required = N_CALIBRATION + N_EVALUATION

        if len(unused) < required:
            raise RuntimeError(
                f"{name}: insufficient unused questions."
            )

        calibration = unused[:N_CALIBRATION]

        evaluation = unused[
            N_CALIBRATION:required
        ]

        calibration_ids = {
            item["id"] for item in calibration
        }

        evaluation_ids = {
            item["id"] for item in evaluation
        }

        assert len(calibration_ids) == N_CALIBRATION
        assert len(evaluation_ids) == N_EVALUATION

        assert not calibration_ids & evaluation_ids
        assert not calibration_ids & used[name]
        assert not evaluation_ids & used[name]

        manifest["tasks"][name] = {
            "task_options": task.options,
            "pool_size": len(pool),
            "excluded_ids": sorted(used[name]),
            "calibration": calibration,
            "evaluation": evaluation,
        }

        print("\n" + "=" * 50)
        print(f"Task: {name}")
        print(f"Pool size: {len(pool)}")
        print(f"Excluded IDs: {len(used[name])}")
        print(f"Unused questions: {len(unused)}")
        print(f"Calibration questions: {len(calibration)}")
        print(f"Evaluation questions: {len(evaluation)}")
        print("Calibration/evaluation overlap: 0")
        print("Historical question overlap: 0")

    path = OUT / "dataset_manifest.json"

    path.write_text(
        json.dumps(
            manifest,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print("\nDataset preparation complete.")
    print(f"Manifest saved to: {path}")


if __name__ == "__main__":
    prepare_datasets()
