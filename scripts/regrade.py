"""Re-grade saved experiment results with the current grader. No model calls.

Use it after a grader fix: every saved reply is graded again, the summary's
accuracy, no-answer count and mean F1 are updated, and the file records when
it was re-graded and which grades changed.

Usage (from the project root):
  python -m scripts.regrade results/runs/<file>.json [more files ...]
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

from tasks.registry import get_task


def regrade(path: Path) -> list[tuple[str, int, bool, bool]]:
    """Re-grade one results file in place. Returns (id, repeat, old correct, new correct) for changed runs."""
    data = json.loads(path.read_text(encoding="utf-8"))
    summary, runs = data["summary"], data["runs"]
    if not summary.get("finished", False):
        raise ValueError(f"{path} is from a run that has not finished; re-grade it when it is done.")

    task = get_task(summary["task"], **summary.get("task_options", {}))
    changed = []
    for run in runs:
        graded = task.score({"gold": run["gold"]}, run["text"])
        if graded["correct"] != run["correct"]:
            changed.append((run["id"], run["repeat"], run["correct"], graded["correct"]))
        run.update(graded)

    n = len(runs)
    summary["accuracy"] = sum(run["correct"] for run in runs) / n if n else 0.0
    summary["no_answer"] = sum(run["predicted"] is None for run in runs)
    if runs and "f1" in runs[0]:
        summary["mean_f1"] = sum(run["f1"] for run in runs) / n
    summary.setdefault("regrades", []).append({
        "date": datetime.now().astimezone().isoformat(timespec="seconds"),
        "changed": [{"id": i, "repeat": r, "was": old, "now": new} for i, r, old, new in changed],
    })
    path.write_text(json.dumps(data, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    return changed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("files", nargs="+", type=Path, help="results/runs/*.json files")
    args = parser.parse_args()

    for path in args.files:
        changed = regrade(path)
        summary = json.loads(path.read_text(encoding="utf-8"))["summary"]
        print(f"{path.name}: accuracy {summary['accuracy']:.1%}, no answer {summary['no_answer']}, "
              f"{len(changed)} grade(s) changed")
        for item_id, repeat, old, new in changed:
            print(f"  {item_id} r{repeat}: {'correct' if old else 'wrong'} -> {'correct' if new else 'wrong'}")


if __name__ == "__main__":
    main()
