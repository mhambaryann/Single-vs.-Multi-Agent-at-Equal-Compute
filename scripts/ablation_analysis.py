"""Paired accuracy and token analysis of architectural ablations."""

import csv
import json
from pathlib import Path
from statistics import mean


def main():
    manifest = json.loads(
        Path("results/deadline/manifest.json").read_text()
    )

    baselines = {}

    for path in sorted(Path("results/runs").glob(
        "20261216-00*_hotpotqa_*-b8000.json"
    )):
        data = json.loads(path.read_text())
        s = data["summary"]

        if s.get("finished"):
            assert s["method"] not in baselines
            baselines[s["method"]] = data

    records = []

    for entry in manifest:
        if entry["group"] != "ablation":
            continue

        if entry["status"] != "completed":
            continue

        for filename in entry["files"]:
            data = json.loads(Path(filename).read_text())
            s = data["summary"]

            assert s.get("finished")

            method = s["method"]
            base = baselines[method]
            bs = base["summary"]

            for key in (
                "task", "task_options",
                "seed", "completion_budget",
                "temperature"
            ):
                assert bs.get(key) == s.get(key), key

            a = {
                (r["id"], r.get("repeat", 0)): r
                for r in base["runs"]
            }

            b = {
                (r["id"], r.get("repeat", 0)): r
                for r in data["runs"]
            }

            shared = sorted(a.keys() & b.keys())

            assert shared
            assert len(shared) == len(b)

            acc_a = mean(a[i]["correct"] for i in shared)
            acc_b = mean(b[i]["correct"] for i in shared)

            f1_a = mean(a[i]["f1"] for i in shared)
            f1_b = mean(b[i]["f1"] for i in shared)

            tok_a = mean(
                a[i]["total_tokens"] for i in shared
            )
            tok_b = mean(
                b[i]["total_tokens"] for i in shared
            )

            records.append({
                "method": method,
                "shared_questions": len(shared),
                "baseline_config": json.dumps(bs["config"]),
                "ablation_config": json.dumps(s["config"]),
                "baseline_models": json.dumps(bs["models"]),
                "ablation_models": json.dumps(s["models"]),
                "baseline_accuracy": round(acc_a, 4),
                "ablation_accuracy": round(acc_b, 4),
                "accuracy_change_pp": round(
                    (acc_b - acc_a) * 100, 2
                ),
                "baseline_f1": round(f1_a, 4),
                "ablation_f1": round(f1_b, 4),
                "baseline_mean_tokens": round(tok_a, 2),
                "ablation_mean_tokens": round(tok_b, 2),
                "token_change_percent": round(
                    (tok_b / tok_a - 1) * 100, 2
                ),
                "ablation_file": filename,
            })

    assert len(records) == 6, len(records)

    out = Path("results/ablation_analysis")
    out.mkdir(parents=True, exist_ok=True)

    path = out / "paired_ablations.csv"

    with path.open("w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=list(records[0])
        )
        writer.writeheader()
        writer.writerows(records)

    print("Paired ablation comparisons:", len(records))
    print("Saved:", path)
    print("Original experiment files untouched.")


if __name__ == "__main__":
    main()
