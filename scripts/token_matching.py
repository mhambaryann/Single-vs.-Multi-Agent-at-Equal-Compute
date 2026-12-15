"""Compare single-agent and multi-agent methods by actual token usage."""

import argparse
import csv
import json
from collections import defaultdict
from itertools import product
from pathlib import Path
from statistics import mean

SINGLE = {"cot", "self_consistency", "best_of_n"}
MULTI = {"debate", "orchestrator", "critic_refiner"}


def canonical(value):
    return json.dumps(value, sort_keys=True)


def load_conditions(files):
    conditions = defaultdict(dict)

    for path in sorted(set(files)):
        data = json.loads(path.read_text())
        s = data["summary"]

        if not s.get("finished"):
            continue

        key = (
            s["task"],
            canonical(s.get("task_options")),
            canonical(s.get("models")),
            s.get("seed"),
            s["method"],
            s.get("completion_budget"),
            canonical(s.get("config", {})),
            s.get("temperature"),
        )

        for row in data["runs"]:
            item = (row["id"], row.get("repeat", 0))

            if item in conditions[key]:
                raise ValueError(
                    f"Duplicate observation: {key}, {item}"
                )

            conditions[key][item] = row

    return conditions


def compare(conditions, tolerance):
    output = []

    single = [
        k for k in conditions if k[4] in SINGLE
    ]

    multi = [
        k for k in conditions if k[4] in MULTI
    ]

    for a, b in product(single, multi):

        # Same task, task options, model and seed.
        if a[:4] != b[:4]:
            continue

        left = conditions[a]
        right = conditions[b]

        shared = sorted(
            left.keys() & right.keys(),
            key=str,
        )

        by_item = defaultdict(list)

        for item in shared:
            x, y = left[item], right[item]

            if (x.get("total_tokens") is None
                    or y.get("total_tokens") is None):
                continue

            by_item[item[0]].append((x, y))

        if not by_item:
            continue

        pairs = list(by_item.values())

        tokens_a = mean(
            mean(x["total_tokens"] for x, y in group)
            for group in pairs
        )

        tokens_b = mean(
            mean(y["total_tokens"] for x, y in group)
            for group in pairs
        )

        if tokens_a <= 0:
            continue

        acc_a = mean(
            mean(int(x["correct"]) for x, y in group)
            for group in pairs
        )

        acc_b = mean(
            mean(int(y["correct"]) for x, y in group)
            for group in pairs
        )

        ratio = tokens_b / tokens_a
        gap = abs(ratio - 1)

        output.append({
            "task": a[0],
            "task_options": a[1],
            "models": a[2],
            "seed": a[3],
            "single_agent": a[4],
            "multi_agent": b[4],
            "single_budget": a[5],
            "multi_budget": b[5],
            "single_config": a[6],
            "multi_config": b[6],
            "single_temperature": a[7],
            "multi_temperature": b[7],
            "shared_items": len(pairs),
            "paired_runs": sum(map(len, pairs)),
            "single_total_runs": len(left),
            "multi_total_runs": len(right),
            "single_accuracy": round(acc_a, 4),
            "multi_accuracy": round(acc_b, 4),
            "accuracy_difference_pp":
                round((acc_b - acc_a) * 100, 2),
            "single_mean_tokens": round(tokens_a, 2),
            "multi_mean_tokens": round(tokens_b, 2),
            "token_ratio": round(ratio, 4),
            "token_gap_percent": round(gap * 100, 2),
            "within_tolerance": gap <= tolerance,
        })

    return sorted(
        output,
        key=lambda r: (
            r["task"], r["token_gap_percent"]
        ),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("files", nargs="+", type=Path)
    parser.add_argument("--tolerance", type=float,
                        default=0.10)
    parser.add_argument("--out", type=Path,
                        default=Path("results/token_matching"))

    args = parser.parse_args()

    rows = compare(
        load_conditions(args.files),
        args.tolerance,
    )

    args.out.mkdir(parents=True, exist_ok=True)

    if not rows:
        print("No comparable experiments found.")
        return

    path = args.out / "token_comparisons.csv"

    with path.open("w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=list(rows[0])
        )
        writer.writeheader()
        writer.writerows(rows)

    for r in rows:
        label = (
            "APPROXIMATE MATCH"
            if r["within_tolerance"]
            else "NOT MATCHED"
        )

        print(
            f"{r['task']} | "
            f"{r['single_agent']} vs "
            f"{r['multi_agent']} | "
            f"n={r['shared_items']} | "
            f"token gap={r['token_gap_percent']}% | "
            f"accuracy difference="
            f"{r['accuracy_difference_pp']:+.1f} pp | "
            f"{label}"
        )

    print("\nComparisons:", len(rows))
    print("Within tolerance:",
          sum(r["within_tolerance"] for r in rows))
    print("Saved:", path)


if __name__ == "__main__":
    main()
