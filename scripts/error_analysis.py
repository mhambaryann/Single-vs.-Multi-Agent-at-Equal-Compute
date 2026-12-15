"""Analyze failure modes and token usage in completed experiments."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path


def classify(row):
    """Classify observable answer outcomes."""

    if row["correct"]:
        return "correct"

    predicted = row.get("predicted")
    truncated = (row.get("cut_off_calls") or 0) > 0

    if predicted is None or not str(predicted).strip():
        if truncated:
            return "missing_answer_with_truncation"
        return "missing_answer_without_truncation"

    if (row.get("f1") or 0) > 0:
        return "partial_match"

    return "incorrect_answer"


def write_csv(path, rows):
    if not rows:
        return

    fields = list(dict.fromkeys(
        key for row in rows for key in row
    ))

    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def analyze(files, output):

    output.mkdir(parents=True, exist_ok=True)

    summaries = []
    errors = []
    roles = []

    for path in sorted(set(files)):

        try:
            data = json.loads(path.read_text())
        except (OSError, ValueError):
            print(f"Skipping unreadable file: {path.name}")
            continue

        summary = data.get("summary", {})
        rows = data.get("runs", [])

        if not summary.get("finished") or not rows:
            print(f"Skipping unfinished run: {path.name}")
            continue

        outcomes = Counter()
        role_calls = Counter()
        role_cutoffs = Counter()
        role_unknown = Counter()

        verifier_failures = 0
        planner_fallbacks = 0

        known_cutoffs = 0
        cutoff_rows = 0
        known_calls = 0

        identity = {
            "file": path.name,
            "task": summary.get("task"),
            "method": summary.get("method"),
            "models": json.dumps(summary.get("models")),
            "budget": summary.get("completion_budget"),
            "config": json.dumps(
                summary.get("config", {}),
                sort_keys=True,
            ),
            "seed": summary.get("seed"),
            "offset": summary.get("offset"),
        }

        for row in rows:

            category = classify(row)
            outcomes[category] += 1

            details = row.get("details") or {}

            verifier_failures += (
                details.get("verifier_parse_failures") or 0
            )

            planner_fallbacks += int(
                bool(details.get("planner_fallback"))
            )

            if row.get("cut_off_calls") is not None:
                cutoff_rows += 1
                known_cutoffs += row["cut_off_calls"]
                known_calls += row.get("calls") or 0

            for call in row.get("trace") or []:

                role = call.get("role", "unknown")
                role_calls[role] += 1

                reason = call.get("finish_reason")

                if reason == "length":
                    role_cutoffs[role] += 1
                elif reason is None:
                    role_unknown[role] += 1

            if not row["correct"]:

                errors.append({
                    **identity,
                    "item_id": row.get("id"),
                    "repeat": row.get("repeat"),
                    "gold": row.get("gold"),
                    "predicted": row.get("predicted"),
                    "f1": row.get("f1"),
                    "error_category": category,
                    "cut_off_calls": row.get("cut_off_calls"),
                    "total_tokens": row.get("total_tokens"),
                    "details": json.dumps(details),
                })

        token_values = [
            row["total_tokens"]
            for row in rows
            if row.get("total_tokens") is not None
        ]

        summaries.append({
            **identity,
            "unique_items": len({
                row.get("id") for row in rows
            }),
            "runs": len(rows),
            "correct": outcomes["correct"],
            "accuracy": outcomes["correct"] / len(rows),
            "mean_total_tokens": (
                sum(token_values) / len(token_values)
                if token_values else None
            ),
            "mean_f1": summary.get("mean_f1"),
            "missing_answer_with_truncation":
                outcomes["missing_answer_with_truncation"],
            "missing_answer_without_truncation":
                outcomes["missing_answer_without_truncation"],
            "partial_matches": outcomes["partial_match"],
            "incorrect_answers": outcomes["incorrect_answer"],
            "cut_off_calls": known_cutoffs,
            "calls_with_known_cutoff_counts": known_calls,
            "runs_with_unknown_cutoff_counts":
                len(rows) - cutoff_rows,
            "cutoff_rate": (
                known_cutoffs / known_calls
                if known_calls else None
            ),
            "verifier_parse_failures": verifier_failures,
            "planner_fallbacks": planner_fallbacks,
        })

        for role, count in role_calls.items():

            known = count - role_unknown[role]

            roles.append({
                **identity,
                "role": role,
                "calls": count,
                "cut_off_calls": role_cutoffs[role],
                "unknown_finish_reason": role_unknown[role],
                "cutoff_rate": (
                    role_cutoffs[role] / known
                    if known else None
                ),
            })

        print(
            f"{summary.get('task')} | "
            f"{summary.get('method')} | "
            f"n={len(rows)} | "
            f"errors={len(rows)-outcomes['correct']} | "
            f"cut-offs={known_cutoffs}"
        )

    write_csv(output / "error_summary.csv", summaries)
    write_csv(output / "failed_items.csv", errors)
    write_csv(output / "role_truncation.csv", roles)

    print("\nCompleted experiment files:", len(summaries))
    print("Failed observations:", len(errors))
    print("Output directory:", output)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "files", nargs="*", type=Path
    )

    parser.add_argument(
        "--out", type=Path,
        default=Path("results/error_analysis"),
    )

    args = parser.parse_args()

    files = args.files or list(
        Path("results/runs").glob("*.json")
    )

    analyze(files, args.out)


if __name__ == "__main__":
    main()
