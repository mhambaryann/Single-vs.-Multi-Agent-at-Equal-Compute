"""Validate and analyze the corrected MATH evaluation."""

import json
import subprocess
import sys
from pathlib import Path
from statistics import mean

from scripts.token_matching import load_conditions


def main():

    root = Path("results/math_regraded")

    methods = {
        "cot",
        "self_consistency",
        "best_of_n",
        "debate",
        "orchestrator",
        "critic_refiner",
    }

    pilot = [
        root / "20261215-235700_math_cot-b8000.json",
        *sorted(root.glob(
            "20261216-00*_math_*-b8000.json"
        )),
    ]

    manifest = json.loads(
        Path("results/deadline/manifest.json").read_text()
    )

    extended = [
        root / Path(filename).name
        for entry in manifest
        if entry["group"] == "main_math"
        and entry["status"] == "completed"
        for filename in entry["files"]
    ]

    # Successful retry of the failed Critic-Refiner run.
    retry = root / (
        "20261216-023054_math_"
        "critic_refiner-standard-b8000.json"
    )

    extended.append(retry)

    assert len(pilot) == 6
    assert len(extended) == 6

    batch_ids = []

    for files, expected_n in (
        (pilot, 3),
        (extended, 8),
    ):
        conditions = load_conditions(files)

        assert len(conditions) == 6
        assert {k[4] for k in conditions} == methods
        assert len({k[:4] for k in conditions}) == 1

        item_sets = [
            set(rows) for rows in conditions.values()
        ]

        assert all(
            len(items) == expected_n
            for items in item_sets
        )

        assert all(
            items == item_sets[0]
            for items in item_sets
        )

        batch_ids.append({
            item_id for item_id, repeat in item_sets[0]
        })

    assert not batch_ids[0] & batch_ids[1]

    files = pilot + extended

    assert len(set(files)) == 12

    conditions = load_conditions(files)

    assert len(conditions) == 6
    assert len({k[:4] for k in conditions}) == 1
    assert {k[4] for k in conditions} == methods

    item_sets = [
        set(rows) for rows in conditions.values()
    ]

    assert all(len(items) == 11 for items in item_sets)
    assert all(
        items == item_sets[0] for items in item_sets
    )

    print("\nFINAL CORRECTED MATH RESULTS")
    print("=" * 75)

    records = []

    for key, rows in sorted(
        conditions.items(),
        key=lambda pair: pair[0][4],
    ):
        values = list(rows.values())

        accuracy = mean(
            int(r["correct"]) for r in values
        )

        tokens = mean(
            r["total_tokens"] for r in values
        )

        record = {
            "method": key[4],
            "questions": len(values),
            "correct": sum(
                int(r["correct"]) for r in values
            ),
            "accuracy": accuracy,
            "mean_total_tokens": tokens,
            "temperature": key[7],
        }

        records.append(record)

        print(
            f"{key[4]:20s} | "
            f"n={len(values):2d} | "
            f"accuracy={accuracy:.1%} | "
            f"tokens={tokens:,.0f}"
        )

    out = Path("results/math_combined")
    out.mkdir(parents=True, exist_ok=True)

    report = {
        "unique_questions": 11,
        "methods": 6,
        "observations": 66,
        "grading": "corrected fraction normalization",
        "calibration_questions_included": 3,
        "extended_questions": 8,
        "source_files": list(map(str, files)),
        "successful_retry": str(retry),
        "results": records,
    }

    (out / "combined_summary.json").write_text(
        json.dumps(report, indent=2)
    )

    print("\nAll configuration and alignment checks passed.")

    subprocess.run([
        sys.executable,
        "-m", "scripts.analyze",
        *map(str, files),
        "--out", str(out),
    ], check=True)

    subprocess.run([
        sys.executable,
        "-m", "scripts.token_matching",
        *map(str, files),
        "--tolerance", "0.10",
        "--out", "results/token_matching_math",
    ], check=True)

    print("\nFinal MATH analysis completed.")
    print("Unique questions: 11")
    print("Observations: 66")


if __name__ == "__main__":
    main()
