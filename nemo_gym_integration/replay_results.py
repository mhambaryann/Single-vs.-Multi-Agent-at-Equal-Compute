"""Replay completed experiments through NeMo Gym verification."""

import argparse
import csv
import json
import math
from pathlib import Path
from collections import Counter
from unittest.mock import MagicMock

from fastapi.testclient import TestClient
from nemo_gym.server_utils import ServerClient

from nemo_gym_integration.smoke_verify import make_payload
from nemo_gym_integration.resources_servers.equal_compute.app import (
    EqualComputeResourcesServer,
    EqualComputeResourcesServerConfig,
)


def main():

    parser = argparse.ArgumentParser()
    parser.add_argument("files", nargs="+", type=Path)
    args = parser.parse_args()

    config = EqualComputeResourcesServerConfig(
        host="127.0.0.1",
        port=8080,
        entrypoint="",
        name="equal_compute",
    )

    server = EqualComputeResourcesServer(
        config=config,
        server_client=MagicMock(spec=ServerClient),
    )

    records = []
    counts = Counter()

    with TestClient(server.setup_webserver()) as client:

        for path in sorted(set(args.files)):

            data = json.loads(path.read_text())
            summary = data["summary"]

            if not summary.get("finished"):
                print("Skipping unfinished:", path.name)
                continue

            task = summary["task"]
            method = summary["method"]

            if task not in ("math", "hotpotqa"):
                continue

            for row in data["runs"]:

                response = client.post(
                    "/verify",
                    json=make_payload(
                        task,
                        str(row["gold"]),
                        row["text"],
                    ),
                )

                response.raise_for_status()
                result = response.json()

                correct_match = (
                    bool(row["correct"])
                    == result["correct"]
                )

                reward_match = (
                    result["reward"]
                    == float(row["correct"])
                )

                prediction_match = (
                    row.get("predicted")
                    == result.get("predicted")
                )

                original_f1 = row.get("f1")

                f1_match = (
                    original_f1 is None
                    or (
                        result.get("f1") is not None
                        and math.isclose(
                            original_f1,
                            result["f1"],
                            abs_tol=0.0001,
                        )
                    )
                )

                agreement = all([
                    correct_match,
                    reward_match,
                    prediction_match,
                    f1_match,
                ])

                counts["verified"] += 1
                counts["matched"] += int(agreement)

                records.append({
                    "file": path.name,
                    "task": task,
                    "method": method,
                    "id": row["id"],
                    "repeat": row.get("repeat", 0),
                    "original_prediction": row.get("predicted"),
                    "gym_prediction": result.get("predicted"),
                    "original_correct": row["correct"],
                    "gym_correct": result["correct"],
                    "gym_reward": result["reward"],
                    "original_f1": original_f1,
                    "gym_f1": result.get("f1"),
                    "agreement": agreement,
                })

            print(
                task, "|", method,
                "| replayed:", len(data["runs"]),
                flush=True,
            )

    if not records:
        raise SystemExit("No completed observations found.")

    out = Path("results/nemo_gym")
    out.mkdir(parents=True, exist_ok=True)

    with (out / "verification_replay.csv").open(
        "w", newline=""
    ) as f:
        writer = csv.DictWriter(
            f, fieldnames=list(records[0])
        )
        writer.writeheader()
        writer.writerows(records)

    report = {
        "verified_observations": counts["verified"],
        "matching_observations": counts["matched"],
        "mismatches": counts["verified"] - counts["matched"],
        "agreement_rate": (
            counts["matched"] / counts["verified"]
        ),
        "tasks": sorted({r["task"] for r in records}),
        "methods": sorted({r["method"] for r in records}),
    }

    (out / "verification_summary.json").write_text(
        json.dumps(report, indent=2)
    )

    print("\nNeMo Gym verification summary")
    print(json.dumps(report, indent=2))
    print("Saved:", out)


if __name__ == "__main__":
    main()
