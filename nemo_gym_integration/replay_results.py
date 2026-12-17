"""Replay completed experiments through NeMo Gym verification.

No model inference: each saved model response is posted to the /verify
endpoint of the equal_compute resources server and the NeMo Gym result is
compared with the score saved by the custom evaluation harness.

Run with the NeMo Gym interpreter from the repository root. Inputs (choose one):

  FILES ...               explicit experiment JSON files (original behaviour)
  --manifest PATH         the "experiment_files" list of an evaluation manifest,
                          e.g. results/final/evaluation_manifest.json
  --heldout-source DIR    a fixed snapshot of results/finalization; only the
                          complete, validated batch prefix is replayed (selected
                          by nemo_gym_integration.heldout_selection)

--out defaults to results/nemo_gym (the historical location). An output
directory that already holds a summary is never overwritten unless
--overwrite is given, so saved verification artifacts are preserved.
"""

import argparse
import csv
import hashlib
import json
import math
import subprocess
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import MagicMock

from fastapi.testclient import TestClient
from nemo_gym.server_utils import ServerClient

from nemo_gym_integration.smoke_verify import make_payload
from nemo_gym_integration.resources_servers.equal_compute.app import (
    PROJECT_PYTHON,
    ROOT,
    EqualComputeResourcesServer,
    EqualComputeResourcesServerConfig,
)

DEFAULT_OUT = Path("results/nemo_gym")
CSV_NAME = "verification_replay.csv"
SUMMARY_NAME = "verification_summary.json"


def sha256(raw):
    return hashlib.sha256(raw).hexdigest()


def compare(row, result):
    """Field-by-field agreement between the saved row and the NeMo Gym result."""
    original_f1 = row.get("f1")
    checks = {
        "prediction_match": row.get("predicted") == result.get("predicted"),
        "correct_match": bool(row["correct"]) == result["correct"],
        "reward_match": result["reward"] == float(row["correct"]),
        "f1_match": (
            original_f1 is None
            or (
                result.get("f1") is not None
                and math.isclose(original_f1, result["f1"], abs_tol=0.0001)
            )
        ),
    }
    return checks, all(checks.values())


def heldout_files(source, max_batches):
    """Ask the primary environment which held-out checkpoints are valid."""
    proc = subprocess.run(
        [str(PROJECT_PYTHON), "-m", "nemo_gym_integration.heldout_selection",
         str(source), "--max-batches", str(max_batches)],
        capture_output=True, text=True, cwd=ROOT, check=False,
    )
    if proc.returncode != 0:
        raise SystemExit("Held-out snapshot rejected:\n" + proc.stderr)
    return json.loads(proc.stdout)


def resolve_inputs(args):
    if sum(map(bool, (args.files, args.manifest, args.heldout_source))) != 1:
        raise SystemExit("Give exactly one of: FILES, --manifest, --heldout-source.")

    if args.heldout_source:
        selection = heldout_files(args.heldout_source, args.max_batches)
        if not selection["files"]:
            raise SystemExit(
                "No complete held-out batch in snapshot; nothing to replay."
            )
        expected = {Path(f["path"]): f["sha256"] for f in selection["files"]}
        meta = {k: v for k, v in selection.items() if k != "files"}
        meta["input_kind"] = "heldout"
        return sorted(expected), expected, meta

    if args.manifest:
        manifest = json.loads(args.manifest.read_text())
        paths = [Path(p) for p in manifest["experiment_files"]]
        return sorted(set(paths)), {}, {
            "input_kind": "manifest", "manifest": str(args.manifest),
            "manifest_sha256": sha256(args.manifest.read_bytes()),
        }

    return sorted(set(args.files)), {}, {"input_kind": "files"}


def main():

    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("files", nargs="*", type=Path)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--heldout-source", type=Path)
    parser.add_argument("--max-batches", type=int, choices=range(1, 7), default=6)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    out = args.out
    if (out / SUMMARY_NAME).exists() and not args.overwrite:
        raise SystemExit(
            f"{out / SUMMARY_NAME} already exists. Use a new --out directory "
            "(historical artifacts are preserved) or pass --overwrite."
        )
    if args.heldout_source and out.resolve().is_relative_to(
        args.heldout_source.resolve()
    ):
        raise SystemExit("--out must be outside the held-out snapshot.")

    paths, expected_sha, meta = resolve_inputs(args)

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

    started = datetime.now(timezone.utc)
    t0 = time.perf_counter()
    records = []
    counts = Counter()
    file_info = []

    with TestClient(server.setup_webserver()) as client:

        for path in paths:

            raw = path.read_bytes()
            digest = sha256(raw)
            if path in expected_sha and expected_sha[path] != digest:
                raise SystemExit(f"Checkpoint changed since validation: {path}")

            data = json.loads(raw)
            summary = data["summary"]

            if not summary.get("finished"):
                print("Skipping unfinished:", path.name)
                counts["skipped_unfinished_files"] += 1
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

                checks, agreement = compare(row, result)

                counts["verified"] += 1
                counts["matched"] += int(agreement)
                for name, ok in checks.items():
                    counts[name + "_failures"] += int(not ok)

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
                    "original_f1": row.get("f1"),
                    "gym_f1": result.get("f1"),
                    "agreement": agreement,
                    **checks,
                })

            file_info.append({
                "path": str(path), "sha256": digest, "task": task,
                "method": method, "rows": len(data["runs"]),
            })

            print(
                task, "|", method,
                "| replayed:", len(data["runs"]),
                flush=True,
            )

    if not records:
        raise SystemExit("No completed observations found.")

    out.mkdir(parents=True, exist_ok=True)

    with (out / CSV_NAME).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)

    by_task = Counter(r["task"] for r in records)
    report = {
        "verified_observations": counts["verified"],
        "matching_observations": counts["matched"],
        "mismatches": counts["verified"] - counts["matched"],
        "agreement_rate": counts["matched"] / counts["verified"],
        "tasks": sorted(by_task),
        "methods": sorted({r["method"] for r in records}),
        "observations_by_task": dict(sorted(by_task.items())),
        "field_mismatches": {
            "prediction": counts["prediction_match_failures"],
            "correct": counts["correct_match_failures"],
            "reward": counts["reward_match_failures"],
            "f1": counts["f1_match_failures"],
        },
        "reward_one_observations": sum(r["gym_reward"] == 1.0 for r in records),
        "skipped_unfinished_files": counts["skipped_unfinished_files"],
        "model_calls": 0,
        "total_tokens": 0,
        "run_date_utc": started.isoformat(timespec="seconds"),
        "wall_clock_seconds": round(time.perf_counter() - t0, 1),
        **meta,
        "files": file_info,
        "note": (
            "Scoring agreement between the NeMo Gym verifier and the custom "
            "harness (same underlying graders). It measures integration "
            "consistency, not model accuracy."
        ),
    }

    (out / SUMMARY_NAME).write_text(json.dumps(report, indent=2) + "\n")

    print("\nNeMo Gym verification summary")
    print(json.dumps(
        {k: v for k, v in report.items() if k != "files"}, indent=2
    ))
    print("Saved:", out)


if __name__ == "__main__":
    main()
