"""Consolidate the final benchmark results without new inference."""

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path("results")
OUT = ROOT / "final"
OUT.mkdir(parents=True, exist_ok=True)

math_report = json.loads(
    (ROOT / "math_combined/combined_summary.json").read_text()
)

math_files = [
    Path(name)
    for name in math_report["source_files"]
]

manifest = json.loads(
    (ROOT / "deadline/manifest.json").read_text()
)

hotpot_pilot = sorted(
    (ROOT / "runs").glob(
        "20261216-00*_hotpotqa_*-b8000.json"
    )
)

hotpot_extended = [
    Path(filename)
    for entry in manifest
    if entry["group"] == "main_hotpotqa"
    and entry["status"] == "completed"
    for filename in entry["files"]
]

hotpot_files = hotpot_pilot + hotpot_extended

files = math_files + hotpot_files

assert len(math_files) == 12
assert len(hotpot_files) == 12
assert len(set(files)) == 24

observations = 0

for path in files:
    data = json.loads(path.read_text())
    assert data["summary"]["finished"], path
    observations += len(data["runs"])

assert observations == 198

report = {
    "math_unique_questions": 11,
    "hotpotqa_unique_questions": 22,
    "total_unique_questions": 33,
    "methods": 6,
    "main_observations": observations,
    "experiment_files": list(map(str, files)),
    "math_grading": "corrected fraction normalization",
    "includes_calibration_questions": True,
    "successful_retry": math_report["successful_retry"],
    "token_matching_tolerance": 0.10,
}

(OUT / "evaluation_manifest.json").write_text(
    json.dumps(report, indent=2)
)

print("Final experiment files:", len(files), flush=True)
print("Total observations:", observations, flush=True)

print("\nGenerating final error analysis...", flush=True)

subprocess.run([
    sys.executable,
    "-m", "scripts.error_analysis",
    *map(str, files),
    "--out", "results/final/error_analysis",
], check=True)

print("\nGenerating final NeMo Gym replay...", flush=True)

gym_python = Path.home() / "nemo-gym-env/bin/python"

subprocess.run([
    str(gym_python),
    "-m", "nemo_gym_integration.replay_results",
    *map(str, files),
], check=True)

verification = json.loads(
    (ROOT / "nemo_gym/verification_summary.json").read_text()
)

assert verification["verified_observations"] == 198

(OUT / "nemo_verification_summary.json").write_text(
    json.dumps(verification, indent=2)
)

print("\nFINAL CONSOLIDATION COMPLETE")
print(json.dumps(report, indent=2))
print("\nNeMo Gym verification:")
print(json.dumps(verification, indent=2))
