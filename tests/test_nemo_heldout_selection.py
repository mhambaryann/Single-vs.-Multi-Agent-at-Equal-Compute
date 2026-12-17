"""Offline tests for the held-out checkpoint selection used by NeMo Gym replay.

Runs in the primary environment; NeMo Gym itself is not required.
"""
import hashlib
import json

import pytest

from nemo_gym_integration import heldout_selection as sel
from tests.test_analyze_heldout import campaign, write  # noqa: F401  (fixture)


def test_complete_batch_selected(campaign):
    s = sel.select(campaign)
    assert s["complete_batches"] == 1 and s["included_observations"] == 300
    assert len(s["files"]) == 12
    assert sum(f["rows"] for f in s["files"]) == 300
    assert {(f["task"], f["method"]) for f in s["files"]} == {
        (t, m) for t in ("math", "hotpotqa") for m in sel_methods()
    }
    for f in s["files"]:
        raw = open(f["path"], "rb").read()
        assert hashlib.sha256(raw).hexdigest() == f["sha256"]
    json.dumps(s)  # must be JSON-serialisable for the subprocess hand-off


def sel_methods():
    from scripts.analyze_heldout import METHODS
    return METHODS


def test_partial_batch_not_selected(campaign):
    path = campaign / "heldout/batch_01/hotpotqa/debate/run.json"
    d = json.loads(path.read_text())
    d["runs"].pop()
    d["summary"].update(finished=False, runs=24)
    write(path, d)
    s = sel.select(campaign)
    assert s["files"] == [] and s["included_observations"] == 0
    assert s["saved_observations_in_scan"] == 299


def test_invalid_snapshot_rejected(campaign):
    path = campaign / "heldout/batch_01/math/cot/run.json"
    d = json.loads(path.read_text())
    d["runs"][0]["gold"] = "tampered"
    write(path, d)
    with pytest.raises(ValueError, match="Reference answer mismatch"):
        sel.select(campaign)
