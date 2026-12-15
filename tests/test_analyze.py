"""Tests for the results analysis: bootstrap CIs, merging, paired comparison, tables and plots (no model calls)."""

import json

import pytest

from scripts.analyze import (
    analyze,
    bootstrap_mean,
    group_conditions,
    load_files,
    paired_difference,
    task_label,
)


def row(item, correct, tokens=1000, repeat=0, cut_off=0, f1=None, calls=1):
    r = {"id": item, "repeat": repeat, "correct": correct, "predicted": "x" if correct else None,
         "total_tokens": tokens, "calls": calls, "cut_off_calls": cut_off}
    if f1 is not None:
        r["f1"] = f1
    return r


def write_file(folder, name, rows, *, task="math", method="cot", config=None, budget=3000,
               model="m", finished=True, run_date="2026-12-15T10:00:00+04:00", task_options=None):
    summary = {"task": task, "method": method, "config": config or {}, "completion_budget": budget,
               "temperature": 0.0, "models": [model], "finished": finished, "run_date": run_date,
               "wall_clock_seconds": 10.0}
    if task_options is not None:
        summary["task_options"] = task_options
    path = folder / name
    path.write_text(json.dumps({"summary": summary, "runs": rows}))
    return path


# ---------------------------------------------------------------- statistics

def test_bootstrap_all_correct_has_no_width():
    rows = [row(f"i{k}", True) for k in range(10)]
    assert bootstrap_mean(rows, lambda r: 1.0 if r["correct"] else 0.0) == (1.0, 1.0, 1.0)


def test_bootstrap_interval_contains_mean_and_shrinks_with_more_items():
    small = [row(f"i{k}", k % 2 == 0) for k in range(10)]
    large = [row(f"i{k}", k % 2 == 0) for k in range(200)]
    value = lambda r: 1.0 if r["correct"] else 0.0
    mean, low, high = bootstrap_mean(small, value)
    assert mean == 0.5 and low < 0.5 < high
    _, low_l, high_l = bootstrap_mean(large, value)
    assert high_l - low_l < high - low


def test_bootstrap_is_reproducible():
    rows = [row(f"i{k}", k % 3 == 0) for k in range(30)]
    value = lambda r: 1.0 if r["correct"] else 0.0
    assert bootstrap_mean(rows, value) == bootstrap_mean(rows, value)


def test_bootstrap_keeps_repeats_of_an_item_together():
    # 2 items x 5 repeats: item a always right, item b always wrong. Resampling items
    # (not runs) gives every resample either 0, 0.5 or 1, so the CI spans [0, 1].
    rows = [row("a", True, repeat=r) for r in range(5)] + [row("b", False, repeat=r) for r in range(5)]
    mean, low, high = bootstrap_mean(rows, lambda r: 1.0 if r["correct"] else 0.0)
    assert mean == 0.5 and low == 0.0 and high == 1.0


def test_bootstrap_skips_missing_values():
    rows = [row("a", True, tokens=100), row("b", True, tokens=None)]
    assert bootstrap_mean(rows, lambda r: r["total_tokens"])[0] == 100.0


def test_paired_difference():
    better = [row(f"i{k}", True) for k in range(20)]
    base = [row(f"i{k}", k < 10) for k in range(20)] + [row("only-in-base", True)]
    result = paired_difference(better, base, lambda r: 1.0 if r["correct"] else 0.0)
    assert result["items"] == 20                       # only shared items
    assert result["difference"] == 0.5
    assert 0 < result["low"] <= result["high"]          # clearly better
    assert paired_difference(better, [row("x", True)], lambda r: 1.0) is None


# ---------------------------------------------------------------- loading and grouping

def test_unfinished_files_are_skipped_unless_asked(tmp_path):
    done = write_file(tmp_path, "a.json", [row("i1", True)])
    partial = write_file(tmp_path, "b.json", [row("i2", True)], finished=False)
    files, notes = load_files([done, partial])
    assert len(files) == 1 and "b.json" in notes[0]
    files, _ = load_files([done, partial], include_unfinished=True)
    assert len(files) == 2


def test_files_of_one_condition_are_merged_newest_wins(tmp_path):
    first = write_file(tmp_path, "1.json", [row("i1", False), row("i2", True)], run_date="2026-12-15T10:00:00+04:00")
    second = write_file(tmp_path, "2.json", [row("i1", True), row("i3", True)], run_date="2026-12-15T11:00:00+04:00")
    other_budget = write_file(tmp_path, "3.json", [row("i1", False)], budget=8000)
    files, _ = load_files([first, second, other_budget])
    conditions = group_conditions(files)
    assert len(conditions) == 2
    merged = next(c for c in conditions if c["budget"] == 3000)
    assert sorted((r["id"], r["correct"]) for r in merged["rows"]) == [("i1", True), ("i2", True), ("i3", True)]


def test_math_item_sets_are_kept_apart():
    assert task_label({"task": "math", "task_options": {"min_level": 5}}) == "math L5+"
    assert task_label({"task": "math"}) == "math (level unknown)"
    assert task_label({"task": "hotpotqa", "task_options": {}}) == "hotpotqa"


# ---------------------------------------------------------------- full analysis

def test_analyze_writes_tables_and_plots(tmp_path):
    runs = tmp_path / "runs"
    runs.mkdir()
    items = [f"i{k}" for k in range(12)]
    write_file(runs, "cot.json", [row(i, k < 6, tokens=1000) for k, i in enumerate(items)],
               task_options={"min_level": 5})
    write_file(runs, "debate.json", [row(i, True, tokens=5000, calls=5) for i in items],
               method="debate", config={"rounds": 1}, task_options={"min_level": 5})
    write_file(runs, "sc.json", [row(i, k < 7, tokens=3000, calls=5, repeat=r, cut_off=1 if k == 0 else 0)
                                 for k, i in enumerate(items) for r in range(2)],
               method="self_consistency", config={"k": 5}, task_options={"min_level": 5})
    write_file(runs, "hotpot.json", [row(i, True, f1=0.9) for i in items], task="hotpotqa")
    out = tmp_path / "analysis"

    result = analyze(sorted(runs.glob("*.json")), out)

    summary = {(r["task"], r["label"]): r for r in result["summary"]}
    debate = summary[("math L5+", "Debate r=1")]
    assert debate["accuracy"] == 1.0 and debate["mean_total_tokens"] == 5000 and debate["calls_per_run"] == 5
    sc = summary[("math L5+", "SC k=5")]
    assert sc["items"] == 12 and sc["runs"] == 24 and sc["cut_off_calls"] == 2 and sc["runs_with_cut_off_calls"] == 2
    assert summary[("hotpotqa", "CoT")]["f1"] == pytest.approx(0.9)

    paired = {r["label"]: r for r in result["paired"]}
    assert paired["Debate r=1"]["accuracy_difference"] == 0.5
    assert paired["Debate r=1"]["verdict"] == "better than CoT"
    assert paired["Debate r=1"]["extra_tokens_per_run"] == 4000
    assert "hotpotqa" not in {r["task"] for r in result["paired"]}   # no other hotpotqa method to compare

    for name in ("summary.csv", "summary.md", "paired.csv", "paired.md"):
        assert (out / name).stat().st_size > 0
    assert "Generated 20" in (out / "summary.md").read_text()      # analysis date is recorded
    names = sorted(p.name for p in result["plots"])
    assert names == ["accuracy_vs_tokens_hotpotqa_m.png", "accuracy_vs_tokens_math-l5_m.png",
                     "f1_vs_tokens_hotpotqa_m.png"]
    assert all(p.stat().st_size > 10_000 for p in result["plots"])


def test_cut_offs_unknown_for_old_files(tmp_path):
    old = {"id": "i1", "repeat": 0, "correct": True, "predicted": "x", "total_tokens": 10, "calls": 1}
    path = write_file(tmp_path, "old.json", [old])
    result = analyze([path], tmp_path / "out")
    assert result["summary"][0]["cut_off_calls"] is None
    assert "| unknown |" in (tmp_path / "out" / "summary.md").read_text()


def test_nothing_to_analyze(tmp_path):
    path = write_file(tmp_path, "a.json", [row("i1", True)], finished=False)
    with pytest.raises(SystemExit):
        analyze([path], tmp_path / "out")


def test_label_slots_stack_nearby_points_only():
    from scripts.analyze import label_slots
    points = [(9000, 0.0, "a"), (9300, 0.0, "b"), (8800, 0.0, "c"), (3000, 85.0, "d"), (9100, 33.0, "e")]
    slots = label_slots(points)
    assert sorted(slots[:3]) == [0, 1, 2]   # three points on top of each other: three different heights
    assert slots[3] == 0 and slots[4] == 0  # far-away points keep the default position
