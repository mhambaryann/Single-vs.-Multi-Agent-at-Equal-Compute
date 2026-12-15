"""Analyze experiment results: 95% bootstrap confidence intervals and accuracy-vs-tokens plots. No model calls.

Reads results files from run_experiment.py and groups their runs into
conditions: one condition is one task + method + method options + budget +
temperature + model. Files of the same condition are merged (a run that appears
twice, same item and repeat, is counted once: the newest file wins).

Confidence intervals are percentile bootstraps that resample *items* (all
repeats of an item stay together), because repeats of the same item are not
independent. 10,000 resamples, fixed seed, so the numbers are reproducible.

Outputs, in results/analysis/:
  summary.csv, summary.md   one row per condition: accuracy (and F1 for HotpotQA)
                            with 95% CI, mean total tokens per run with 95% CI,
                            calls per run, cut-off calls, no-answer runs, wall-clock time
  paired.csv, paired.md     each method minus chain-of-thought on the items both
                            ran (same task, model and budget), with a 95% CI:
                            "does this method beat CoT on the same items?"
  accuracy_vs_tokens_<task>_<model>.png   (and f1_vs_tokens_... for HotpotQA)

Usage (from the project root):
  python -m scripts.analyze                         # every finished file in results/runs/
  python -m scripts.analyze results/runs/a.json ... # only these files
  python -m scripts.analyze --include-unfinished    # also runs that stopped early
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RUNS_DIR = ROOT / "results" / "runs"
OUT_DIR = ROOT / "results" / "analysis"

N_BOOT = 10_000
SEED = 0

SINGLE_AGENT = ("cot", "self_consistency", "best_of_n")
MULTI_AGENT = ("debate", "orchestrator", "critic_refiner")

# Chart colors (validated categorical slots 1 and 2: colorblind-safe as a pair).
# Marker shape repeats the distinction, and every point has a text label.
COLOR = {"single": "#257de0", "multi": "#f47230"}
MARKER = {"single": "o", "multi": "s"}
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e6e6e6"


# ---------------------------------------------------------------- loading

def load_files(paths: list[Path], include_unfinished: bool = False) -> tuple[list[dict], list[str]]:
    """The results files to analyze (oldest first) and notes about the files that were skipped."""
    files, notes = [], []
    for path in sorted(paths):
        data = json.loads(path.read_text(encoding="utf-8"))
        if not data["summary"].get("finished", False) and not include_unfinished:
            notes.append(f"skipped {path.name}: run did not finish (use --include-unfinished to add it)")
            continue
        if not data["runs"]:
            notes.append(f"skipped {path.name}: no runs")
            continue
        data["path"] = path
        files.append(data)
    return files, notes


def task_label(summary: dict) -> str:
    """Task name plus what defines its item set, e.g. 'math L5+'."""
    options = summary.get("task_options")
    if summary["task"] != "math":
        return summary["task"]
    if not options or "min_level" not in options:
        return "math (level unknown)"
    return f"math L{options['min_level']}+"


def condition_key(summary: dict) -> tuple:
    return (
        task_label(summary),
        summary["method"],
        json.dumps(summary.get("config", {}), sort_keys=True),
        summary["completion_budget"],
        summary["temperature"],
        tuple(summary.get("models", [])),
    )


def group_conditions(files: list[dict]) -> list[dict]:
    """Merge files into conditions. Later files win for a repeated (item, repeat)."""
    groups: dict[tuple, dict] = {}
    for data in files:
        summary = data["summary"]
        key = condition_key(summary)
        group = groups.setdefault(key, {
            "task": task_label(summary),
            "method": summary["method"],
            "config": summary.get("config", {}),
            "budget": summary["completion_budget"],
            "temperature": summary["temperature"],
            "models": list(summary.get("models", [])),
            "rows": {},
            "files": [],
            "run_dates": [],
            "wall_clock_seconds": 0.0,
        })
        for row in data["runs"]:
            group["rows"][(row["id"], row["repeat"])] = row
        group["files"].append(data["path"].name)
        group["run_dates"].append(summary["run_date"])
        group["wall_clock_seconds"] += summary.get("wall_clock_seconds", 0.0)
    conditions = []
    for group in groups.values():
        group["rows"] = list(group["rows"].values())
        conditions.append(group)
    return sorted(conditions, key=lambda c: (c["task"], ",".join(c["models"]), c["budget"],
                                             METHOD_ORDER.get(c["method"], 99), json.dumps(c["config"], sort_keys=True)))


METHOD_ORDER = {method: i for i, method in enumerate(SINGLE_AGENT + MULTI_AGENT)}


# ---------------------------------------------------------------- statistics

def bootstrap_mean(rows: list[dict], value, n_boot: int = N_BOOT, seed: int = SEED) -> tuple[float, float, float]:
    """Mean of value(row) over all rows, with a 95% percentile bootstrap CI that resamples items.

    Rows of the same item (its repeats) are kept together in every resample.
    Rows whose value is None are left out.
    """
    sums: dict[str, float] = defaultdict(float)
    counts: dict[str, int] = defaultdict(int)
    for row in rows:
        v = value(row)
        if v is None:
            continue
        sums[row["id"]] += float(v)
        counts[row["id"]] += 1
    if not counts:
        return float("nan"), float("nan"), float("nan")
    item_sums = np.array(list(sums.values()))
    item_counts = np.array([counts[item] for item in sums])
    point = item_sums.sum() / item_counts.sum()
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, len(item_sums), size=(n_boot, len(item_sums)))
    boot = item_sums[picks].sum(axis=1) / item_counts[picks].sum(axis=1)
    low, high = np.percentile(boot, [2.5, 97.5])
    return float(point), float(low), float(high)


def per_item_mean(rows: list[dict], value) -> dict[str, float]:
    """Mean of value(row) over the repeats of each item."""
    sums: dict[str, float] = defaultdict(float)
    counts: dict[str, int] = defaultdict(int)
    for row in rows:
        sums[row["id"]] += float(value(row))
        counts[row["id"]] += 1
    return {item: sums[item] / counts[item] for item in sums}


def paired_difference(rows_a: list[dict], rows_b: list[dict], value,
                      n_boot: int = N_BOOT, seed: int = SEED) -> dict | None:
    """Mean over shared items of (A - B), each item averaged over its repeats, with a 95% bootstrap CI."""
    a, b = per_item_mean(rows_a, value), per_item_mean(rows_b, value)
    shared = sorted(set(a) & set(b))
    if not shared:
        return None
    diffs = np.array([a[item] - b[item] for item in shared])
    rng = np.random.default_rng(seed)
    boot = diffs[rng.integers(0, len(diffs), size=(n_boot, len(diffs)))].mean(axis=1)
    low, high = np.percentile(boot, [2.5, 97.5])
    return {"items": len(shared), "difference": float(diffs.mean()), "low": float(low), "high": float(high)}


# ---------------------------------------------------------------- tables

def correct(row: dict) -> float:
    return 1.0 if row["correct"] else 0.0


def total_tokens(row: dict) -> float | None:
    return row.get("total_tokens")


def label(condition: dict) -> str:
    """Short point label, e.g. 'SC k=5', 'Debate r=2', 'Critic strict'."""
    method, config = condition["method"], condition["config"]
    if method == "cot":
        return "CoT"
    if method == "self_consistency":
        return f"SC k={config.get('k', '?')}"
    if method == "best_of_n":
        return f"BoN k={config.get('k', '?')}"
    if method == "debate":
        return f"Debate r={config.get('rounds', '?')}"
    if method == "orchestrator":
        return f"Orch. w={config.get('workers', '?')}"
    if method == "critic_refiner":
        return f"Critic {config.get('strictness', '?')}"
    return method


def family(method: str) -> str:
    return "multi" if method in MULTI_AGENT else "single"


def summarize_condition(condition: dict) -> dict:
    rows = condition["rows"]
    acc, acc_lo, acc_hi = bootstrap_mean(rows, correct)
    tok, tok_lo, tok_hi = bootstrap_mean(rows, total_tokens)
    result = {
        "task": condition["task"],
        "method": condition["method"],
        "label": label(condition),
        "family": "multi-agent" if family(condition["method"]) == "multi" else "single-agent",
        "config": json.dumps(condition["config"], sort_keys=True),
        "budget": condition["budget"],
        "temperature": condition["temperature"],
        "models": ",".join(condition["models"]),
        "items": len({row["id"] for row in rows}),
        "runs": len(rows),
        "accuracy": acc, "accuracy_low": acc_lo, "accuracy_high": acc_hi,
        "f1": None, "f1_low": None, "f1_high": None,
        "mean_total_tokens": tok, "tokens_low": tok_lo, "tokens_high": tok_hi,
        "calls_per_run": sum(row["calls"] for row in rows) / len(rows),
        # None = unknown: files from before cut-off tracking have no count.
        "cut_off_calls": (sum(row["cut_off_calls"] for row in rows)
                          if all("cut_off_calls" in row for row in rows) else None),
        "runs_with_cut_off_calls": (sum(1 for row in rows if row["cut_off_calls"])
                                    if all("cut_off_calls" in row for row in rows) else None),
        "no_answer_runs": sum(1 for row in rows if row.get("predicted") is None),
        "wall_clock_seconds": round(condition["wall_clock_seconds"], 1),
        "run_dates": f"{min(condition['run_dates'])[:10]} to {max(condition['run_dates'])[:10]}",
        "files": " ".join(condition["files"]),
    }
    if "f1" in rows[0]:
        result["f1"], result["f1_low"], result["f1_high"] = bootstrap_mean(rows, lambda row: row["f1"])
    return result


def paired_rows(conditions: list[dict]) -> list[dict]:
    """Each non-CoT condition against CoT with the same task, model and budget."""
    cot = {(c["task"], tuple(c["models"]), c["budget"]): c for c in conditions if c["method"] == "cot"}
    out = []
    for condition in conditions:
        if condition["method"] == "cot":
            continue
        base = cot.get((condition["task"], tuple(condition["models"]), condition["budget"]))
        if base is None:
            continue
        acc = paired_difference(condition["rows"], base["rows"], correct)
        tok = paired_difference(condition["rows"], base["rows"], lambda row: row.get("total_tokens") or 0)
        if acc is None:
            continue
        verdict = "better than CoT" if acc["low"] > 0 else "worse than CoT" if acc["high"] < 0 else "no clear difference"
        out.append({
            "task": condition["task"], "label": label(condition), "method": condition["method"],
            "budget": condition["budget"], "models": ",".join(condition["models"]),
            "shared_items": acc["items"],
            "accuracy_difference": acc["difference"], "difference_low": acc["low"], "difference_high": acc["high"],
            "verdict": verdict,
            "extra_tokens_per_run": tok["difference"],
        })
    return out


def write_csv(rows: list[dict], path: Path) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def pct(x: float | None) -> str:
    return "-" if x is None or x != x else f"{100 * x:.1f}%"


def write_summary_md(rows: list[dict], notes: list[str], path: Path) -> None:
    lines = [
        "# Results summary",
        "",
        f"Generated {datetime.now().astimezone().isoformat(timespec='seconds')} by `python -m scripts.analyze`. "
        f"Brackets are 95% bootstrap confidence intervals ({N_BOOT:,} resamples of items, seed {SEED}).",
        "",
        "| Task | Method | Model | Budget | Items | Runs | Accuracy [95% CI] | F1 [95% CI] "
        "| Tokens per run [95% CI] | Calls per run | Cut-off calls | No answer | Wall-clock |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        f1 = f"{r['f1']:.3f} [{r['f1_low']:.3f}, {r['f1_high']:.3f}]" if r["f1"] is not None else "-"
        lines.append(
            f"| {r['task']} | {r['label']} | {r['models']} | {r['budget']} | {r['items']} | {r['runs']} "
            f"| {pct(r['accuracy'])} [{pct(r['accuracy_low'])}, {pct(r['accuracy_high'])}] | {f1} "
            f"| {r['mean_total_tokens']:,.0f} [{r['tokens_low']:,.0f}, {r['tokens_high']:,.0f}] "
            f"| {r['calls_per_run']:.1f} | {'unknown' if r['cut_off_calls'] is None else r['cut_off_calls']} | {r['no_answer_runs']} | {r['wall_clock_seconds']:,.0f} s |"
        )
    if notes:
        lines += ["", "Notes:", ""] + [f"- {note}" for note in notes]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_paired_md(rows: list[dict], path: Path) -> None:
    lines = [
        "# Each method against chain-of-thought (same items)",
        "",
        "Accuracy difference = method minus CoT, averaged over the items both ran (each item averaged "
        "over its repeats). A method is better or worse than CoT only if the whole 95% CI is above or below 0.",
        "",
        "| Task | Method | Model | Budget | Shared items | Accuracy difference [95% CI] | Verdict | Extra tokens per run |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| {r['task']} | {r['label']} | {r['models']} | {r['budget']} | {r['shared_items']} "
            f"| {100 * r['accuracy_difference']:+.1f} pts [{100 * r['difference_low']:+.1f}, "
            f"{100 * r['difference_high']:+.1f}] | {r['verdict']} | {r['extra_tokens_per_run']:+,.0f} |"
        )
    if not rows:
        lines.append("| - | no method has a chain-of-thought run with the same task, model and budget yet | | | | | | |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------- plot

def slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "-", text).strip("-").lower() or "model"


LABEL_STEP = 11      # points between stacked labels
LABEL_HEADROOM = 5   # extra percentage points above 100% per stacked label
NEAR_LOG_X = 0.12    # points closer than this in log10(tokens) ...
NEAR_Y = 6.0         # ... and this in percentage points share a label stack


def label_slots(points: list[tuple[float, float, str]]) -> list[int]:
    """Stack position (0 = default) for each point's label; nearby points get different positions."""
    order = sorted(range(len(points)), key=lambda i: (points[i][1], points[i][0]))
    slots = [0] * len(points)
    placed: list[int] = []
    for i in order:
        x, y, _ = points[i]
        near = {slots[j] for j in placed
                if abs(np.log10(points[j][0]) - np.log10(x)) < NEAR_LOG_X and abs(points[j][1] - y) < NEAR_Y}
        slot = 0
        while slot in near:
            slot += 1
        slots[i] = slot
        placed.append(i)
    return slots


def plot_metric_vs_tokens(rows: list[dict], metric: str, path: Path) -> None:
    """Scatter of metric (accuracy or f1) against mean total tokens per run, with 95% CIs on both axes."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker

    name = "Accuracy" if metric == "accuracy" else "F1"
    budgets = {r["budget"] for r in rows}
    fig, ax = plt.subplots(figsize=(7.5, 4.8), dpi=150)
    labels: list[tuple[float, float, str]] = []

    for fam in ("single", "multi"):
        pts = [r for r in rows if (r["family"] == "multi-agent") == (fam == "multi")]
        if not pts:
            continue
        x = np.array([r["mean_total_tokens"] for r in pts])
        y = np.array([100 * r[metric] for r in pts])
        xerr = np.array([[r["mean_total_tokens"] - r["tokens_low"] for r in pts],
                         [r["tokens_high"] - r["mean_total_tokens"] for r in pts]])
        yerr = np.array([[100 * (r[metric] - r[f"{metric}_low"]) for r in pts],
                         [100 * (r[f"{metric}_high"] - r[metric]) for r in pts]])
        ax.errorbar(x, y, xerr=xerr, yerr=yerr, fmt="none", ecolor=COLOR[fam], elinewidth=1.2,
                    alpha=0.55, capsize=0, zorder=2)
        ax.scatter(x, y, s=64, marker=MARKER[fam], color=COLOR[fam], edgecolors="white", linewidths=2,
                   zorder=3, label="Single agent" if fam == "single" else "Multi-agent")
        for r, xi, yi in zip(pts, x, y):
            labels.append((xi, yi, r["label"] + (f" (b{r['budget']})" if len(budgets) > 1 else "")))

    # Points close together get their labels stacked so the text never overlaps.
    for (xi, yi, text), slot in zip(labels, label_slots(labels)):
        ax.annotate(text, (xi, yi), xytext=(7, 5 + LABEL_STEP * slot), textcoords="offset points",
                    fontsize=8.5, color=TEXT, zorder=4)

    ax.set_xscale("log")
    tick_format = matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}")
    ax.xaxis.set_major_formatter(tick_format)
    # Over a wide range, label only the 2s and 5s between powers of ten, so the labels never collide.
    lo_x = min(r["tokens_low"] for r in rows)
    hi_x = max(r["tokens_high"] for r in rows)
    wide = hi_x / max(lo_x, 1) > 4
    ax.xaxis.set_minor_formatter(matplotlib.ticker.FuncFormatter(
        lambda v, _: f"{v:,.0f}" if not wide or f"{v:.0e}"[0] in "25" else ""))
    ax.set_xlabel("Mean total tokens per run (prompt + completion, log scale)", color=TEXT_2, fontsize=9.5)
    ax.set_ylabel(f"{name} (%)", color=TEXT_2, fontsize=9.5)
    low = min(100 * r[f"{metric}_low"] for r in rows)
    # Headroom above 100% for stacked labels; ticks stop at 100.
    top_slot = max((slot for (_, yi, _), slot in zip(labels, label_slots(labels)) if yi > 90), default=0)
    ax.set_ylim(max(0.0, low - 8), 100 + 4 + LABEL_HEADROOM * top_slot)
    ax.set_yticks([t for t in range(0, 101, 20) if t >= max(0.0, low - 8)])
    first = rows[0]
    n_items = max(r["items"] for r in rows)
    ax.set_title(f"{first['task']}: {name.lower()} vs tokens per run", loc="left", fontsize=12, color=TEXT, pad=22)
    ax.text(0, 1.02, f"model {first['models']}  ·  up to {n_items} items  ·  bars: 95% bootstrap CI",
            transform=ax.transAxes, fontsize=8.5, color=TEXT_2)
    ax.grid(True, which="major", color=GRID, linewidth=0.8)
    ax.grid(False, which="minor")
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(which="both", colors=TEXT_2, labelsize=8.5)
    if len({r["family"] for r in rows}) > 1:   # one series needs no legend
        # Below the axis title, outside the plot, so it never covers a point.
        ax.legend(frameon=False, fontsize=8.5, loc="upper center", bbox_to_anchor=(0.5, -0.15),
                  ncol=2, labelcolor=TEXT)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


# ---------------------------------------------------------------- main

def analyze(paths: list[Path], out_dir: Path = OUT_DIR, include_unfinished: bool = False) -> dict:
    """Write all tables and plots. Returns {"summary": rows, "paired": rows, "plots": paths, "notes": notes}."""
    files, notes = load_files(paths, include_unfinished)
    if not files:
        raise SystemExit("No results to analyze. " + " ".join(notes))
    conditions = group_conditions(files)
    summary = [summarize_condition(c) for c in conditions]
    paired = paired_rows(conditions)

    out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(summary, out_dir / "summary.csv")
    write_summary_md(summary, notes, out_dir / "summary.md")
    write_csv(paired, out_dir / "paired.csv")
    write_paired_md(paired, out_dir / "paired.md")

    plots = []
    panels: dict[tuple, list[dict]] = defaultdict(list)
    for row in summary:
        panels[(row["task"], row["models"])].append(row)
    for (task, models), rows in panels.items():
        path = out_dir / f"accuracy_vs_tokens_{slug(task)}_{slug(models)}.png"
        plot_metric_vs_tokens(rows, "accuracy", path)
        plots.append(path)
        if all(row["f1"] is not None for row in rows):
            path = out_dir / f"f1_vs_tokens_{slug(task)}_{slug(models)}.png"
            plot_metric_vs_tokens(rows, "f1", path)
            plots.append(path)
    return {"summary": summary, "paired": paired, "plots": plots, "notes": notes}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("files", nargs="*", type=Path, help="results files (default: all of results/runs/)")
    parser.add_argument("--include-unfinished", action="store_true", help="also use runs that stopped early")
    parser.add_argument("--out", type=Path, default=OUT_DIR, help="output folder (default results/analysis/)")
    args = parser.parse_args()

    paths = args.files or sorted(RUNS_DIR.glob("*.json"))
    result = analyze(paths, args.out, args.include_unfinished)
    for note in result["notes"]:
        print(note)
    print((args.out / "summary.md").read_text(encoding="utf-8"))
    print((args.out / "paired.md").read_text(encoding="utf-8"))
    for path in result["plots"]:
        print(f"plot: {path}")


if __name__ == "__main__":
    main()
