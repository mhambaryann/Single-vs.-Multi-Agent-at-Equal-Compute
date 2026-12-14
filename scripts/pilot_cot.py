"""Chain-of-thought pilot on the first N GSM8K items (default 20).

Decides between GSM8K and a harder MATH subset: if CoT accuracy is above 90%
there is no room to see differences between methods.

Usage (from the project root): python -m scripts.pilot_cot [N]
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime
from pathlib import Path

from llm import chat
from tasks.math_task import build_messages, extract_answer, load_items, verify

SEED = 0
POOL_SIZE = 300
ROOT = Path(__file__).resolve().parent.parent  # project root (this file is in scripts/)
OUT_PATH = ROOT / "results" / "pilot_cot.json"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("n", nargs="?", type=int, default=20, help="number of items (default 20)")
    args = parser.parse_args()

    run_date = datetime.now().astimezone().isoformat(timespec="seconds")
    items = load_items(n=POOL_SIZE, seed=SEED)[: args.n]

    start = time.perf_counter()
    rows = []
    for k, item in enumerate(items, 1):
        r = chat(build_messages(item["question"]), tag="pilot_cot", max_tokens=2048)
        correct = verify(item, r.text)
        rows.append({
            "id": item["id"],
            "gold": item["gold"],
            "predicted": extract_answer(r.text),
            "correct": correct,
            "prompt_tokens": r.prompt_tokens,
            "completion_tokens": r.completion_tokens,
            "seconds": round(r.seconds, 3),
            "cached": r.cached,
            "model": r.model,
            "response": r.text,
        })
        print(f"[{k}/{len(items)}] {item['id']}: gold={item['gold']} "
              f"pred={rows[-1]['predicted']} {'OK' if correct else 'WRONG'}")
    wall = time.perf_counter() - start

    n = len(rows)
    prompt_total = sum(r["prompt_tokens"] or 0 for r in rows)
    completion_total = sum(r["completion_tokens"] or 0 for r in rows)
    summary = {
        "run_date": run_date,
        "model": rows[0]["model"] if rows else None,
        "dataset": "openai/gsm8k main test",
        "seed": SEED,
        "n": n,
        "accuracy": sum(r["correct"] for r in rows) / n if n else 0.0,
        "no_answer": sum(r["predicted"] is None for r in rows),
        "mean_prompt_tokens": prompt_total / n if n else 0.0,
        "mean_completion_tokens": completion_total / n if n else 0.0,
        "total_tokens": prompt_total + completion_total,
        "calls": n,
        "cached_calls": sum(r["cached"] for r in rows),
        "wall_clock_seconds": round(wall, 2),
        "max_tokens": 2048,
    }

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps({"summary": summary, "items": rows}, indent=2, ensure_ascii=False),
                        encoding="utf-8")

    print(f"\nrun date: {run_date}   model: {summary['model']}")
    print(f"accuracy: {summary['accuracy']:.1%} ({sum(r['correct'] for r in rows)}/{n}), "
          f"no answer extracted: {summary['no_answer']}")
    print(f"mean tokens per item: prompt={summary['mean_prompt_tokens']:.1f} "
          f"completion={summary['mean_completion_tokens']:.1f}")
    print(f"total tokens: {summary['total_tokens']}   calls: {n} ({summary['cached_calls']} cached)   "
          f"wall-clock: {wall:.1f}s")
    print(f"saved: {OUT_PATH}")


if __name__ == "__main__":
    main()

