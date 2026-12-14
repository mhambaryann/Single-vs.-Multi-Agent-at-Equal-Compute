"""Smoke test: one call through llm.chat(). Run again to check the cache.

Usage (from the project root): python -m scripts.smoke
"""

import time
from datetime import datetime

from llm import chat

if __name__ == "__main__":
    print(f"run date: {datetime.now().isoformat(timespec='seconds')}")
    start = time.perf_counter()
    r = chat("What is 17 * 23? Reply with only the number.", tag="smoke")
    wall = time.perf_counter() - start

    print(f"answer: {r.text.strip()!r}  (expected '391')")
    print(f"model: {r.model}  cached: {r.cached}")
    print(f"tokens: prompt={r.prompt_tokens} completion={r.completion_tokens}  calls: 1")
    print(f"api seconds: {r.seconds:.2f}  wall-clock: {wall:.2f}s")
