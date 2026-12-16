"""Single entry point for every model call in this project.

chat() handles:
  - config: BASE_URL, MODEL_ID and API_KEY are read from .env
  - disk cache: cache/<sha256>.json, keyed on the full request plus sample_id
  - throttling: at most ~37 requests per minute (only uncached calls count)
  - retries: exponential backoff with jitter on rate-limit and connection errors
  - logging: one JSON line per call appended to results/calls.jsonl

A cached call is logged with cached=true and with the token counts and seconds
of the original API call, so token budgets stay correct when you re-run.

finish_reason says why a reply ended: "stop" (the model finished) or "length"
(it hit max_tokens and was cut off). It is returned, logged and cached.
Empty replies are cached only when they were cut off (the budget was spent, so
a retry would only spend it again); other empty replies are retried next run.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import openai
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
CACHE_DIR = ROOT / "cache"
LOG_PATH = ROOT / "results" / "calls.jsonl"

DEFAULT_REQUESTS_PER_MINUTE = 37
MAX_RETRIES = 6
BACKOFF_BASE = 2.0   # seconds; doubles after each failed attempt
BACKOFF_CAP = 60.0   # seconds
REQUEST_TIMEOUT = 120.0  # seconds; override with REQUEST_TIMEOUT in .env (e.g. 600 for a slow local model)

RETRYABLE = (openai.RateLimitError, openai.APIConnectionError)  # includes APITimeoutError

load_dotenv(ROOT / ".env")


def _requests_per_minute() -> int:
    """Read the configured request limit or use the default."""
    value = os.environ.get("REQUESTS_PER_MINUTE")

    if not value or not value.strip():
        return DEFAULT_REQUESTS_PER_MINUTE

    try:
        limit = int(value)
    except ValueError:
        raise RuntimeError(
            "REQUESTS_PER_MINUTE must be a positive integer."
        ) from None

    if limit <= 0:
        raise RuntimeError(
            "REQUESTS_PER_MINUTE must be positive."
        )

    return limit


REQUESTS_PER_MINUTE = _requests_per_minute()
MIN_INTERVAL = 60.0 / REQUESTS_PER_MINUTE

_client: openai.OpenAI | None = None
_client_lock = threading.Lock()
_throttle_lock = threading.Lock()
_log_lock = threading.Lock()
_last_request_start = 0.0


@dataclass
class ChatResult:
    text: str
    prompt_tokens: int | None
    completion_tokens: int | None
    seconds: float   # latency of the original successful API request
    cached: bool
    model: str
    finish_reason: str | None = None   # "stop", "length" (cut off by max_tokens), ...


def _env(name: str) -> str:
    value = os.environ.get(name)
    if not value:
        raise RuntimeError(f"{name} is not set. Copy .env.example to .env and fill it in.")
    return value


def _request_timeout() -> float:
    """Seconds before a request times out: REQUEST_TIMEOUT from .env, else the default."""
    value = os.environ.get("REQUEST_TIMEOUT")
    if not value:
        return REQUEST_TIMEOUT
    try:
        seconds = float(value)
    except ValueError:
        raise RuntimeError(f"REQUEST_TIMEOUT must be a number of seconds, not {value!r}.") from None
    if seconds <= 0:
        raise RuntimeError("REQUEST_TIMEOUT must be positive.")
    return seconds


def _get_client() -> openai.OpenAI:
    global _client
    with _client_lock:
        if _client is None:
            # max_retries=0: retries are handled here, so they are throttled and visible.
            _client = openai.OpenAI(
                base_url=_env("BASE_URL"),
                api_key=_env("API_KEY"),
                max_retries=0,
                timeout=_request_timeout(),
            )
        return _client


def _throttle() -> None:
    """Space request starts at least MIN_INTERVAL apart (thread-safe)."""
    global _last_request_start
    with _throttle_lock:
        wait = _last_request_start + MIN_INTERVAL - time.monotonic()
        if wait > 0:
            time.sleep(wait)
        _last_request_start = time.monotonic()


def _backoff_seconds(attempt: int, err: Exception) -> float:
    """Exponential backoff with jitter; honours a Retry-After header if present."""
    delay = min(BACKOFF_CAP, BACKOFF_BASE * (2 ** attempt))
    response = getattr(err, "response", None)
    retry_after = response.headers.get("retry-after") if response is not None else None
    if retry_after:
        try:
            delay = max(delay, min(BACKOFF_CAP, float(retry_after)))
        except ValueError:
            pass
    return delay * random.uniform(0.8, 1.2)


def _cache_key(request: dict[str, Any]) -> str:
    blob = json.dumps(request, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def _read_cache(key: str) -> dict[str, Any] | None:
    path = CACHE_DIR / f"{key}.json"
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None  # corrupt entry: treat as a miss and overwrite it


def _write_cache(key: str, entry: dict[str, Any]) -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    path = CACHE_DIR / f"{key}.json"
    tmp = path.with_suffix(f".{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_text(json.dumps(entry, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, path)  # atomic, so a crash never leaves a half-written entry


def _log_call(tag: str, result: ChatResult) -> None:
    line = {
        "date": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "tag": tag,
        "model": result.model,
        "cached": result.cached,
        "prompt_tokens": result.prompt_tokens,
        "completion_tokens": result.completion_tokens,
        "seconds": round(result.seconds, 3),
        "finish_reason": result.finish_reason,
    }
    with _log_lock:
        LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        with LOG_PATH.open("a", encoding="utf-8") as f:
            f.write(json.dumps(line, ensure_ascii=False) + "\n")


def chat(
    messages: str | list[dict[str, str]],
    *,
    tag: str = "",
    sample_id: int | str = 0,
    model: str | None = None,
    temperature: float = 0.0,
    max_tokens: int | None = None,
    **kwargs: Any,
) -> ChatResult:
    """Send one chat-completion request and return a ChatResult.

    messages:  a user prompt string, or a list of {"role", "content"} dicts.
    tag:       free-text label written to the log (e.g. "gsm8k/debate/judge").
    sample_id: part of the cache key. Use different ids to draw independent
               samples of the same prompt (self-consistency, best-of-N).
    model:     overrides MODEL_ID from .env (e.g. for mixed-model ablations).
    kwargs:    extra parameters passed to the API (top_p, stop, seed, ...).
    """
    if isinstance(messages, str):
        messages = [{"role": "user", "content": messages}]
    model = model or _env("MODEL_ID")

    params: dict[str, Any] = {"model": model, "messages": messages, "temperature": temperature}
    if max_tokens is not None:
        params["max_tokens"] = max_tokens
    params.update(kwargs)

    key = _cache_key({"base_url": _env("BASE_URL"), "params": params, "sample_id": sample_id})

    hit = _read_cache(key)
    if hit is not None:
        result = ChatResult(
            text=hit["text"],
            prompt_tokens=hit["prompt_tokens"],
            completion_tokens=hit["completion_tokens"],
            seconds=hit["seconds"],
            cached=True,
            model=hit["model"],
            finish_reason=hit.get("finish_reason"),   # None for entries cached before it was recorded
        )
        _log_call(tag, result)
        return result

    client = _get_client()
    for attempt in range(MAX_RETRIES + 1):
        _throttle()
        start = time.perf_counter()
        try:
            response = client.chat.completions.create(**params)
            break
        except RETRYABLE as err:
            if attempt == MAX_RETRIES:
                raise
            delay = _backoff_seconds(attempt, err)
            print(f"[llm] {type(err).__name__}; retry {attempt + 1}/{MAX_RETRIES} in {delay:.1f}s")
            time.sleep(delay)
    seconds = time.perf_counter() - start

    usage = response.usage
    choice = response.choices[0]
    result = ChatResult(
        text=choice.message.content or "",
        prompt_tokens=getattr(usage, "prompt_tokens", None),
        completion_tokens=getattr(usage, "completion_tokens", None),
        seconds=seconds,
        cached=False,
        model=response.model or model,
        finish_reason=getattr(choice, "finish_reason", None),
    )

    # Cache real answers, and empty replies that were cut off by max_tokens.
    # Any other empty reply is not cached, so it is retried next run.
    if result.text or result.finish_reason == "length":
        _write_cache(key, {
            "date": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "request": params,
            "sample_id": sample_id,
            "text": result.text,
            "prompt_tokens": result.prompt_tokens,
            "completion_tokens": result.completion_tokens,
            "seconds": result.seconds,
            "model": result.model,
            "finish_reason": result.finish_reason,
        })
    _log_call(tag, result)
    return result
