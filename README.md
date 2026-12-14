# Single vs. Multi-Agent at Equal Compute

AUA NLP course final project (Project E, group of 3). Multi-agent LLM systems (debate, orchestrator with sub-agents, critic-refiner) are popular, but their gains shrink when single-agent baselines get the same token budget. This project measures **when multi-agent designs actually help** at equal compute.

## Status

- **Done:**
  - model-call layer (`llm.py`)
  - math task (GSM8K loader and grader)
  - chain-of-thought pilot (20/20)
  - three multi-agent designs in LangGraph (`agents/`): debate with a judge, orchestrator with parallel workers, solver-critic-refiner, with settings for the ablations
  - 53 unit tests, none of which call a model
- **Next:**
  - harder math set
  - multi-hop QA task (HotpotQA)
  - single-agent baselines (self-consistency, best-of-N)
  - an experiment runner that runs every method on every task
  - ablation runs
  - confidence intervals and accuracy-vs-tokens plots

## Setup

Requires Python 3.13 and [uv](https://docs.astral.sh/uv/).

```bash
uv venv --python 3.13 .venv
source .venv/bin/activate
uv pip install -r requirements.txt
cp .env.example .env
```

Fill in `.env` (git-ignored; never commit it or put its values in code):

| Variable | Meaning | Examples |
|---|---|---|
| `BASE_URL` | OpenAI-compatible endpoint | `https://integrate.api.nvidia.com/v1`, `https://openrouter.ai/api/v1`, `http://localhost:11434/v1` (Ollama) |
| `MODEL_ID` | exact model name at that endpoint | an OpenRouter `:free` model, or `qwen3:4b` on Ollama |
| `API_KEY` | key for that endpoint | any non-empty text for Ollama |

The uv venv has no `pip`: install packages with `uv pip install ...`. Dependency versions are pinned in `requirements.txt`.

## Usage

Run everything from the project root. The scripts in `scripts/` are run as modules (`python -m ...`), so they can import `llm` and `tasks`.

```bash
python -m scripts.smoke          # one test call; run it twice to see the cache
pytest                           # all unit tests (model calls are faked: no network, no quota)
python -m scripts.pilot_cot      # chain-of-thought pilot on the first 20 GSM8K items
python -m scripts.pilot_cot 5    # ... or on the first 5
```

`scripts/pilot_cot.py` prints accuracy, tokens, calls and wall-clock time, and saves everything to `results/pilot_cot.json`.

The three multi-agent designs are called from Python: see [agents/README.md](agents/README.md) for their parameters, return values and ablation settings.

## Project structure

```
llm.py                   # chat(): the only way to call a model
scripts/
  smoke.py               # one test call through chat()
  pilot_cot.py           # chain-of-thought pilot
tasks/
  math_task.py           # Task 1: load_items, build_messages, extract_answer, verify
agents/                  # multi-agent designs (LangGraph); see agents/README.md
  common.py              # call_agent(), budget split, run summary (tokens, calls, time)
  debate.py              # two solvers, N debate rounds, judge
  orchestrator.py        # planner, parallel workers, synthesizer
  critic_refiner.py      # solver, critic (lenient/standard/strict), refiner
tests/                   # pytest cases (one file per module)
results/                 # calls.jsonl (call log), pilot_cot.json
cache/                   # cached model responses (git-ignored)
```

Planned additions: `tasks/hotpot_task.py` (Task 2), `baselines/` (chain-of-thought, self-consistency, best-of-N) and `run_experiment.py` (runs any method on any task and saves results).

## Model calls

Every model call goes through `chat()` in `llm.py`:

```python
from llm import chat

r = chat(messages, tag="gsm8k/debate/judge", sample_id=0)
r.text, r.prompt_tokens, r.completion_tokens, r.seconds, r.cached
```

- **Cache:** responses are stored in `cache/` by a hash of the request and `sample_id`. Use different `sample_id` values for independent samples of the same prompt (self-consistency, best-of-N).
- **Throttling and retries:** requests are spaced to stay under about 37 per minute. Rate-limit, connection and timeout errors are retried with exponential backoff.
- **Call log:** one line per call in `results/calls.jsonl` (date, tag, model, cached, tokens, seconds). Cached calls keep their original token counts, so budgets stay correct when experiments are re-run.
- **Overrides:** `model=` (for mixed-model ablations) and extra API parameters can be passed per call.

## Results so far

Chain-of-thought pilot on GSM8K (2026-12-12, `results/pilot_cot.json`):

| Model | Items | Accuracy | Mean completion tokens | Total tokens |
|---|---|---|---|---|
| `nvidia/nemotron-3-ultra-550b-a55b:free` | 20 | 100% (20/20) | 309.8 | 8,499 |

The brief's rule: above 90% on the pilot, GSM8K leaves no room to see differences between methods. Next step: a harder MATH subset for Task 1 (or a weaker base model).

## Project rules

- Base URL, model ID and API key come from `.env`, never from code.
- Every model call goes through `llm.chat()`.
- Package versions and exact model IDs are pinned; every run records its date.
- Model-call concurrency stays at 1 or 2.
- Every experiment reports tokens, number of model calls and wall-clock time.
- Free APIs only (NVIDIA about 40 requests/min, OpenRouter `:free` 50 requests/day per account); local Ollama for debugging; public data only.

## Known issues

- Local `qwen3:4b` on Ollama takes about 90-120 s per GSM8K reply (thinking tokens), close to the request timeout. Use the hosted APIs for real runs.
- The 20 pilot items are part of the 300-item evaluation sample. Do not use them to tune prompts.
- Debate: in `role_models`, `solver_1` and `solver_2` apply only to the first answers. The debate rounds use the roles `debater_1_round_<n>` and `debater_2_round_<n>`, which fall back to the default model unless they are listed too.
- Replies cut off by `max_tokens` are not flagged (the finish reason is not recorded). Multi-agent designs split the budget into small per-call limits, so check the share of replies with no `Answer:` line before trusting a result.