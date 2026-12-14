# Single vs. Multi-Agent at Equal Compute

AUA NLP course final project (Project E, group of 3). Multi-agent LLM systems (debate, orchestrator with sub-agents, critic-refiner) are popular, but their gains shrink when single-agent baselines get the same token budget. This project measures **when multi-agent designs actually help** at equal compute.

## Status

- **Done:**
  - model-call layer (`llm.py`)
  - three tasks with programmatic graders: GSM8K, a harder MATH-500 subset, HotpotQA (distractor setting, EM and F1)
  - chain-of-thought pilot on GSM8K (20/20)
  - three single-agent baselines (`baselines/`): chain-of-thought, self-consistency@N, best-of-N with a verifier
  - three multi-agent designs in LangGraph (`agents/`): debate with a judge, orchestrator with parallel workers, solver-critic-refiner, with settings for the ablations
  - experiment runner (`run_experiment.py`): any method on any task, with accuracy, tokens, calls, wall-clock time and run date
  - chain-of-thought pilots on MATH-500 (levels 3-5, then level 5)
  - cut-off replies are recorded (`finish_reason`) and counted in every results file
  - 158 unit tests, none of which call a model
- **Next:**
  - decide the token budget (see the MATH pilots below)
  - HotpotQA pilot, and a short real-model check of self-consistency and best-of-N
  - full runs of all methods, then ablation runs
  - 95% bootstrap confidence intervals and accuracy-vs-tokens plots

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

After a grader fix, re-grade saved results without any model calls:

```bash
python -m scripts.regrade results/runs/<file>.json
```

### Running experiments

`run_experiment.py` runs one method on one task and saves the results to `results/runs/<date>_<task>_<method config>.json`. Every method gets the same items, the same completion-token budget (`--budget`, default 3000) and the same answer-format instruction.

```bash
python run_experiment.py --task gsm8k    --method cot --n 20
python run_experiment.py --task math     --method self_consistency --k 5 --n 50
python run_experiment.py --task math     --method best_of_n --k 5 --n 50
python run_experiment.py --task hotpotqa --method debate --rounds 1 --n 20
python run_experiment.py --task hotpotqa --method orchestrator --workers 3
python run_experiment.py --task math     --method critic_refiner --strictness strict
python run_experiment.py --help          # all options
```

| Option | Meaning |
|---|---|
| `--task` | `gsm8k`, `math` (MATH-500) or `hotpotqa` |
| `--method` | `cot`, `self_consistency`, `best_of_n`, `debate`, `orchestrator`, `critic_refiner` |
| `--n`, `--offset` | which items of the task's fixed evaluation pool to run (default: the first 20) |
| `--repeats` | independent runs per item (use with `--temperature` above 0) |
| `--budget` | completion-token budget per run, split across the method's calls |
| `--temperature` | default 0.7 for `self_consistency` and `best_of_n`, 0 for the others |
| `--model` | model override (default: `MODEL_ID` from `.env`) |
| `--min-level` | `math` only: lowest MATH difficulty level, 1-5 (default 3) |
| `--k`, `--verifier-share` | samples for self-consistency and best-of-N; best-of-N budget share for the verifier (default 0.25) |
| `--rounds`, `--workers`, `--concurrency`, `--strictness` | debate rounds; orchestrator workers and parallelism (1 or 2); critic strictness |

The summary at the top of each results file has the run date, configuration, accuracy (plus mean F1 for HotpotQA), number of runs with no extractable answer, prompt/completion/total tokens, model calls (and how many were cached), wall-clock time, the models used and the git commit. Below it, one entry per run has the prediction, its grade, its cost and the full trace of every call. The file is saved after every item, so a crash keeps what was done. A re-run is cheap because calls are cached.

The multi-agent designs can also be called from Python: see [agents/README.md](agents/README.md).

## Tasks and methods

| Task | Data | Pool | Grading |
|---|---|---|---|
| `gsm8k` | GSM8K test (`openai/gsm8k`) | 300 items | number after the last `Answer:` equals the gold number |
| `math` | MATH-500 (`HuggingFaceH4/MATH-500`), levels 3-5 by default | 300 items (fewer for `--min-level` 4 or 5) | final answer (last `Answer:` line or `\boxed{}`) equals the gold answer after LaTeX normalization, or has the same numeric value |
| `hotpotqa` | HotpotQA distractor, validation split (`hotpotqa/hotpot_qa`) | 150 items | exact match (accuracy) and token F1, official HotpotQA normalization |

Each task samples its pool with a fixed seed, so every method and every teammate gets the same items. The first 20 GSM8K items are the pilot items.

| Method | Calls per run | How the budget is used |
|---|---|---|
| `cot` | 1 | the whole budget is the call's `max_tokens` |
| `self_consistency` | k | k samples (temperature 0.7) with budget/k tokens each, majority vote on the final answer |
| `best_of_n` | k + up to k | k samples get 75% of the budget, k verifier calls get 25%; the verifier (a model call, never the gold answer) scores each answer 0-10 and the best one wins |
| `debate` | 3 + 2 x rounds | budget split evenly across calls |
| `orchestrator` | workers + 2 | budget split evenly across calls |
| `critic_refiner` | 3 | 40% solver, 20% critic, 40% refiner |

The budget limits completion tokens only. Prompt tokens differ between methods (multi-agent prompts repeat earlier answers, HotpotQA prompts contain 10 documents), so compare methods by the measured total tokens in the results, not by the budget.

## Project structure

```
llm.py                   # chat(): the only way to call a model
scripts/
  smoke.py               # one test call through chat()
  pilot_cot.py           # chain-of-thought pilot
  regrade.py             # re-grade saved results with the current grader (no model calls)
run_experiment.py        # runs any method on any task, saves results to results/runs/
tasks/
  math_task.py           # Task 1: GSM8K loader and grader
  math_hard.py           # Task 1, harder: MATH-500 loader and LaTeX-aware grader
  hotpot_task.py         # Task 2: HotpotQA loader, EM and F1
  common.py              # answer-line extraction shared by the graders
  registry.py            # get_task(name): one interface for all tasks
baselines/               # single-agent baselines
  cot.py                 # chain-of-thought
  self_consistency.py    # self-consistency@N (majority vote)
  best_of_n.py           # best-of-N with a model verifier
  common.py              # call_model(): one call through llm.chat()
agents/                  # multi-agent designs (LangGraph); see agents/README.md
  common.py              # call_agent(), budget split, run summary (tokens, calls, time)
  debate.py              # two solvers, N debate rounds, judge
  orchestrator.py        # planner, parallel workers, synthesizer
  critic_refiner.py      # solver, critic (lenient/standard/strict), refiner
tests/                   # pytest cases (one file per module)
results/                 # calls.jsonl (call log), pilot_cot.json, runs/ (experiment results)
cache/                   # cached model responses (git-ignored)
```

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

The brief's rule: above 90% on the pilot, GSM8K leaves no room to see differences between methods. Next step: a harder MATH subset for Task 1.

Chain-of-thought pilots on MATH-500 (2026-12-14, same model, 20 items each, `results/runs/`):

| Items | Budget | Accuracy | Wrong answers | Cut off, no answer | Total tokens | Tokens per item | Wall-clock |
|---|---|---|---|---|---|---|---|
| levels 3-5 | 3,000 | 90% (18/20) | 0 | 2 | 26,005 | 1,300 | 676 s |
| level 5 | 8,000 | 85% (17/20) | 0 | 3 | 58,209 | 2,910 | 1,662 s |

- The level-5 accuracy is after re-grading with the set-aware grader (one answer, `\{-2, 1+\sqrt{5}, 1-\sqrt{5}\}`, was first marked wrong).
- The model gave no wrong answer in either pilot: every failure is a reply that used the whole budget and never wrote an answer. On level 5, solved problems needed at most about 4,100 completion tokens (median about 1,300); the 3 failures used all 8,000.
- So on hard problems, accuracy depends mostly on whether a reply finishes within its token limit. Methods that split the budget across several calls (self-consistency, best-of-N, all multi-agent designs) give each call a smaller limit, which matters for how the budget is set.
- Level 5 (134 problems) is below the 90% limit. With fewer than 300 problems, the brief asks for at least 5 samples per item (`--repeats 5` with a temperature above 0).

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
- Replies cut off by `max_tokens` are common on hard problems (see the MATH pilots). They are recorded: `finish_reason` is `"length"` for each such call, and every results file counts `cut_off_calls`. Check that count before trusting a comparison. Entries cached before 2026-12-14 have no `finish_reason`.