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
  - chain-of-thought pilots on MATH-500 (levels 3-5, then level 5) and HotpotQA, on OpenRouter and the NVIDIA API
  - a 3-item check of all six methods on HotpotQA and MATH level 5 with the real model
  - cut-off replies are recorded (`finish_reason`) and counted in every results file
  - analysis (`scripts/analyze.py`): 95% bootstrap confidence intervals, comparisons with chain-of-thought on the same items, accuracy-vs-tokens plots
  - 174 unit tests, none of which call a model
- **Next:**
  - decide the token budget and how to match tokens across methods (see the six-method check below: at 8,000 tokens the multi-call methods are cut off on MATH level 5)
  - NeMo Gym evaluation
  - full runs of all methods, then ablation runs
  - report figures and tables from `python -m scripts.analyze`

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
| `REQUEST_TIMEOUT` | optional: seconds before a request times out (default 120) | `600` for a slow local model |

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

### Analyzing results

`scripts/analyze.py` turns the results files into the numbers and figures for the report. It makes no model calls.

```bash
python -m scripts.analyze                       # every finished file in results/runs/
python -m scripts.analyze --include-unfinished  # also runs that stopped early (e.g. on a quota limit)
```

It writes to `results/analysis/`:

| File | Contents |
|---|---|
| `summary.md`, `summary.csv` | one row per condition (task, method, options, budget, model): accuracy and F1 with 95% CIs, mean total tokens per run with 95% CI, calls per run, cut-off calls, no-answer runs, wall-clock time |
| `paired.md`, `paired.csv` | each method minus chain-of-thought on the same items, with a 95% CI and a verdict (better, worse, or no clear difference) |
| `accuracy_vs_tokens_<task>_<model>.png` | the main figure: accuracy against tokens per run, single-agent vs multi-agent, 95% CIs on both axes (plus `f1_vs_tokens_...` for HotpotQA) |

Confidence intervals are percentile bootstraps (10,000 resamples, seed 0) that resample items, keeping all repeats of an item together. Files of the same condition are merged; MATH runs with different `--min-level` are kept apart, and so are different models.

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
  analyze.py             # 95% bootstrap CIs, paired comparisons, accuracy-vs-tokens plots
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
results/                 # calls.jsonl (call log), pilot_cot.json, runs/ (experiment results), analysis/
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

Repeat on the NVIDIA API (2026-12-15, `nvidia/nemotron-3-ultra-550b-a55b`, same model without `:free`, 20 items each, `results/runs/`):

| Task | Budget | Accuracy | Mean F1 | Cut off, no answer | Total tokens | Tokens per item | Wall-clock |
|---|---|---|---|---|---|---|---|
| MATH level 5 | 8,000 | 85% (17/20) | - | 3 | 63,525 | 3,176 | 1,390 s |
| HotpotQA (distractor) | 3,000 | 65% (13/20) | 0.764 | 1 | 38,910 | 1,946 | 286 s |

- MATH level 5 gives the same result as on OpenRouter: the same 3 problems are cut off at 8,000 tokens, and there are no wrong answers.
- HotpotQA: of the 7 exact-match misses, 4 are right in substance (the gold is cut short or is a sentence, e.g. "Colt Express is a railway-themed", "was a rock band"), 2 are wrong (Mozart instead of Spontini; "The Ansonia" for "The Ansonia Hotel" is a partial match) and 1 is cut off. Use F1 as the main HotpotQA metric.
- About 72% of HotpotQA tokens are prompt tokens (the 10 documents), so prompt tokens matter when comparing methods on it.

Check of all six methods on 3 items (2026-12-15, NVIDIA, default settings; tables and plots in `results/analysis/`). This checks that the code runs end to end; 3 items say nothing about which method is better.

| Method | HotpotQA b3000: accuracy, tokens per run, cut-off calls | MATH L5 b8000: accuracy, tokens per run, cut-off calls |
|---|---|---|
| CoT | 3/3, 1,762, 0 | 2/3, 5,589, 1 |
| Self-consistency k=5 | 3/3, 9,157, 2 | 0/3, 9,217, 15 of 15 |
| Best-of-N k=5 | 3/3, 14,458, 14 | 0/3, 7,217, 15 of 15 |
| Debate r=1 | 2/3, 9,879, 6 | 0/3, 9,413, 15 of 15 |
| Orchestrator w=2 | 3/3, 7,689, 0 | 1/3, 9,171, 11 of 12 |
| Critic-refiner | 2/3, 6,329, 2 | 0/3, 8,825, 9 of 9 |

What this shows:

- Every method runs and records tokens, calls, wall-clock time and cut-offs. Self-consistency votes, debate rounds, the orchestrator planner (JSON on HotpotQA; the fallback subtasks when the planner reply is cut off on MATH) and the critic all work on real replies.
- **On MATH level 5, a budget of 8,000 split across calls is too small.** Each call gets 1,200 to 3,200 tokens, while one level-5 solution needs up to about 4,100 completion tokens. Almost every call is cut off before it writes an answer, so these methods score near 0 here. This is a budget-setting problem, not a sign that the methods are bad. The full experiment needs a larger total budget for multi-call methods, fewer calls per method (e.g. k=3), or easier problems (levels 3-5).
- **Best-of-N's verifier gets 25% of the budget, which here is 150 tokens per verifier call.** The model thinks before it answers, so every verifier reply was cut off before its `Score:` line and no score was parsed; best-of-N then fell back to the majority answer. Give the verifier more (e.g. `--verifier-share 0.4` or a larger budget) and check `verifier_parse_failures` in the results file.
- The model sometimes writes only the answer without `Answer:` (e.g. "Richard Strauss"). Those samples count as no answer, which lowers agreement in self-consistency and best-of-N.

## Project rules

- Base URL, model ID and API key come from `.env`, never from code.
- Every model call goes through `llm.chat()`.
- Package versions and exact model IDs are pinned; every run records its date.
- Model-call concurrency stays at 1 or 2.
- Every experiment reports tokens, number of model calls and wall-clock time.
- Free APIs only (NVIDIA about 40 requests/min, OpenRouter `:free` 50 requests/day per account); local Ollama for debugging; public data only.

## Known issues

- Local `qwen3:4b` on Ollama (CPU only) writes about 6.5 tokens per second, so a long reply takes over 2 minutes: set `REQUEST_TIMEOUT=600`. Use the hosted APIs for real runs.
- OpenRouter `:free` allows about 50 requests per day per account (the HotpotQA pilot stopped at 14/20 on this limit; that unfinished file is skipped by the analysis). The full experiments need thousands of calls: use the NVIDIA API (`BASE_URL=https://integrate.api.nvidia.com/v1`, `MODEL_ID=nvidia/nemotron-3-ultra-550b-a55b`, about 40 requests per minute), with `REQUEST_TIMEOUT=600` for long MATH replies.
- Settings in the environment win over `.env`, so one run can use another endpoint without editing it, e.g. `BASE_URL=http://localhost:11434/v1 MODEL_ID=qwen3:4b API_KEY=ollama REQUEST_TIMEOUT=600 python run_experiment.py ...`.
- The 20 pilot items are part of the 300-item evaluation sample. Do not use them to tune prompts.
- Debate: in `role_models`, `solver_1` and `solver_2` apply only to the first answers. The debate rounds use the roles `debater_1_round_<n>` and `debater_2_round_<n>`, which fall back to the default model unless they are listed too.
- Replies cut off by `max_tokens` are common on hard problems (see the MATH pilots). They are recorded: `finish_reason` is `"length"` for each such call, and every results file counts `cut_off_calls`. Check that count before trusting a comparison. Entries cached before 2026-12-14 have no `finish_reason`.

# Final experimental evaluation — December 16, 2026

## Evaluation coverage

The completed deadline-limited evaluation contains:

- 6 reasoning architectures
- 22 unique HotpotQA questions
- 11 unique MATH-500 questions (difficulty level 3+)
- 33 unique questions in total
- 198 main method-question observations
- 24 main experiment files
- 6 additional architectural ablations
- 188 passing automated software tests

The main evaluation uses:

- Model: `nvidia/nemotron-3.5-lightning-30b-a3b`
- Nominal completion-token budget: 8000
- Dataset seed: 0
- Identical questions across methods within each task

The original 300-item evaluation remains the planned
larger-scale benchmark, not the completed sample size.

## Final results

### HotpotQA

| Method | Accuracy | F1 | Mean total tokens |
|---|---:|---:|---:|
| Chain-of-Thought | 68.2% | 0.833 | 2483 |
| Self-Consistency | 77.3% | 0.871 | 7153 |
| Best-of-N | 81.8% | 0.894 | 13904 |
| Debate | 72.7% | 0.833 | 13000 |
| Orchestrator | 81.8% | 0.894 | 11371 |
| Critic-Refiner | 72.7% | 0.873 | 8662 |

### MATH-500 (Level 3+)

| Method | Accuracy | Mean total tokens |
|---|---:|---:|
| Chain-of-Thought | 72.7% | 3409 |
| Self-Consistency | 63.6% | 5851 |
| Best-of-N | 54.5% | 6337 |
| Debate | 45.5% | 7971 |
| Orchestrator | 54.5% | 7980 |
| Critic-Refiner | 54.5% | 6830 |

## Approximately matched compute

Realized prompt and completion tokens are used as a proxy
for computational consumption. Cross-family comparisons
are considered approximately token-matched when their
mean token difference is within 10% relative to the
single-agent baseline.

| Task | Single-agent | Multi-agent | Token gap | Accuracy |
|---|---|---|---:|---|
| HotpotQA | Best-of-N | Debate | 6.5% | 81.8% vs 72.7% |
| MATH | Best-of-N | Critic-Refiner | 7.78% | 54.5% vs 54.5% |

The HotpotQA Best-of-N versus Debate comparison produced:

- Accuracy difference: +9.09 percentage points
- Paired bootstrap 95% CI: [-9.09, 27.27]
- Exact McNemar p-value: 0.625

The observed difference is not statistically significant.

## Main findings

- CoT achieved the highest observed MATH accuracy while
  consuming the fewest tokens.
- Best-of-N and Orchestrator achieved the highest observed
  HotpotQA accuracy.
- Additional architectural complexity did not consistently
  improve accuracy in the ablation experiments.
- Strong single-agent baselines remained competitive in
  approximately token-matched comparisons.
- No method established a statistically significant
  accuracy advantage over CoT in the reported paired
  bootstrap comparisons.

## NeMo Gym integration

The `nemo_gym_integration/` directory contains:

- Resource-server verifier
- Benchmark scoring bridge
- Agent adapter for the existing reasoning methods
- Verifier and agent smoke tests
- Live NVIDIA inference smoke test
- Offline experiment replay

The final replay verified all 198 main observations:

- Matching observations: 198
- Mismatches: 0
- Scoring agreement: 100%

This establishes scoring consistency between the original
benchmark evaluator and the NeMo Gym verifier integration.
It is not a measure of model accuracy.

A full native NeMo Gym benchmark campaign was not run.

### NeMo Gym environment

NeMo Gym 0.4.0 was installed separately using Python 3.12
to avoid conflicts with the project's primary environment.

With Python 3.12 and uv available:

```bash
uv venv --python 3.12 "$HOME/nemo-gym-env"

uv pip install \
  --python "$HOME/nemo-gym-env/bin/python" \
  "nemo-gym==0.4.0"
```

Run the following from the repository root, with the
primary project environment already configured:

```bash
"$HOME/nemo-gym-env/bin/python" \
  -m nemo_gym_integration.smoke_verify

"$HOME/nemo-gym-env/bin/python" \
  -m nemo_gym_integration.smoke_agent
```

The live inference smoke test requires a configured
NVIDIA API endpoint and credentials:

```bash
"$HOME/nemo-gym-env/bin/python" \
  -m nemo_gym_integration.smoke_live
```

## Reproducing the final analysis

The saved experimental responses can be analyzed without
making new model inference requests.

From the primary project environment:

```bash
python -m pytest tests -q

python -m scripts.ablation_analysis

python -m scripts.final_math_analysis

python -m scripts.finalize_results
```

The final consolidation command also requires the
separate NeMo Gym environment described above.

These analysis commands use existing experiment files
and the corrected MATH result copies.

## Evaluation integrity

A LaTeX fraction normalization defect was corrected.
The regression-tested correction recognizes equivalent
fraction representations.

- 25 completed MATH experiment files audited
- 148 observations regraded
- 6 incorrect grades corrected
- Original experiment files preserved
- Original inference metrics preserved

Corrected copies are stored under `results/math_regraded/`.

One extended MATH Critic-Refiner experiment failed due
to a provider HTTP 502 error and was successfully retried.
The successful retry is included in the final evaluation
manifest.

## Research artifacts

- [Final research findings](results/final/RESEARCH_FINDINGS.md)
- [Evaluation manifest](results/final/evaluation_manifest.json)
- [NeMo Gym verification](results/final/nemo_verification_summary.json)
- [MATH combined results](results/math_combined/)
- [HotpotQA combined results](results/hotpotqa_combined/)
- [HotpotQA token matching](results/token_matching_combined/)
- [MATH token matching](results/token_matching_math/)
- [Paired ablations](results/ablation_analysis/paired_ablations.csv)
- [Final error analysis](results/final/error_analysis/)
- [Regrading audit](results/math_regraded/regrading_audit.json)

## Limitations

This is an exploratory, deadline-limited evaluation.

- The completed sample is smaller than the planned benchmark.
- Combined results include calibration questions.
- Most ablations contain only three questions.
- Sampling temperatures differ between methods.
- Equal allocated completion budgets do not guarantee
  equal actual token consumption.
- Token consumption is not an exact FLOP measurement.
- Mixed-model experiments introduce model-size confounding.
- Only two cross-family comparisons meet the chosen
  approximate token-matching tolerance.
- Full native NeMo Gym evaluation remains future work.

The results motivate larger controlled experiments rather
than establishing universal architectural superiority.
