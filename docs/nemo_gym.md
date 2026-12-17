# NeMo Gym integration

This document describes the optional NeMo Gym bridge for the *Single vs. Multi-Agent at
Equal Compute* project: how it connects to the existing code, how to set it up and
reproduce its checks, and what it does **not** establish.

The primary benchmark was run through the project's custom evaluation harness
(`run_experiment.py`, `scripts/run_heldout_evaluation.py`). NeMo Gym is used as a
standardised verification and agent interface on top of that harness. It is not a
replacement for it.

## 1. Architecture

```text
NeMo Gym agent adapter            nemo_gym_integration/live_agent.py  (POST /run)
        ↓  ground truth removed from the item before generation
Existing reasoning architectures  run_experiment.run_method (CoT, SC, Best-of-N,
        ↓                         Debate, Orchestrator, Critic-Refiner)
Saved / generated model response  final assistant text + token and call metadata
        ↓  wrapped as a Responses-API message
NeMo Gym resource server          resources_servers/equal_compute/app.py  (POST /verify)
        ↓  subprocess in the primary project interpreter
Existing programmatic graders     tasks/math_hard.score, tasks/hotpot_task.score
        ↓
Correctness, reward and F1
```

* **Resource server** (`EqualComputeResourcesServer`, a NeMo Gym `SimpleResourcesServer`).
  `/verify` takes `task` (`math` | `hotpotqa`), `gold` and a NeMo Gym `response`. It
  extracts the last assistant `output_text` message and returns `predicted`, `correct`,
  `reward` and, for HotpotQA, `f1`. Any other task value is rejected with HTTP 422.
* **Scoring bridge.** NeMo Gym 0.4.0 needs Python 3.12, and the project uses Python
  3.13. Rather than duplicating the graders, `score_answer()` runs the project's own
  scoring functions in the project interpreter through a short subprocess. As a result,
  NeMo Gym and the custom harness use the *same* grading code.
* **Agent adapter** (`EqualComputeAgent`, a NeMo Gym `SimpleResponsesAPIAgent`). `/run`
  takes `task`, `method`, `item`, `gold`, `budget`, `model` and `sample_id`. It calls the
  existing `run_method` in the project environment, then verifies the result with the
  resource server. It returns the verification fields plus `experiment_metrics`.
  `/responses` returns 501 because the methods are multi-call workflows, not one
  Responses-API call.
* **Replay** (`replay_results.py`). It posts saved responses to `/verify` and compares
  the results field by field with the scores saved by the harness. It makes no model
  calls.
* **Held-out selection** (`heldout_selection.py`, primary environment). It picks the
  held-out checkpoints to replay by calling the same validator used by
  `scripts/analyze_heldout.py` (`load_campaign`).

## 2. Environment setup

| Component | Version | Location |
|---|---|---|
| Primary project | Python 3.13 | `<repo>/.venv` |
| NeMo Gym environment | Python 3.12 | `$HOME/nemo-gym-env` (separate) |
| NeMo Gym package | `nemo-gym==0.4.0` | NeMo Gym environment only |

```bash
# Primary project (skip if .venv already works)
uv venv --python 3.13 .venv
source .venv/bin/activate
uv pip install -r requirements.txt
python -m pytest                       # regular suite

# Separate NeMo Gym environment. Do NOT install nemo-gym into .venv.
uv venv --python 3.12 "$HOME/nemo-gym-env"
uv pip install --python "$HOME/nemo-gym-env/bin/python" "nemo-gym==0.4.0"
"$HOME/nemo-gym-env/bin/python" --version
"$HOME/nemo-gym-env/bin/python" -c "import nemo_gym; print('NeMo Gym available')"
```

**Interpreter path.** The bridge calls the primary interpreter at `<repo>/.venv/bin/python`.
If your project environment is somewhere else, set it explicitly:

```bash
export EQUAL_COMPUTE_PYTHON=/path/to/project-env/bin/python
```

Run all NeMo Gym commands from the repository root, so that `nemo_gym_integration`,
`tasks` and `run_experiment` can be imported.

## 3. Verification

**MATH** (`tasks/math_hard.score`)
* Extraction: the content of the last `Answer:` line, or the `\boxed{}` inside it. If
  there is no such line, the last `\boxed{}` in the text (reasoning `<think>` blocks are
  stripped). Otherwise `predicted = None`.
* Equivalence (`is_equiv`): normalised LaTeX string match (`\dfrac`/`\tfrac`, `\left`/
  `\right`, degrees, `$`, `%`, `\text{}` and similar are removed). Then a numeric
  comparison with exact fractions, including corrected fraction normalisation, a number
  followed by a unit compared against a numeric gold, and an order-insensitive canonical
  form for sets and `\pm`. A missing answer is always incorrect. MATH has no F1
  (`f1 = null`).

**HotpotQA** (`tasks/hotpot_task.score`)
* Extraction: the text of the last `Answer:` line, with surrounding quotes and a
  trailing period removed.
* Exact match: standard SQuAD/HotpotQA normalisation (lower-case, remove punctuation and
  the articles *a/an/the*, collapse whitespace), then string equality.
* F1: token-level F1 on the normalised strings. If either side is `yes`, `no` or
  `noanswer` and they differ, F1 is 0. A missing answer gives `correct = false, f1 = 0.0`.

**Reward.** Binary: `reward = 1.0` if `correct`, else `0.0`, for both tasks. HotpotQA F1
is reported separately and does not change the reward.

**Ground-truth separation.** The adapter removes `gold` from `item` before generation.
Ground truth reaches only the verifier, through the top-level `gold` field. The mocked
adapter tests check that the method runner never receives `gold`, either at the top
level or inside the item.

**Token and call metadata.** The adapter copies `prompt_tokens`, `completion_tokens`,
`total_tokens`, `calls` and `cut_off_calls` from the method result into
`experiment_metrics`, together with `method` and the completion-token `budget`. If
`cut_off_calls` is missing, it is computed from the call trace as the number of calls
with `finish_reason == "length"`, but only when every call in the trace reports a
finish reason. Otherwise it stays `null` rather than being guessed. Missing token counts
also stay `null` and are never treated as zero.

## 4. Reproducibility

All commands run from the repository root. Only §4.5 uses the API.

### 4.1 Verifier endpoint checks (offline, 7 checks)

```bash
"$HOME/nemo-gym-env/bin/python" -m nemo_gym_integration.smoke_verify
# -> All 7 NeMo Gym endpoint tests passed.
```

The checks cover a correct, incorrect and missing answer for MATH, the same three for
HotpotQA, and rejection of an unsupported task (HTTP 422).

### 4.2 Agent adapter checks (offline, mocked inference, 12 checks)

```bash
"$HOME/nemo-gym-env/bin/python" -m nemo_gym_integration.smoke_agent
# -> All 12 agent adapter tests passed.
```

The checks run the six methods on both tasks. For each one they confirm the method name,
the completion-token budget (8000), token accounting (`total_tokens`), truncation
metadata (`cut_off_calls` from the trace), reward and correctness, and that no ground
truth reaches the method runner.

These 19 checks are separate from the regular `pytest` suite, which runs in the primary
environment and has no access to NeMo Gym.

### 4.3 Historical replay (198 observations, no inference)

```bash
"$HOME/nemo-gym-env/bin/python" -m nemo_gym_integration.replay_results \
    --manifest results/final/evaluation_manifest.json \
    --out results/nemo_gym_historical_rerun
```

The manifest lists the exact 24 experiment files: 6 methods, MATH from
`results/math_regraded/` and HotpotQA from `results/runs/`, with 11 MATH and 22 HotpotQA
questions. These include calibration questions.

### 4.4 Held-out replay (fixed snapshot, no inference)

```bash
"$HOME/nemo-gym-env/bin/python" -m nemo_gym_integration.replay_results \
    --heldout-source /path/to/snapshot/results/finalization \
    --out results/nemo_gym_heldout
```

* `heldout_selection.py` runs `scripts.analyze_heldout.load_campaign` on the snapshot. It
  checks dataset and plan hashes, gold answers, repeat sequences, the config of each job
  and that only one commit and one provider were used. Only the **contiguous prefix of
  complete batches** (all 12 jobs finished, 25 rows each) is replayed. This is exactly
  the set of observations that enters the held-out statistics. Partial batches are
  excluded and counted (`saved_observations_in_scan`).
* Each selected file's SHA-256 is checked again before replay, so a file that changes
  after validation aborts the run.
* Calibration, historical and held-out results are never combined. Each input mode reads
  one source and writes its own output directory.

### 4.5 Optional live smoke test (uses the shared API quota)

```bash
"$HOME/nemo-gym-env/bin/python" -m nemo_gym_integration.smoke_live
```

This makes one CoT call on a single arithmetic question (budget 1024) and needs `.env`
with an authorised NVIDIA key. Coordinate with the team before running it. It writes to
`results/nemo_gym/live_smoke.json` and will **overwrite** the saved historical artifact,
so run it in a disposable checkout if that file must be kept.

### 4.6 Output files and overwrite protection

`replay_results.py` writes `verification_replay.csv` (one row per observation) and
`verification_summary.json` to `--out`. The default `--out` is `results/nemo_gym`, as
before. If the target already has a summary, the script stops unless `--overwrite` is
given, so the original 198-observation artifacts in `results/nemo_gym/` and
`results/final/nemo_verification_summary.json` are kept.

The CSV keeps the original 13 columns and adds `prediction_match`, `correct_match`,
`reward_match` and `f1_match`. The summary keeps the original keys and adds
`field_mismatches`, `observations_by_task`, `run_date_utc`, `wall_clock_seconds`,
`model_calls` (0), `total_tokens` (0), the input description with hashes, and the
SHA-256 of every replayed file.

Comparison rules for each observation:

| Field | Original (harness) | NeMo Gym | Rule |
|---|---|---|---|
| Extracted answer | `predicted` | `predicted` | exact equality (including `None`) |
| Correctness | `correct` | `correct` | equality |
| Reward | `correct` | `reward` | `reward == float(correct)` |
| HotpotQA F1 | `f1` | `f1` | `abs diff ≤ 1e-4` |

## 5. Results

### 5.1 Endpoint and adapter checks (re-run 2026-12-17, NeMo Gym 0.4.0, Python 3.12.16)

| Check | Result |
|---|---|
| Verifier endpoint checks | 7 / 7 passed |
| Mocked agent adapter checks | 12 / 12 passed |
| Regular project tests (`python -m pytest`) | 267 passed (264 existing + 3 new) |

### 5.2 Historical replay

| Metric | Original (`results/final/nemo_verification_summary.json`) | Re-run 2026-12-17 (`results/nemo_gym_historical_rerun/`) |
|---|---|---|
| Verified observations | 198 | 198 (66 MATH, 132 HotpotQA) |
| Matching observations | 198 | 198 |
| Mismatches | 0 | 0 (prediction 0, correct 0, reward 0, F1 0) |
| Scoring agreement | 100% | 100% |

The re-run's per-observation CSV is identical to the saved
`results/nemo_gym/verification_replay.csv` on all original columns, row by row. It took
about 5 s, with no model calls and 0 tokens.

### 5.3 Held-out replay

**Pending.** The held-out checkpoints (target 1,800 observations: 30 MATH + 30 HotpotQA
questions × 6 methods × 5 repeats) are not in the repository yet. Results will be added
to `results/nemo_gym_heldout/` once a fixed snapshot is replayed with §4.4. Until then
**no held-out observation has been verified through NeMo Gym.**

The pipeline itself was tested end to end on a synthetic snapshot with the same
structure as the real one (300 observations). With consistent data it reported 0
mismatches. One deliberately flipped saved score was reported as exactly one
correctness mismatch and one reward mismatch. A snapshot with a changed gold answer was
rejected before any output was written. At the historical rate, a full 1,800-observation
replay should take about a minute.

## 6. Limitations

* The primary benchmark was run through the project's **custom evaluation harness**,
  not natively in NeMo Gym. The project brief allows a custom harness when full NeMo
  Gym integration is impractical.
* The NeMo Gym integration has been validated through **endpoint checks, mocked
  adapter tests, saved-response replay and one limited live smoke test** (one CoT call,
  one arithmetic question: predicted 437, reward 1.0, 638 tokens, 0 cut-off calls).
* **A full native NeMo Gym benchmark campaign has not been completed.**
* `resources_servers/equal_compute/configs/equal_compute.yaml` is the generated native
  config. Its dataset paths (`data/train.jsonl`, `validation.jsonl`, `example.jsonl`)
  are **placeholders**: the files do not exist and `verified: false` is left as is. It
  must not be presented as a fully configured native benchmark.
* The live adapter uses the **historical default sampling temperatures**: 0.7 for
  Self-Consistency and Best-of-N, 0.0 for the other methods. The held-out campaign used
  one common temperature of **0.7** for every method, so live adapter runs are not
  directly comparable with held-out results.
* **Scoring agreement measures integration consistency, not model accuracy.** Both
  paths call the same graders, so 100% agreement shows that the NeMo Gym interface
  reproduces the harness's scores. It is not independent evidence that those scores are
  correct, and it does not mean 100% accuracy (only 138 of the 198 historical
  observations have reward 1).
* The verifier starts one Python subprocess per observation because of the
  3.12 / 3.13 environment split. This is fine for replay, but it is overhead a native
  deployment would avoid.
