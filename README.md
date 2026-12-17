# Single vs. Multi-Agent at Equal Compute

**American University of Armenia · Introduction to Natural Language Processing · Project E**

This project investigates when multi-agent LLM reasoning helps or hurts relative to strong single-agent baselines under comparable computational constraints. We implement six reasoning methods, evaluate them on mathematical reasoning and multi-hop question answering, and compare accuracy, actual token usage, model calls, latency, and generation failures. We additionally study architecture ablations, adaptive escalation, and adversarial-agent robustness.

## 1. Project status and evaluation scope

The integrated implementation passed **267 automated pytest tests** on December 17, 2026 (193 original finalization tests, 12 analysis tests, 59 innovation tests, and 3 NeMo Gym checkpoint-selection tests). Separately, the NeMo Gym environment passed 7 verifier checks and 12 mocked agent-adapter checks. The primary benchmark uses our custom evaluation harness; the optional NeMo Gym bridge is described in Section 10.

| Campaign | Unique questions | Executions per question per method | Observations | Purpose |
|---|---:|---:|---:|---|
| Historical evaluation | 33 (11 MATH, 22 HotpotQA) | 1 | 198 | Initial comparison and exploratory evidence |
| Budget calibration | 10 (5 per task) | 1 at each of 2 budgets | 120 | Select budgets using token cost only |
| Held-out evaluation (completed) | 60 (30 per task) | 5 | 1,800 | Primary controlled comparison, all six balanced batches |

**Results status:** the quantitative results below are the complete six-batch evaluation of December 17, 2026, validated by the offline analysis scripts. The historical, calibration, and held-out observations are separate campaigns and are not pooled for primary inference. All primary statistics use the same complete held-out snapshot.

## 2. Reasoning architectures

All methods use the same model-call interface in `llm.py`. The three multi-agent workflows are implemented using LangGraph.

| Family | Method | Mechanism | Logical calls per execution |
|---|---|---|---:|
| Single | `cot` | One chain-of-thought answer | 1 |
| Single | `self_consistency` | Independent candidate solutions and normalized majority vote | k |
| Single | `best_of_n` | Candidate generation followed by model-based verification and selection | k to 2k |
| Multi | `debate` | Two solvers, synchronous debate revisions, final judge | 3 + 2 × rounds |
| Multi | `orchestrator` | Planner, parallel-capable workers, final synthesis | workers + 2 |
| Multi | `critic_refiner` | Solver, critic, and refiner | 3 |

The completion-token budget is divided between calls. CoT receives the whole budget; Self-Consistency splits it among samples; Best-of-N assigns separate shares to candidates and verifiers; Debate and Orchestrator split it across their calls; Critic–Refiner uses a 40/20/40 split. Gold answers are reserved for programmatic evaluation, not model-based candidate selection.

See [agent documentation](agents/README.md) and the implementations in `agents/` and `baselines/`.

## 3. Data and scoring

| Dataset | Source and split | Role | Scoring |
|---|---|---|---|
| GSM8K | `openai/gsm8k`, test | Initial 20-question CoT pilot | Numeric answer matching |
| MATH-500 | `HuggingFaceH4/MATH-500`, test; difficulty levels 3–5 in the primary campaign | Mathematical reasoning | Extracted final answer, normalization and numeric equivalence where supported |
| HotpotQA | `hotpotqa/hotpot_qa`, distractor, validation | Multi-hop QA with supplied context documents | Normalized exact match (EM) and token F1 |

The GSM8K pilot achieved 20/20 correct, motivating a harder mathematical benchmark. Earlier pilot data and historical comparisons are retained as separate artifacts. A fraction-normalization defect in the MATH grader was corrected; the historical primary results use regraded copies, while original inference files are preserved.

The primary evaluation uses the committed [dataset manifest](results/finalization/dataset_manifest.json), with seed 0, five calibration and 30 held-out questions per task. The manifest records excluded historical question IDs. The calibration and held-out sets are disjoint from each other and from the recorded historical questions and excluded pilot slices.

## 4. Compute matching and experimental design

We use **realized prompt + completion tokens** as a proxy for computational consumption, not as an exact measure of FLOPs. A common nominal completion budget does not ensure equal actual compute, especially when architectures repeat context or exchange intermediate responses.

### Calibration

- Model: `nvidia/nemotron-3.5-lightning-30b-a3b` (NVIDIA hosted API).
- Temperature: 0.7 for every architecture in the new campaign.
- Calibration grid: 4,000 and 8,000 completion tokens, all six methods, five questions per task, one execution per configuration and question.
- Candidate configurations: 24; observations: 120.
- Matching criterion: `abs(mean_multi_tokens - mean_single_tokens) / mean_single_tokens <= 0.10`.
- Budget selection enumerates one budget per architecture and prioritizes coverage of matched multi-agent methods, then single-agent methods, then matched pairs, followed by gap and budget tie-breakers. Accuracy is not used to choose budgets.

The resulting frozen configuration is:

| Method | MATH completion budget | HotpotQA completion budget |
|---|---:|---:|
| CoT | 8,000 | 4,000 |
| Self-Consistency (k=3) | 8,000 | 8,000 |
| Best-of-N (k=3, verifier share=0.4) | 8,000 | 4,000 |
| Debate (1 round) | 4,000 | 4,000 |
| Orchestrator (2 workers, concurrency=1) | 4,000 | 8,000 |
| Critic–Refiner (standard critic) | 8,000 | 4,000 |

### Held-out repeated sampling

Each balanced batch contains five questions per task, six methods and five executions of each full method per question (300 observations). Distinct sample namespaces and repetition IDs prevent unintended cache reuse. All methods use the same questions within a task. The full design contains six batches (1,800 observations, at most 6,600 logical calls).

Checkpoints are saved atomically after each completed execution. Resume validation checks the dataset fingerprint, method configuration, model, provider, sample namespace, Git commit and expected sequence of question/repetition IDs. The plan also records hashes of the dataset manifest and calibration summary. Only a contiguous prefix of complete balanced batches enters the primary analysis.

### Statistical analysis

The primary analysis reports accuracy, HotpotQA F1, token counts, logical calls, cached calls, wall-clock time, missing answers and truncation. Confidence intervals use a percentile bootstrap with 10,000 resamples and seed 0. The question is the resampling unit: all five repeats are kept together. Paired differences are calculated on shared questions, then bootstrapped at question level. Pairwise intervals are unadjusted for multiple comparisons.

All nine cross-family comparisons per task are reported. Calibration-selected matches that remain within tolerance on held-out data are distinguished from exploratory matches found afterward. Missing token counts are not imputed as zero. A confidence interval containing zero is not evidence of equivalence.

## 5. Primary results — complete six-batch evaluation

The validated held-out evaluation contains **1,800 observations, 6,265 logical calls, 0 cached calls, 12,001,743 total tokens, and 60 unique questions**. There are no missing total-token counts. Recorded prompt and completion totals are 5,633,281 and 6,368,462, respectively. Accumulated job wall time is 61,088.80 seconds (16.97 hours), not measured accelerator time.

### MATH-500 (levels 3–5)

| Method | Accuracy / EM (95% CI) | F1 | Mean total tokens | Truncated executions |
|---|---:|---:|---:|---:|
| CoT | 84.0% (70.7%–95.3%) | — | 2,467 | 12/150 |
| Self-Consistency | 78.0% (63.3%–91.3%) | — | 4,970 | 47/150 |
| Best-of-N | 70.0% (54.0%–84.7%) | — | 6,509 | 128/150 |
| Debate | 18.0% (8.0%–28.7%) | — | 5,132 | 137/150 |
| Orchestrator | 28.0% (14.7%–42.7%) | — | 4,809 | 150/150 |
| Critic–Refiner | 63.3% (49.3%–76.7%) | — | 6,053 | 86/150 |

### HotpotQA (distractor)

| Method | Accuracy / EM (95% CI) | F1 | Mean total tokens | Truncated executions |
|---|---:|---:|---:|---:|
| CoT | 65.3% (50.0%–80.0%) | 0.828 | 2,352 | 5/150 |
| Self-Consistency | 65.3% (50.0%–80.0%) | 0.833 | 7,038 | 12/150 |
| Best-of-N | 59.3% (43.3%–74.7%) | 0.716 | 10,418 | 149/150 |
| Debate | 18.0% (8.7%–28.0%) | 0.215 | 11,366 | 144/150 |
| Orchestrator | 60.0% (43.3%–76.7%) | 0.770 | 11,230 | 117/150 |
| Critic–Refiner | 46.7% (31.3%–62.0%) | 0.557 | 7,668 | 141/150 |

### Approximately token-matched comparisons

All five calibration-selected matches persisted on the complete held-out dataset. Six of 18 cross-family comparisons met the realized 10% tolerance, including one exploratory match.

| Task | Single vs. multi | Realized token gap | Accuracy change (multi minus single), pp | 95% paired CI, pp | Match status |
|---|---|---:|---:|---|---|
| MATH | Self-Consistency vs. Debate | 3.2% | −60.0 | [−74.0, −45.3] | Confirmed calibration match |
| MATH | Self-Consistency vs. Orchestrator | 3.2% | −50.0 | [−66.0, −34.0] | Confirmed calibration match |
| MATH | Best-of-N vs. Critic–Refiner | 7.0% | −6.7 | [−16.7, +2.0] | Confirmed calibration match |
| HotpotQA | Self-Consistency vs. Critic–Refiner | 9.0% | −18.7 | [−27.3, −10.7] | Exploratory match |
| HotpotQA | Best-of-N vs. Debate | 9.1% | −41.3 | [−53.3, −29.3] | Confirmed calibration match |
| HotpotQA | Best-of-N vs. Orchestrator | 7.8% | +0.7 | [−6.7, +8.0] | Confirmed calibration match |

Four of the six matched comparisons have unadjusted paired 95% confidence intervals entirely favoring the single-agent method (three of five calibration-selected matches and the exploratory match). The remaining two intervals include zero. No matched comparison establishes a multi-agent accuracy advantage. CoT achieved the highest observed MATH accuracy and tied Self-Consistency in HotpotQA EM while consuming the fewest tokens on both tasks. Self-Consistency had a slightly higher HotpotQA F1. These are findings about the tested model, tasks and configurations, not universal claims.

### Budget fragmentation and failure analysis

Across the held-out campaign, accuracy was 82.0% without truncation (551/672) and 38.4% with at least one truncated call (433/1,128). All 579 missing-answer executions experienced truncation. In total, 3,086 of 6,265 logical calls (49.3%) were truncated. MATH Debate was correct in 13/13 non-truncated executions and 14/137 truncated executions. MATH Orchestrator had at least one truncated call in all 150 executions; its planner and first worker each reached the limit in 144/150 calls (96.0%). HotpotQA Best-of-N verifiers were each truncated in 92/97 issued calls (94.8%).

These descriptive associations are consistent with budget fragmentation as a mechanism of failure, but do not establish causality. Question difficulty, call count, prompts and allocation strategy may also contribute.

## 6. Architectural ablations

Six historical exploratory comparisons were run on HotpotQA at a nominal 8,000-token completion allowance, with shared question IDs and matched temperatures within each comparison.

| Change | Shared questions | Accuracy before → after | Realized token change |
|---|---:|---:|---:|
| Self-Consistency samples: 3 → 5 | 10 | 80% → 70% | +59.04% |
| Debate rounds: 1 → 2 | 3 | 100% → 100% | +48.51% |
| Orchestrator workers: 2 → 3 | 3 | 100% → 100% | +14.46% |
| Critic strictness: standard → strict | 3 | 100% → 100% | −1.84% |
| Best-of-N verifier share: 40% → 25% | 3 | 100% → 100% | −7.24% |
| Debate judge: Lightning → Ultra | 3 | 100% → 100% | −3.42% |

These ablations are exploratory. Most use only three questions with baseline accuracy at ceiling; strict-critic and mixed-model conditions reused some cached calls. Token counts for different model sizes do not establish equal compute. See [paired ablation results](results/ablation_analysis/paired_ablations.csv).

## 7. Innovation

### Adaptive gating

A single-agent attempt is followed by multi-agent escalation only when observable failure or uncertainty signals warrant it. The gate does not use the reference answer or correctness reward. Both stages' costs are counted. See [adaptive gating methodology](docs/adaptive_gating.md).

The historical offline simulation used compatible CoT and Critic–Refiner responses from the historical evaluation:

| Task | Questions | CoT accuracy | Critic–Refiner accuracy | Gating accuracy | Gating mean tokens | Savings vs. Critic–Refiner |
|---|---:|---:|---:|---:|---:|---:|
| MATH | 11 | 72.73% | 54.55% | 72.73% | 5,806 | 14.99% |
| HotpotQA | 22 | 68.18% | 72.73% | 72.73% | 2,885 | 66.70% |

CoT remained more token-efficient on MATH. These are counterfactual results using saved responses, not evidence from a live adaptive workflow. See [summary](results/innovation/gating_summary.csv), [predictions](results/innovation/gating_predictions.json), and [comparison plot](results/innovation/gating_comparison.png).

### Adversarial-agent robustness

Debate supports an optional adversarial solver and an optional robust judge. The implementation includes mocked tests, judge diagnostics, cost accounting and controlled pilot scripts. Normal and adversarial configurations use distinct identities, and the adversarial solver is not given the gold answer. The adversarial and robust-judge conditions are implemented and tested with mocked inference, but no live robustness results are included in this submission snapshot. See [robustness methodology](docs/adversarial_robustness.md).

## 8. Installation and environment

Run commands from the repository root. Use Python 3.13 and `uv`. Dependencies are pinned in `requirements.txt`.

```bash
uv venv --python 3.13 .venv
source .venv/bin/activate
uv pip install -r requirements.txt
python -m pytest
```

Offline analysis and ordinary mocked tests do not require an API key. For **live inference only**, create a local configuration if one does not exist:

```bash
cp .env.example .env
```

Set the following values in `.env` (replace the key placeholder locally):

```dotenv
BASE_URL=https://integrate.api.nvidia.com/v1
MODEL_ID=nvidia/nemotron-3.5-lightning-30b-a3b
API_KEY=<your-authorized-NVIDIA-key>
REQUESTS_PER_MINUTE=20
REQUEST_TIMEOUT=180
```

The request rate is configurable; the example rate is a project setting, not a guaranteed provider quota. Provider limits and model availability may change. Use authorized credentials and do not commit `.env`, keys, virtual environments or caches. Environment variables take precedence over `.env`. Every model call goes through `llm.chat()`, with caching and retries for supported transient failures. The call log records logical calls including cache hits; actual HTTP attempts may differ from logical call counts.

## 9. Reproducing the results

### A. Offline reproduction from saved checkpoints (recommended)

Use the integrated submission code. The completed raw checkpoints, calibration results, dataset manifest and frozen plan are included under `results/finalization/` in the repository and have been validated by the offline analyzers. No API key is required to reproduce statistics from these saved files.

```bash
python -m pytest
python -m scripts.ablation_analysis

python -m scripts.analyze_heldout \
  --source results/finalization \
  --out results/reproduced_heldout \
  --max-batches 6

python -m scripts.analyze_failures \
  --source results/finalization \
  --out results/reproduced_failures \
  --coverage results/reproduced_heldout/evaluation_coverage.json
```

The example above reproduces the statistical and failure analyses of the saved six-batch evaluation without generating new model responses. Use a new output directory each time; the analysis scripts refuse to overwrite existing analysis directories. The failure analyzer verifies that its included checkpoint hashes agree with the primary analysis coverage manifest.

The primary analyzer generates `method_summary.csv`, `paired_comparisons.csv`, `token_matching.csv`, `truncation_analysis.csv`, `evaluation_coverage.json`, `RESEARCH_FINDINGS.md` and five plots. The failure analyzer generates `role_summary.csv`, `failure_strata.csv`, `execution_failures.csv`, `evaluation_coverage.json` and `FAILURE_FINDINGS.md`.

Reproduce historical gating with `python -m scripts.evaluate_gating` in a disposable copy of the repository, as the script writes to the existing `results/innovation/` output paths. The historical analysis and regrading scripts are retained for historical reproduction, not for consolidation of the new primary campaign.

### B. Live reproduction (expensive; not needed to check saved results)

The original calibration was executed on commit `ec5ee40`; the original held-out run was executed on commit `9879173`. Preserve these commits for exact source provenance. The integrated submission branch contains later innovation and analysis work and must not be used to resume the original checkpoints. For a fresh campaign, use a separate clean checkout/worktree at the appropriate source revision, and preserve the committed dataset manifest. Do not regenerate the manifest after the benchmark has started: the preparation script scans existing result IDs, so rerunning it can select different questions.

At the calibration source revision, with the original committed manifest and a configured authorized API key:

```bash
python -m scripts.calibrate_budgets --dry-run
python -u -m scripts.calibrate_budgets
```

To reproduce the original held-out protocol from the saved calibration, use commit `9879173` and the matching `calibration_summary.csv` and dataset manifest; use the saved frozen plan for the original campaign. For new inference, use a separate clean results directory/worktree and do not mix new results with the published checkpoints.

```bash
python -m scripts.run_heldout_evaluation --dry-run
python -u -m scripts.run_heldout_evaluation --batches 6
```

On macOS, prefix the second command with `caffeinate -i` to prevent idle sleep. To resume an interrupted original job, run the same command in its original checkout with unchanged Git commit, dataset, calibration, provider, model and options. `--batches` is a cumulative prefix, not the number of additional batches. Do not rerun calibration or overwrite the plan while held-out checkpoints exist. New hosted inference is stochastic and is not guaranteed to reproduce the same responses.

For one-off experiments, see `python run_experiment.py --help`. The runner supports `--resume`, `--out-dir`, `--sample-namespace`, `--repeats`, method-specific arguments and model overrides.

### C. Innovation pilots

Dry runs do not call a model:

```bash
python -m scripts.run_innovation_pilot --experiment gating --dry-run
python -m scripts.run_innovation_pilot --experiment adversarial --dry-run
```

See the corresponding methodology documents for the live pilot commands and their limitations. Run live pilots only with authorized API access, separate output identities and sufficient quota. Do not mix pilot results with primary evaluation observations.

## 10. NeMo Gym integration

The `nemo_gym_integration/` directory contains an optional resource-server verifier, scoring bridge, agent adapter for all six primary methods, smoke checks and saved-response replay. NeMo Gym 0.4.0 runs in a separate Python 3.12 environment and invokes the existing programmatic graders in the primary Python 3.13 environment. Gold answers are separated from generation; the verifier returns an extracted answer, correctness, binary reward and HotpotQA F1.

### Completed verification

| Verification | Result |
|---|---:|
| Regular integrated project tests | 267/267 passed |
| NeMo Gym verifier endpoint checks | 7/7 passed |
| NeMo Gym mocked agent-adapter checks | 12/12 passed |
| Historical saved-response replay (re-run December 17) | 198/198 scoring agreements |
| Historical replay mismatches (prediction, correctness, reward, F1) | 0 in each field |
| Historical live inference smoke test | 1 CoT arithmetic question, correct |
| Full held-out replay (1,800 observations) | Supported, not performed in this submission snapshot |
| Full native NeMo Gym benchmark | Not performed |

The 19 NeMo Gym smoke checks are separate from the regular pytest suite. The historical replay confirms interface consistency with the custom harness using the same grading functions; it is not independent verification of answer correctness or a claim of 100% model accuracy. The historical re-run used no model calls or inference tokens.

### Setup and reproduction

See [the complete NeMo Gym guide](docs/nemo_gym.md) for architecture, scoring rules, setup and reproduction details. With the primary project environment already installed, create a separate environment for NeMo Gym:

```bash
uv venv --python 3.12 "$HOME/nemo-gym-env"
uv pip install --python "$HOME/nemo-gym-env/bin/python" "nemo-gym==0.4.0"
"$HOME/nemo-gym-env/bin/python" -m nemo_gym_integration.smoke_verify
"$HOME/nemo-gym-env/bin/python" -m nemo_gym_integration.smoke_agent
```

The scoring bridge defaults to `.venv/bin/python` at the repository root. Set `EQUAL_COMPUTE_PYTHON` to the absolute path of the primary project interpreter if it is elsewhere. Run the commands from the repository root. Do not install NeMo Gym into the primary environment.

To reproduce the historical saved-response replay without inference:

```bash
"$HOME/nemo-gym-env/bin/python" -m nemo_gym_integration.replay_results \
  --manifest results/final/evaluation_manifest.json \
  --out results/nemo_gym_historical_reproduced
```

The saved [historical re-run summary](results/nemo_gym_historical_rerun/verification_summary.json) and per-observation CSV are included in the repository. The replay script also supports the complete held-out campaign as an optional offline check:

```bash
"$HOME/nemo-gym-env/bin/python" -m nemo_gym_integration.replay_results \
  --heldout-source results/finalization \
  --out results/nemo_gym_heldout \
  --max-batches 6
```

This optional command selects only the validated complete balanced batches and verifies checkpoint SHA-256 hashes. Use a new output directory to preserve existing verification artifacts. The held-out replay was not required for the primary custom-harness analysis and is not claimed as completed. The new 1,800-observation campaign was instead validated directly by the custom harness and offline analysis scripts.

The native YAML configuration still contains placeholder dataset paths and is not a verified native benchmark configuration. The live adapter uses historical method-specific temperatures rather than the common held-out temperature of 0.7. The optional `smoke_live` command requires an authorized API key and overwrites the historical smoke artifact, so use a disposable checkout if repeating it.

## 11. Repository structure and artifacts

```text
agents/                       LangGraph workflows and adaptive gating
baselines/                    CoT, Self-Consistency, Best-of-N
tasks/                        Dataset loaders and programmatic graders
llm.py                        Hosted API interface, cache, throttling
run_experiment.py             Resumable experiment runner
scripts/                      Calibration, evaluation and offline analysis
nemo_gym_integration/         Optional verification and agent bridge
docs/                         Innovation and NeMo Gym methodology
tests/                       Offline automated tests
results/
  final/                      Historical evaluation (198 observations)
  math_regraded/              Corrected historical MATH grades
  ablation_analysis/          Six paired historical ablations
  innovation/                 Historical gating results and pilot artifacts
  finalization/               Frozen manifest, calibration and held-out checkpoints
  heldout_analysis_final/     Primary statistical tables, figures and coverage
  failure_analysis_final/     Role-level and execution-level failure analysis
  nemo_gym_historical_rerun/  Reproduced historical NeMo Gym verification
```

Existing historical artifacts:
- [Historical findings](results/final/RESEARCH_FINDINGS.md)
- [Historical experiment manifest](results/final/evaluation_manifest.json)
- [Historical NeMo Gym summary](results/final/nemo_verification_summary.json)
- [Reproduced historical NeMo Gym verification](results/nemo_gym_historical_rerun/verification_summary.json)
- [NeMo Gym methodology and reproduction instructions](docs/nemo_gym.md)
- [MATH grading audit](results/math_regraded/regrading_audit.json)

Final held-out artifacts (included in the repository):

- `results/finalization/calibration/`, `calibration_summary.csv`, `calibration_pairs.csv`, `heldout_plan.json`, and the completed `heldout/` checkpoints used in the frozen snapshot.
- `results/heldout_analysis_final/` — primary statistical tables, coverage manifest and figures.
- `results/failure_analysis_final/` — role-level and execution-level failure analysis from the same snapshot.

## 12. Limitations and conclusion

- The repeated-sampling design has substantially more executions than the historical campaign, but only 30 unique questions per task. Repetitions are not additional independent benchmark items.
- Only a subset of cross-family comparisons is approximately token-matched; the match criterion operates on means, not per-question compute. Total tokens are not measured FLOPs or monetary cost.
- A single primary model, two tasks, two calibration budgets and specific architectural configurations constrain generalizability.
- The historical and held-out campaigns have different temperatures and questions; their results are not directly pooled.
- Small ablations, cache reuse and heterogeneous model sizes limit conclusions. The bootstrap intervals are unadjusted for multiple comparisons.
- Truncation associations are observational; offline gating is not live validation. Adversarial robustness has been implemented and tested, but live robustness effects are not established by the included evidence.
- Native end-to-end NeMo Gym benchmarking was not completed; the custom harness is the primary evaluation engine. Historical replay verified scoring consistency on 198 observations, while the optional replay of the 1,800 held-out observations is not included. Both interfaces share the same underlying graders.

The verified results show that additional agent interactions do not automatically improve reasoning under comparable realized token consumption. Strong single-agent baselines can outperform multi-agent alternatives, particularly when the generation budget is fragmented across multiple calls. Adaptive escalation and improved budget allocation motivate further study.
