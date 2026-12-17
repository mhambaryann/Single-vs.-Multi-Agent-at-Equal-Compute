# Single vs. Multi-Agent at Equal Compute

**American University of Armenia · Introduction to Natural Language Processing · Project E**

This project investigates when multi-agent LLM reasoning helps or hurts relative to strong single-agent baselines under comparable computational constraints. We implement six reasoning methods, evaluate them on mathematical reasoning and multi-hop question answering, and compare accuracy, actual token usage, model calls, latency, and generation failures. We additionally study architecture ablations, adaptive escalation, and adversarial-agent robustness.

## 1. Project status and evaluation scope

The integrated implementation passed **264 automated pytest tests** before the final NeMo Gym documentation update. The primary benchmark uses our custom evaluation harness; the optional NeMo Gym bridge is described separately below.

| Campaign | Unique questions | Executions per question per method | Observations | Purpose |
|---|---:|---:|---:|---|
| Historical evaluation | 33 (11 MATH, 22 HotpotQA) | 1 | 198 | Initial comparison and exploratory evidence |
| Budget calibration | 10 (5 per task) | 1 at each of 2 budgets | 120 | Select budgets using token cost only |
| Held-out evaluation (verified snapshot) | 50 (25 per task) | 5 | 1,500 | Primary controlled comparison, batches 1–5 |
| Held-out evaluation (planned full campaign) | 60 (30 per task) | 5 | 1,800 | All six balanced batches |

**Results status:** the quantitative results below are the verified five-batch snapshot of December 17, 2026. The sixth batch is not included in these numbers. The historical, calibration, and held-out observations are separate campaigns and are not pooled for primary inference. The final submission must identify one frozen held-out snapshot and use it consistently in the README, report, and figures.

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

## 5. Primary results — five-batch snapshot

The verified snapshot contains **1,500 observations, 5,219 logical calls, 0 cached calls, 9,908,915 total tokens, and 50 unique questions**. Accumulated recorded job wall time is 50,031.27 seconds (13.90 hours), not measured accelerator time.

### MATH-500 (levels 3–5)

| Method | Accuracy / EM (95% CI) | F1 | Mean total tokens | Truncated executions |
|---|---:|---:|---:|---:|
| CoT | 85.6% (71.2%–97.6%) | — | 2,358 | 11/125 |
| Self-Consistency | 84.0% (68.0%–96.0%) | — | 4,788 | 37/125 |
| Best-of-N | 76.0% (60.0%–90.4%) | — | 6,448 | 105/125 |
| Debate | 17.6% (8.0%–28.0%) | — | 5,083 | 115/125 |
| Orchestrator | 29.6% (15.2%–44.8%) | — | 4,727 | 125/125 |
| Critic–Refiner | 68.0% (53.6%–81.6%) | — | 5,903 | 70/125 |

### HotpotQA (distractor)

| Method | Accuracy / EM (95% CI) | F1 | Mean total tokens | Truncated executions |
|---|---:|---:|---:|---:|
| CoT | 61.6% (44.8%–77.6%) | 0.803 | 2,376 | 5/125 |
| Self-Consistency | 62.4% (45.6%–78.4%) | 0.815 | 7,101 | 12/125 |
| Best-of-N | 55.2% (38.4%–72.0%) | 0.677 | 10,193 | 124/125 |
| Debate | 18.4% (8.0%–29.6%) | 0.222 | 11,298 | 120/125 |
| Orchestrator | 56.0% (36.8%–74.4%) | 0.733 | 11,323 | 103/125 |
| Critic–Refiner | 41.6% (25.6%–58.4%) | 0.512 | 7,672 | 117/125 |

### Approximately token-matched comparisons

Three of five calibration-selected matches persisted on the held-out snapshot; four of 18 cross-family comparisons were within the realized 10% tolerance, including one exploratory match.

| Task | Single vs. multi | Realized token gap | Accuracy change (multi minus single), pp | 95% paired CI, pp | Match status |
|---|---|---:|---:|---|---|
| MATH | Self-Consistency vs. Debate | 6.2% | −66.4 | [−80.8, −51.2] | Confirmed calibration match |
| MATH | Self-Consistency vs. Orchestrator | 1.3% | −54.4 | [−71.2, −36.8] | Confirmed calibration match |
| MATH | Best-of-N vs. Critic–Refiner | 8.4% | −8.0 | [−19.2, +1.6] | Confirmed calibration match |
| HotpotQA | Self-Consistency vs. Critic–Refiner | 8.0% | −20.8 | [−31.2, −11.2] | Exploratory match |

No realized matched comparison established an advantage for a multi-agent method in this snapshot. CoT achieved the highest observed MATH accuracy and lowest average token consumption on both tasks. Self-Consistency slightly exceeded CoT in HotpotQA EM and F1, at substantially higher token consumption. These are findings about the tested model, tasks and configurations, not universal claims about multi-agent reasoning.

### Budget fragmentation and failure analysis

The role-level analysis examines allocated and consumed completion tokens, known finish reasons, truncation and answer extraction. Across the snapshot, accuracy was 82.4% without truncation (458/556) and 38.3% with at least one truncated call (362/944). All 481 missing-answer executions had at least one truncated call. MATH Debate was correct in 10/10 non-truncated executions but only 12/115 truncated executions. MATH Orchestrator had at least one truncated call in every execution. Best-of-N verifiers also exhibited frequent truncation.

These descriptive associations suggest that splitting a constrained generation budget across multiple calls can be disadvantageous. They do not establish a causal effect of truncation; question difficulty, call count, prompts and allocation strategy may also contribute.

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

Debate supports an optional adversarial solver and an optional robust judge. The implementation includes mocked tests, judge diagnostics, cost accounting and controlled pilot scripts. Normal and adversarial configurations use distinct identities, and the adversarial solver is not given the gold answer. Live empirical results are not yet included in this snapshot. See [robustness methodology](docs/adversarial_robustness.md).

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

Use the integrated submission code. The raw results and frozen plan must be available under `results/finalization/` or at an explicitly provided source path. They are still being collected in the evaluation worktree at the time of this README snapshot and must be copied into the final submission before release.

```bash
python -m pytest
python -m scripts.ablation_analysis

python -m scripts.analyze_heldout \
  --source results/finalization \
  --out results/reproduced_heldout \
  --max-batches 5

python -m scripts.analyze_failures \
  --source results/finalization \
  --out results/reproduced_failures \
  --coverage results/reproduced_heldout/evaluation_coverage.json
```

The example above reproduces the five-batch snapshot. Change `--max-batches` to 6 only when reproducing the confirmed six-batch release. Use a new output directory each time; the analysis scripts refuse to overwrite existing analysis directories. The failure analyzer verifies that its included checkpoint hashes agree with the primary analysis coverage manifest.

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

The `nemo_gym_integration/` directory contains a resource-server verifier, scoring bridge, adapter for the six methods, smoke checks and saved-response replay. The bridge invokes the existing programmatic graders in the primary project Python environment. The historical integration uses a separate Python 3.12 environment with NeMo Gym 0.4.0.

Existing evidence includes a successful live CoT smoke test and an offline replay of 198 historical observations, with **198/198 scoring agreements and zero mismatches**. This is integration consistency using the same underlying scorers, not independent verification of accuracy. Seven verifier checks and twelve mocked adapter checks were previously performed. These are separate from the regular pytest suite.

Optional setup, on a separate environment (do not install into the main `.venv`):

```bash
uv venv --python 3.12 "$HOME/nemo-gym-env"
uv pip install --python "$HOME/nemo-gym-env/bin/python" "nemo-gym==0.4.0"
"$HOME/nemo-gym-env/bin/python" -m nemo_gym_integration.smoke_verify
"$HOME/nemo-gym-env/bin/python" -m nemo_gym_integration.smoke_agent
```

The bridge expects `.venv/bin/python` at the project root; set `EQUAL_COMPUTE_PYTHON` to use another project interpreter. The smoke checks above are offline; `smoke_live` would require an API key and live inference. Saved responses are replayed without inference via `python -m nemo_gym_integration.replay_results` with `--manifest results/final/evaluation_manifest.json` (historical) or `--heldout-source <snapshot>` (complete held-out batches only), each with its own `--out`; an existing summary is never overwritten without `--overwrite`. A dated re-run of the historical replay (198/198, 0 mismatches) is in `results/nemo_gym_historical_rerun/`. Full setup, verification rules, commands and limitations: [`docs/nemo_gym.md`](docs/nemo_gym.md).

The primary evaluation is not a full native NeMo Gym benchmark. The native YAML configuration still contains placeholder dataset paths, and the live adapter uses historical method-specific temperatures rather than the common held-out temperature. Final re-verification and additional replay evidence are pending integration at the time of this README snapshot.

## 11. Repository structure and artifacts

```text
agents/                       LangGraph workflows and adaptive gating
baselines/                    CoT, Self-Consistency, Best-of-N
tasks/                        Dataset loaders and programmatic graders
llm.py                        Hosted API interface, cache, throttling
run_experiment.py             Resumable experiment runner
scripts/                      Calibration, evaluation and offline analysis
nemo_gym_integration/         Optional verification and agent bridge
docs/                         Innovation methodology
tests/                       Offline automated tests
results/
  final/                      Historical evaluation (198 observations)
  math_regraded/              Corrected historical MATH grades
  ablation_analysis/          Six paired historical ablations
  innovation/                 Historical gating results and pilot artifacts
  finalization/               Frozen manifest, calibration and held-out checkpoints
```

Existing historical artifacts:
- [Historical findings](results/final/RESEARCH_FINDINGS.md)
- [Historical experiment manifest](results/final/evaluation_manifest.json)
- [Historical NeMo Gym summary](results/final/nemo_verification_summary.json)
- [MATH grading audit](results/math_regraded/regrading_audit.json)

The final submission should contain the following additional artifacts, to be copied from the original evaluation workspace and the analysis workspace after verification:

- `results/finalization/calibration/`, `calibration_summary.csv`, `calibration_pairs.csv`, `heldout_plan.json`, and the completed `heldout/` checkpoints used in the frozen snapshot.
- `results/heldout_analysis_final/` — primary statistical tables, coverage manifest and figures.
- `results/failure_analysis_final/` — role-level and execution-level failure analysis from the same snapshot.

## 12. Limitations and conclusion

- The repeated-sampling design has substantially more executions than the historical campaign, but only 25 unique questions per task in the verified snapshot (30 per task planned). Repetitions are not additional independent benchmark items.
- Only a subset of cross-family comparisons is approximately token-matched; the match criterion operates on means, not per-question compute. Total tokens are not measured FLOPs or monetary cost.
- A single primary model, two tasks, two calibration budgets and specific architectural configurations constrain generalizability.
- The historical and held-out campaigns have different temperatures and questions; their results are not directly pooled.
- Small ablations, cache reuse and heterogeneous model sizes limit conclusions. The bootstrap intervals are unadjusted for multiple comparisons.
- Truncation associations are observational; offline gating is not live validation. Adversarial robustness has been implemented and tested, but live results are pending in this snapshot.
- Native end-to-end NeMo Gym benchmarking was not completed; the custom harness is the primary evaluation engine.

The verified results show that additional agent interactions do not automatically improve reasoning under comparable realized token consumption. Strong single-agent baselines can outperform multi-agent alternatives, particularly when the generation budget is fragmented across multiple calls. Adaptive escalation and improved budget allocation motivate further study.
