# Single vs. Multi-Agent Reasoning at Equal Compute

## 1. Research objective

Investigate whether multi-agent reasoning architectures
outperform strong single-agent baselines under comparable
computational constraints.

## 2. Experimental setup

- Base model: NVIDIA Nemotron 3.5 Lightning 30B A3B
- Nominal completion-token budget: 8,000
- Dataset seed: 0
- HotpotQA: 22 unique questions
- MATH-500: 11 unique questions, difficulty level 3+
- Six reasoning methods
- 198 main method-question observations
- 24 completed experiment files in the main comparison
- Six additional architectural ablations

Single-agent methods:
- Chain-of-Thought (CoT)
- Self-Consistency (k=3)
- Best-of-N (k=3)

Multi-agent methods:
- Debate (1 round)
- Orchestrator (2 workers)
- Critic-Refiner (standard strictness)

All methods evaluated identical questions within each task.

## 3. Main results

### HotpotQA

| Method | Accuracy | F1 | Mean total tokens |
|---|---:|---:|---:|
| CoT | 68.2% | 0.833 | 2483 |
| Self-Consistency | 77.3% | 0.871 | 7153 |
| Best-of-N | 81.8% | 0.894 | 13904 |
| Debate | 72.7% | 0.833 | 13000 |
| Orchestrator | 81.8% | 0.894 | 11371 |
| Critic-Refiner | 72.7% | 0.873 | 8662 |

Best-of-N and Orchestrator achieved the highest observed
accuracy. CoT consumed the fewest tokens.

### MATH-500

| Method | Accuracy | Correct | Mean total tokens |
|---|---:|---:|---:|
| CoT | 72.7% | 8/11 | 3409 |
| Self-Consistency | 63.6% | 7/11 | 5851 |
| Best-of-N | 54.5% | 6/11 | 6337 |
| Debate | 45.5% | 5/11 | 7971 |
| Orchestrator | 54.5% | 6/11 | 7980 |
| Critic-Refiner | 54.5% | 6/11 | 6830 |

CoT achieved the highest observed accuracy while consuming
the fewest tokens on this mathematical reasoning sample.

## 4. Approximately equal-compute comparisons

Realized prompt plus completion tokens are used as a proxy
for computational consumption.

A comparison is approximately token-matched when the
absolute difference relative to the single-agent baseline
is at most 10% of its mean total token consumption.

### HotpotQA: Best-of-N versus Debate

- Shared questions: 22
- Token gap: approximately 6.5%
- Best-of-N accuracy: 81.8%
- Debate accuracy: 72.7%
- Best-of-N advantage: 9.09 percentage points
- Paired bootstrap 95% CI: [-9.09, 27.27] percentage points
- Exact McNemar p-value: 0.625

The observed advantage is not statistically significant.

### MATH: Best-of-N versus Critic-Refiner

- Shared questions: 11
- Token gap: 7.78%
- Best-of-N accuracy: 54.5%
- Critic-Refiner accuracy: 54.5%

Both achieved identical aggregate accuracy.
This does not establish statistical equivalence.

Only one of nine cross-family comparisons on each task
satisfied the selected token-matching tolerance.

## 5. Architectural ablations

| Modification | Questions | Accuracy before/after | Token change |
|---|---:|---:|---:|
| SC: 3 to 5 samples | 10 | 80% / 70% | +59.0% |
| Debate: 1 to 2 rounds | 3 | 100% / 100% | +48.5% |
| Critic: standard to strict | 3 | 100% / 100% | -1.8% |
| Orchestrator: 2 to 3 workers | 3 | 100% / 100% | +14.5% |
| BoN: verifier share 40% to 25% | 3 | 100% / 100% | -7.2% |
| Debate: Lightning to Ultra judge | 3 | 100% / 100% | -3.4% |

Increasing architectural complexity did not consistently
improve accuracy in these exploratory experiments.

The mixed-model judge experiment is not directly
compute-equivalent because model sizes differ.

## 6. Error analysis

The main evaluation contained 138 correct and 60 incorrect
method-question observations.

Recorded error-analysis dimensions include:
- Incorrect predictions
- Missing final answers
- Token-budget truncation
- Role-specific truncation
- Computational consumption

Truncation provides a plausible explanation for some
performance losses, but causal effects are not established.

## 7. Evaluation integrity

A LaTeX fraction normalization defect was identified and
corrected using regression tests.

- 25 completed MATH files regraded
- 148 observations audited
- Six incorrect grades corrected
- All six corrections affected the same mathematical item
- Original experimental files preserved
- Original inference metrics preserved

The correction improved every method's accuracy equally
on the extended eight-question MATH batch.

The final analysis uses corrected copies of MATH results.
Saved final responses were regraded without new inference.

One MATH Critic-Refiner experiment failed with an HTTP 502
provider error and was subsequently completed successfully
using the original configuration.

## 8. NeMo Gym integration

Implemented:
- Resource-server verifier
- Benchmark scoring bridge
- Agent adapter for existing reasoning methods
- Live NVIDIA inference smoke test
- Offline replay of saved experimental responses

Final replay:
- Verified observations: 198
- Matching observations: 198
- Scoring mismatches: 0
- Scoring agreement: 100%

This verifies integration consistency, not independent
model accuracy.

A full native NeMo Gym benchmark campaign was not
performed.

## 9. Statistical methodology

Accuracy uncertainty was estimated using item-level
bootstrap confidence intervals with 10,000 resamples
and bootstrap seed 0.

Paired comparisons were conducted on shared questions.

No method established a statistically significant
accuracy advantage over CoT under the reported paired
bootstrap comparisons.

## 10. Limitations

- The main comparison contains 33 unique questions,
  below the originally requested evaluation scale.
- Calibration questions are included in combined results.
- Several ablations use only three questions.
- Methods differ in configured sampling temperatures.
- Equal nominal completion budgets do not guarantee
  equal realized token consumption.
- Total tokens are a compute proxy, not exact FLOPs.
- Only two cross-family comparisons satisfy the selected
  approximate token-matching tolerance.
- Stronger judge models introduce model-size confounding.
- Results are exploratory and should not be generalized
  to all tasks, models or reasoning architectures.
- Full native NeMo Gym evaluation remains future work.

## 11. Conclusion

Multi-agent reasoning does not automatically provide
superior accuracy or computational efficiency.

The observed benefits depend on the task, architectural
configuration, budget allocation and coordination overhead.

Strong single-agent baselines remain competitive in the
approximately token-matched comparisons.

On the evaluated mathematical reasoning sample, CoT
achieved the highest observed accuracy and lowest token
consumption.

On HotpotQA, Best-of-N and Orchestrator achieved the
highest observed accuracy, with substantially greater token
consumption than CoT.

Larger controlled experiments are necessary to establish
generalizable architectural advantages.

## 12. Reproducibility artifacts

- results/final/evaluation_manifest.json
- results/final/error_analysis/
- results/final/nemo_verification_summary.json
- results/math_combined/
- results/hotpotqa_combined/
- results/math_regraded/regrading_audit.json
- results/token_matching_combined/
- results/token_matching_math/
- results/ablation_analysis/paired_ablations.csv

The evaluation manifest identifies the exact experiment
files used in the final comparison.

The automated software test suite contains 188 passing
tests at the time of this evaluation.
