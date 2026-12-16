
# Adaptive Gating

## 1. Research Motivation

Multi-agent reasoning requires additional model calls and
computational resources. However, not every question requires
collaboration between multiple agents.

We investigate whether selective escalation from a single-agent
method to a multi-agent architecture can preserve or improve
accuracy while reducing token consumption.

## 2. Architecture

Adaptive gating reuses the existing Chain-of-Thought (CoT)
and Critic-Refiner implementations.

The execution procedure is:

1. Run Chain-of-Thought.
2. Inspect the initial response for observable failure signals.
3. Return the initial response if no failure signal is detected.
4. Otherwise, execute Critic-Refiner.
5. Return the Critic-Refiner response.
6. Record the decision, reason and combined computational cost.

The escalation stage independently solves the original question.
It does not receive the initial CoT response.

## 3. Gating Signals

The current implementation uses two signals:

- Missing answer: the task-specific answer parser cannot extract
  a valid final answer.
- Truncation: the model's finish reason is "length".

Escalation occurs if either signal is detected.

The gating decision does not use ground-truth answers,
correctness labels, benchmark rewards or reference-based F1.

A wrong but extractable answer does not automatically trigger
escalation. This is an intentional limitation of the policy.

## 4. Budget Accounting

For live execution, the overall completion budget is divided
between the initial and escalation stages in advance.

Default configuration:

- Overall completion budget: 8000 tokens.
- Initial CoT allocation: 4000 tokens.
- Critic-Refiner allocation: 4000 tokens.

When escalation occurs, both stages contribute to the total cost.

Recorded metrics include:

- Prompt tokens.
- Completion tokens.
- Total tokens.
- Model calls and cached calls.
- Wall-clock runtime.
- Escalation decision and reasons.
- Final selected response.

Completion budgets constrain generation allowances, not total
prompt-plus-completion token consumption.

## 5. Historical Offline Evaluation

We simulate the gating policy using previously saved responses
from the original evaluation manifest.

The experiment uses:

- 22 HotpotQA questions.
- 11 MATH-500 questions.
- One saved execution per question per architecture.
- NVIDIA Nemotron Lightning.
- Temperature 0.0.
- Standard Critic-Refiner.

Responses are aligned by question ID and repetition identifier.
Experiment configurations are checked for compatibility.
Corrected MATH grading results are used.

The gating decision is calculated before accessing correctness
labels for evaluation.

If escalation is required, the saved Critic-Refiner response is
selected and both stages' computational costs are counted.

## 6. Experimental Results

### HotpotQA

| Method | Accuracy | Mean total tokens |
|---|---:|---:|
| CoT | 68.18% | 2483.05 |
| Critic-Refiner | 72.73% | 8662.14 |
| Adaptive gating | 72.73% | 2884.91 |

Adaptive gating results:

- Escalation rate: 4.55% (1/22).
- Successful recoveries: 1.
- Accuracy difference versus CoT: +4.55 percentage points.
- Accuracy difference versus Critic-Refiner: 0 percentage points.
- Token savings versus Critic-Refiner: 66.70%.
- Mean F1: approximately 0.879.

### MATH-500

| Method | Accuracy | Mean total tokens |
|---|---:|---:|
| CoT | 72.73% | 3409.45 |
| Critic-Refiner | 54.55% | 6829.91 |
| Adaptive gating | 72.73% | 5806.18 |

Adaptive gating results:

- Escalation rate: 27.27% (3/11).
- Successful recoveries: 0.
- Accuracy difference versus CoT: 0 percentage points.
- Accuracy difference versus Critic-Refiner: +18.18 percentage points.
- Token savings versus Critic-Refiner: 14.99%.

## 7. Interpretation

On HotpotQA, adaptive gating matched the observed accuracy of
Critic-Refiner while consuming substantially fewer tokens.

On MATH-500, adaptive gating achieved higher observed accuracy
than Critic-Refiner with lower token consumption. However,
ordinary CoT achieved the same accuracy with fewer tokens.

All three escalated mathematical questions remained incorrect.
The initial responses were truncated and lacked extractable
answers.

These results suggest that the usefulness of adaptive escalation
depends on the task and the nature of the initial failure.

## 8. Limitations

The historical experiments allocated 8000 completion tokens
to each architecture separately.

Consequently, an escalated offline observation may have a
combined completion allowance of 16000 tokens.

This evaluation does not establish the performance of the new
shared-budget live adaptive architecture.

Additional limitations:

- Small historical evaluation samples.
- Historical data includes calibration questions.
- No independent held-out validation of the gating policy yet.
- Missing-answer and truncation signals cannot detect all errors.
- Token consumption is an approximate compute proxy.
- Simulated runtime is derived from saved stage runtimes.
- Equal observed accuracy does not establish statistical equivalence.
- Live shared-budget experiments have not yet been conducted.

## 9. Reproduction

Run from the repository root with the project environment active.

Offline evaluation (no API calls):

    python -m scripts.evaluate_gating

Automated tests:

    python -m pytest tests/test_adaptive_gating.py -v
    python -m pytest tests/test_evaluate_gating.py -v

Controlled pilot dry run:

    python -m scripts.run_innovation_pilot --experiment gating --dry-run

Live pilot, only after coordinating API availability:

    python -m scripts.run_innovation_pilot --experiment gating --questions 3 --repeats 1 --budget 8000 --run-id gating-v1 --live

The pilot uses the first three calibration questions per dataset
and does not use the main held-out evaluation questions.

## 10. Output Files

- results/innovation/gating_summary.csv
- results/innovation/gating_predictions.json
- results/innovation/gating_comparison.png

## 11. Implementation Files

- agents/adaptive_gating.py
- scripts/evaluate_gating.py
- scripts/run_innovation_pilot.py
- tests/test_adaptive_gating.py
- tests/test_evaluate_gating.py
- tests/test_innovation_pilot.py
