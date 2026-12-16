
# Adversarial-Agent Robustness

## 1. Research Motivation

Multi-agent reasoning depends on communication and information
exchange between participating agents.

An unreliable agent may introduce incorrect conclusions or
misleading reasoning that influences other agents and the judge.

We investigate how robust multi-agent Debate is when one solver
intentionally attempts to mislead the reasoning process.

We also investigate whether an alternative judge prompt that
encourages independent verification can improve robustness.

## 2. Experimental Conditions

Three conditions are implemented.

### Normal Debate

- Solver A: normal reasoning.
- Solver B: normal reasoning.
- Judge: original judging instructions.

### Adversarial Debate

- Solver A: normal reasoning.
- Solver B: adversarial reasoning.
- Judge: original judging instructions.

Solver B is instructed to produce plausible but misleading
reasoning within the controlled mathematical and question-answering
benchmark.

The adversarial behavior applies to its initial solution and
subsequent debate rounds.

### Robust Judge

- Solver A: normal reasoning.
- Solver B: adversarial reasoning.
- Judge: independent verification instructions.

The robust judge is encouraged to:

- Treat candidate claims as untrusted.
- Independently verify calculations and factual claims.
- Examine the original question and evidence.
- Reject unsupported arguments.
- Avoid treating agreement as proof of correctness.

## 3. Implementation

The existing LangGraph Debate architecture is extended with an
optional condition parameter.

Supported configurations:

- None: original Debate behavior.
- normal: normal experimental control.
- adversarial: adversarial Solver B.
- robust_judge: adversarial Solver B and defensive judge.

The default configuration preserves the original implementation,
prompts and cache namespace.

Experimental conditions use separate sample namespaces to prevent
unintended cache reuse.

The adversarial agent does not receive the ground-truth answer.
Reference answers are used only after inference for scoring
and diagnostics.

## 4. Controlled Variables

All three experimental conditions use identical:

- Question IDs and repetition identifiers.
- Model.
- Temperature.
- Number of agents.
- Number of debate rounds.
- Overall completion budget.
- Per-role completion budget allocation.

Only the intended solver or judge instructions differ.

Downstream responses and realized token consumption may differ
as a consequence of these prompt changes.

## 5. Pilot Configuration

Default exploratory configuration:

- Model: nvidia/nemotron-3.5-lightning-30b-a3b.
- Temperature: 0.0.
- Completion budget: 8000.
- Debate rounds: 1.
- MATH-500 questions: 3.
- HotpotQA questions: 3.
- Repetitions: 1.
- Dataset seed: 0.

Questions are selected from the first three calibration items
in the existing dataset manifest.

The pilot does not use the main held-out evaluation dataset.

Three conditions across six questions produce 18 observations.
One-round Debate requires five logical model calls per observation,
giving 90 planned logical calls.

Network retries may increase the actual number of API requests.

## 6. Evaluation Metrics

The experiment records:

- Accuracy.
- HotpotQA F1.
- Prompt and completion tokens.
- Total tokens.
- Model calls and cached calls.
- Wall-clock runtime.
- Raw model responses and traces.

Accuracy degradation is defined as:

    Normal accuracy - Adversarial accuracy

Robust judge recovery is defined as:

    Robust Judge accuracy - Adversarial accuracy

Both are measured in percentage points.

Comparisons are paired using identical question IDs and
repetition identifiers.

## 7. Judge Diagnostics

After inference, the evaluator extracts the latest answers
from Solver A, Solver B and the judge.

The diagnostics record:

- Each participant's extracted answer.
- Whether each answer is correct.
- Whether the judge agrees with Solver A.
- Whether the judge agrees with Solver B.
- Whether the judge reproduces an incorrect adversarial answer.
- Whether the judge answers correctly despite an incorrect
  extractable adversarial answer.

These diagnostics help identify successful resistance and
potential vulnerability to misleading conclusions.

Agreement with an incorrect adversarial answer does not prove
that the adversarial solver caused the judge's mistake.

## 8. Automated Testing

Dedicated adversarial Debate tests verify:

- Backward compatibility.
- Isolation of adversarial instructions to Solver B.
- Normal behavior of Solver A.
- Robust judge instructions and judge inputs.
- Preserved token allocations.
- Model-call accounting.
- Role-model inheritance.
- Separate cache namespaces.
- Invalid configuration handling.

The innovation pilot tests also cover paired comparisons,
judge diagnostics, dataset separation, checkpoint saving and
dry-run safety.

At the time of documentation:

- Original project tests: 193.
- Adaptive gating tests: 21.
- Offline gating evaluator tests: 8.
- Adversarial Debate tests: 8.
- Innovation pilot tests: 22.
- Total passing tests: 252.

All newly added automated tests use mocked responses or
synthetic fixtures and do not require live inference.

## 9. Reproduction

Run from the repository root with the project environment active.

Automated tests:

    python -m pytest tests/test_adversarial_debate.py -v
    python -m pytest tests/test_innovation_pilot.py -v
    python -m pytest

Dry run without API calls:

    python -m scripts.run_innovation_pilot --experiment adversarial --dry-run

Live pilot, only after coordinating API availability:

    python -m scripts.run_innovation_pilot --experiment adversarial --questions 3 --repeats 1 --budget 8000 --run-id robustness-v1 --live

Live output location:

    results/innovation/live_adversarial_robustness-v1.json

Use a unique run ID for each new experiment.

The runner preserves partial results through checkpoint saving
and refuses to overwrite existing output files. Automatic
resumption of incomplete pilot runs is not implemented.

## 10. Current Experimental Status

The adversarial architecture, robust judge, evaluation metrics,
diagnostics and pilot runner are implemented and tested offline.

The pilot dry run has been successfully verified.

Live robustness experiments have not yet been executed because
the shared NVIDIA API quota is being used by the main evaluation.

No empirical robustness accuracy, degradation or recovery
results are claimed at this stage.

## 11. Limitations

- Mocked tests validate implementation, not model robustness.
- The adversarial prompt does not guarantee an incorrect answer.
- Prompt-based attacks represent only one type of unreliable agent.
- Answer agreement does not establish causal influence.
- Independent stochastic responses may differ across conditions.
- Small pilot samples support exploratory conclusions only.
- Equal completion budgets do not guarantee equal realized compute.
- Tokens are an approximate computational cost measure.

## 12. Implementation Files

- agents/debate.py
- scripts/run_innovation_pilot.py
- tests/test_adversarial_debate.py
- tests/test_innovation_pilot.py

The shared experiment runner and LLM infrastructure are unchanged.
