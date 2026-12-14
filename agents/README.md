
# Multi-Agent Architectures

This module implements three multi-agent reasoning architectures
using LangGraph. All LLM calls use the shared `llm.chat()` interface
for caching, throttling, retries and usage logging.

## Implemented Methods

### 1. Solver-Critic-Refiner

Workflow: Solver -> Critic -> Refiner.

The solver generates an initial solution, the critic evaluates its
correctness, and the refiner revises the solution based on the feedback.

```python
from agents.critic_refiner import run_critic_refiner

result = run_critic_refiner(
    question="Your question",
    context="Optional supporting documents",
    completion_budget=3000,
    critic_strictness="standard",
    temperature=0.0,
    sample_id=0,
)
```

The completion budget is allocated as 40% solver, 20% critic,
and 40% refiner, subject to integer rounding.

### 2. Two-Solver Debate

Workflow: Two independent solvers -> Debate rounds -> Judge.

Both debaters receive the solutions from the previous round,
preventing either agent from seeing the other's current revision
before generating its own.

```python
from agents.debate import run_debate

result = run_debate(
    question="Your question",
    completion_budget=3000,
    rounds=1,
    temperature=0.0,
    sample_id=0,
)
```

The number of model calls is 3 + 2 * rounds.
A zero-round configuration represents two independent solvers
followed by a judge.

### 3. Parallel Orchestrator

Workflow: Planner -> Parallel workers -> Synthesizer.

The planner decomposes the problem into subtasks. LangGraph
executes workers concurrently and collects their findings before
the synthesizer produces the final answer.

```python
from agents.orchestrator import run_orchestrator

result = run_orchestrator(
    question="Your question",
    completion_budget=3000,
    n_workers=2,
    max_concurrency=2,
    temperature=0.0,
    sample_id=0,
)
```

The number of model calls is n_workers + 2.
Malformed planner outputs trigger a deterministic fallback plan.

## Shared Interface

All three methods accept:

- question: question to answer.
- context: optional supporting documents.
- completion_budget: maximum allocated generation tokens.
- sample_id: identifier for independent cached samples.
- temperature: generation temperature.
- model: optional default model override.
- role_models: optional per-agent model overrides.

All methods return a dictionary containing:

| Field | Description |
|---|---|
| method | Architecture name |
| text | Final generated response |
| prompt_tokens | Total reported input tokens |
| completion_tokens | Total reported completion tokens |
| total_tokens | Sum of input and completion tokens |
| completion_budget | Allocated generation budget |
| calls | Number of logical model calls |
| cached_calls | Number of calls served from cache |
| wall_seconds | Workflow execution time |
| trace | Individual agent responses and usage metrics |

Missing provider token counts are represented by None.

Architecture-specific fields include rounds, n_workers,
tasks, planner_fallback and critic_strictness.

## Ablation Experiments

| Variable | Suggested configurations |
|---|---|
| Debate rounds | 0, 1, 2 |
| Orchestrator workers | 1, 2, 3 |
| Critic strictness | lenient, standard, strict |
| Model composition | homogeneous vs heterogeneous |

Mixed-model example:

```python
result = run_critic_refiner(
    question="Your question",
    model=base_model,
    role_models={"critic": alternative_model},
)
```

Both model identifiers must be available through the configured
API provider.

## Compute Accounting

The completion budget is distributed among agent calls.
Actual completion usage may be below the allocated budget.

Prompt tokens include agent instructions, original questions,
documents and inter-agent communication.

Equal completion budgets do not guarantee equal total compute.
Final comparisons should use measured total token consumption.

Cached calls retain their original token counts. However,
workflow wall-clock time includes cache effects and should not
be compared directly with uncached execution time.

The calls field counts logical model calls, not individual
HTTP retry attempts.

## Evaluation

The architectures do not receive benchmark gold answers.
Answer extraction and correctness evaluation should be performed
externally using the task-specific evaluation functions.

Use identical evaluation items across methods. Use unique
sample IDs and nonzero temperature when conducting stochastic
repeated-sampling experiments.

When running the parallel orchestrator, avoid additional outer
parallelism that would exceed the provider concurrency limit.

## Testing

Run:

```bash
python -m pytest
```

The architecture tests use mocked LLM responses and do not
consume API quota.

The tests cover workflow execution, information exchange,
parallel execution, budget allocation, token accounting,
planner fallback and ablation configurations.

All three architectures have also been smoke-tested against
the configured Nemotron model.
