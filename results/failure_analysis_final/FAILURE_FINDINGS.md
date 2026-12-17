# Budget fragmentation and failure analysis

Complete batches: 6; observations: 1800.

The analysis is descriptive. Truncation is an observed generation finish reason, not an account quota error. The relation between truncation and accuracy is observational and does not establish causality. Repeated executions of a question are not independent benchmark items.

## Accuracy and answer failures by truncation status

| Task | Method | Status | Runs | Accuracy | Missing answers | Incorrect extracted answers |
|---|---|---|---:|---:|---:|---:|
| math | cot | truncated | 12 | 0.0% | 12 | 0 |
| math | cot | not_truncated | 138 | 91.3% | 0 | 12 |
| math | cot | unknown | 0 | NA | 0 | 0 |
| math | self_consistency | truncated | 47 | 36.2% | 26 | 4 |
| math | self_consistency | not_truncated | 103 | 97.1% | 0 | 3 |
| math | self_consistency | unknown | 0 | NA | 0 | 0 |
| math | best_of_n | truncated | 128 | 65.6% | 40 | 4 |
| math | best_of_n | not_truncated | 22 | 95.5% | 0 | 1 |
| math | best_of_n | unknown | 0 | NA | 0 | 0 |
| math | debate | truncated | 137 | 10.2% | 122 | 1 |
| math | debate | not_truncated | 13 | 100.0% | 0 | 0 |
| math | debate | unknown | 0 | NA | 0 | 0 |
| math | orchestrator | truncated | 150 | 28.0% | 108 | 0 |
| math | orchestrator | not_truncated | 0 | NA | 0 | 0 |
| math | orchestrator | unknown | 0 | NA | 0 | 0 |
| math | critic_refiner | truncated | 86 | 38.4% | 52 | 1 |
| math | critic_refiner | not_truncated | 64 | 96.9% | 0 | 2 |
| math | critic_refiner | unknown | 0 | NA | 0 | 0 |
| hotpotqa | cot | truncated | 5 | 0.0% | 5 | 0 |
| hotpotqa | cot | not_truncated | 145 | 67.6% | 0 | 47 |
| hotpotqa | cot | unknown | 0 | NA | 0 | 0 |
| hotpotqa | self_consistency | truncated | 12 | 50.0% | 3 | 3 |
| hotpotqa | self_consistency | not_truncated | 138 | 66.7% | 0 | 46 |
| hotpotqa | self_consistency | unknown | 0 | NA | 0 | 0 |
| hotpotqa | best_of_n | truncated | 149 | 59.1% | 26 | 35 |
| hotpotqa | best_of_n | not_truncated | 1 | 100.0% | 0 | 0 |
| hotpotqa | best_of_n | unknown | 0 | NA | 0 | 0 |
| hotpotqa | debate | truncated | 144 | 14.6% | 114 | 9 |
| hotpotqa | debate | not_truncated | 6 | 100.0% | 0 | 0 |
| hotpotqa | debate | unknown | 0 | NA | 0 | 0 |
| hotpotqa | orchestrator | truncated | 117 | 55.6% | 15 | 37 |
| hotpotqa | orchestrator | not_truncated | 33 | 75.8% | 0 | 8 |
| hotpotqa | orchestrator | unknown | 0 | NA | 0 | 0 |
| hotpotqa | critic_refiner | truncated | 141 | 44.7% | 56 | 22 |
| hotpotqa | critic_refiner | not_truncated | 9 | 77.8% | 0 | 2 |
| hotpotqa | critic_refiner | unknown | 0 | NA | 0 | 0 |

## Roles with the highest observed truncation rates

| Task | Method | Role | Known finishes | Truncated | Rate |
|---|---|---|---:|---:|---:|
| math | orchestrator | planner | 150 | 144 | 96.0% |
| math | orchestrator | worker_1 | 150 | 144 | 96.0% |
| hotpotqa | best_of_n | verifier_1 | 97 | 92 | 94.8% |
| hotpotqa | best_of_n | verifier_2 | 97 | 92 | 94.8% |
| hotpotqa | best_of_n | verifier_3 | 97 | 92 | 94.8% |
| hotpotqa | critic_refiner | critic | 150 | 141 | 94.0% |
| hotpotqa | debate | debater_2_round_1 | 150 | 133 | 88.7% |
| hotpotqa | debate | debater_1_round_1 | 150 | 128 | 85.3% |
| math | debate | debater_1_round_1 | 150 | 126 | 84.0% |
| math | debate | debater_2_round_1 | 150 | 126 | 84.0% |
| math | debate | judge | 150 | 123 | 82.0% |
| hotpotqa | debate | judge | 150 | 114 | 76.0% |
| hotpotqa | orchestrator | planner | 150 | 111 | 74.0% |
| math | debate | solver_2 | 150 | 109 | 72.7% |
| math | orchestrator | synthesizer | 150 | 108 | 72.0% |

Unknown finish reasons are counted separately and excluded from role-level rate denominators. An execution with at least one known truncation is classified as truncated; otherwise an unknown finish reason makes its status unknown. Utilization is the mean of per-call completion tokens divided by that call's allocated limit, only where both are recorded. Values above 100% are reported, not clipped. The sum of issued call budgets can be lower than the overall allowance if calls are skipped. Differences may reflect question difficulty, method design, context length and budget allocation; no causal or equal-FLOP claim is made.

See role_summary.csv, failure_strata.csv, and execution_failures.csv for all counts.
