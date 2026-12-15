# Results summary

Generated 2026-12-15T02:36:24+04:00 by `python -m scripts.analyze`. Brackets are 95% bootstrap confidence intervals (10,000 resamples of items, seed 0).

| Task | Method | Model | Budget | Items | Runs | Accuracy [95% CI] | F1 [95% CI] | Tokens per run [95% CI] | Calls per run | Cut-off calls | No answer | Wall-clock |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| hotpotqa | CoT | nvidia/nemotron-3-ultra-550b-a55b | 3000 | 20 | 20 | 65.0% [45.0%, 85.0%] | 0.764 [0.592, 0.908] | 1,946 [1,623, 2,332] | 1.0 | 1 | 1 | 286 s |
| hotpotqa | SC k=5 | nvidia/nemotron-3-ultra-550b-a55b | 3000 | 3 | 3 | 100.0% [100.0%, 100.0%] | 1.000 [1.000, 1.000] | 9,157 [4,912, 14,754] | 5.0 | 2 | 0 | 163 s |
| hotpotqa | BoN k=5 | nvidia/nemotron-3-ultra-550b-a55b | 3000 | 3 | 3 | 100.0% [100.0%, 100.0%] | 1.000 [1.000, 1.000] | 14,458 [5,983, 23,155] | 8.0 | 14 | 0 | 246 s |
| hotpotqa | Debate r=1 | nvidia/nemotron-3-ultra-550b-a55b | 3000 | 3 | 3 | 66.7% [0.0%, 100.0%] | 0.667 [0.000, 1.000] | 9,879 [5,494, 15,889] | 5.0 | 6 | 1 | 213 s |
| hotpotqa | Orch. w=2 | nvidia/nemotron-3-ultra-550b-a55b | 3000 | 3 | 3 | 100.0% [100.0%, 100.0%] | 1.000 [1.000, 1.000] | 7,689 [3,883, 12,652] | 4.0 | 0 | 0 | 95 s |
| hotpotqa | Critic standard | nvidia/nemotron-3-ultra-550b-a55b | 3000 | 3 | 3 | 66.7% [0.0%, 100.0%] | 0.667 [0.000, 1.000] | 6,329 [3,786, 9,775] | 3.0 | 2 | 1 | 123 s |
| math L3+ | CoT | nvidia/nemotron-3-ultra-550b-a55b:free | 3000 | 20 | 20 | 90.0% [75.0%, 100.0%] | - | 1,300 [995, 1,660] | 1.0 | unknown | 2 | 676 s |
| math L5+ | CoT | nvidia/nemotron-3-ultra-550b-a55b | 8000 | 20 | 20 | 85.0% [70.0%, 100.0%] | - | 3,176 [2,130, 4,330] | 1.0 | 3 | 3 | 1,390 s |
| math L5+ | SC k=5 | nvidia/nemotron-3-ultra-550b-a55b | 8000 | 3 | 3 | 0.0% [0.0%, 0.0%] | - | 9,217 [8,840, 9,860] | 5.0 | 15 | 3 | 658 s |
| math L5+ | BoN k=5 | nvidia/nemotron-3-ultra-550b-a55b | 8000 | 3 | 3 | 0.0% [0.0%, 0.0%] | - | 7,217 [6,840, 7,860] | 5.0 | 15 | 3 | 527 s |
| math L5+ | Debate r=1 | nvidia/nemotron-3-ultra-550b-a55b | 8000 | 3 | 3 | 0.0% [0.0%, 0.0%] | - | 9,413 [9,036, 10,056] | 5.0 | 15 | 3 | 1,191 s |
| math L5+ | Orch. w=2 | nvidia/nemotron-3-ultra-550b-a55b | 8000 | 3 | 3 | 33.3% [0.0%, 100.0%] | - | 9,171 [8,898, 9,714] | 4.0 | 11 | 2 | 480 s |
| math L5+ | Critic standard | nvidia/nemotron-3-ultra-550b-a55b | 8000 | 3 | 3 | 0.0% [0.0%, 0.0%] | - | 8,825 [8,599, 9,211] | 3.0 | 9 | 3 | 568 s |
| math L5+ | CoT | nvidia/nemotron-3-ultra-550b-a55b:free | 8000 | 20 | 20 | 85.0% [70.0%, 100.0%] | - | 2,910 [1,930, 4,055] | 1.0 | unknown | 3 | 1,662 s |

Notes:

- skipped 20261215-000318_hotpotqa_cot-b3000.json: run did not finish (use --include-unfinished to add it)
