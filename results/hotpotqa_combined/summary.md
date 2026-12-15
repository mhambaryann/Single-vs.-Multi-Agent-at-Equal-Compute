# Results summary

Generated 2026-12-16T02:17:31+04:00 by `python -m scripts.analyze`. Brackets are 95% bootstrap confidence intervals (10,000 resamples of items, seed 0).

| Task | Method | Model | Budget | Items | Runs | Accuracy [95% CI] | F1 [95% CI] | Tokens per run [95% CI] | Calls per run | Cut-off calls | No answer | Wall-clock |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| hotpotqa | CoT | nvidia/nemotron-3.5-lightning-30b-a3b | 8000 | 22 | 22 | 68.2% [50.0%, 86.4%] | 0.833 [0.690, 0.948] | 2,483 [2,134, 2,937] | 1.0 | 0 | 1 | 207 s |
| hotpotqa | SC k=3 | nvidia/nemotron-3.5-lightning-30b-a3b | 8000 | 22 | 22 | 77.3% [59.1%, 95.5%] | 0.871 [0.753, 0.965] | 7,153 [6,405, 7,993] | 3.0 | 4 | 1 | 581 s |
| hotpotqa | BoN k=3 | nvidia/nemotron-3.5-lightning-30b-a3b | 8000 | 22 | 22 | 81.8% [63.6%, 95.5%] | 0.894 [0.781, 0.985] | 13,904 [12,949, 14,913] | 5.6 | 42 | 1 | 975 s |
| hotpotqa | Debate r=1 | nvidia/nemotron-3.5-lightning-30b-a3b | 8000 | 22 | 22 | 72.7% [54.5%, 90.9%] | 0.833 [0.693, 0.950] | 13,000 [12,060, 13,910] | 5.0 | 13 | 2 | 1,066 s |
| hotpotqa | Orch. w=2 | nvidia/nemotron-3.5-lightning-30b-a3b | 8000 | 22 | 22 | 81.8% [63.6%, 95.5%] | 0.894 [0.777, 0.985] | 11,371 [10,649, 12,103] | 4.0 | 21 | 1 | 881 s |
| hotpotqa | Critic standard | nvidia/nemotron-3.5-lightning-30b-a3b | 8000 | 22 | 22 | 72.7% [54.5%, 90.9%] | 0.873 [0.759, 0.964] | 8,662 [8,018, 9,321] | 3.0 | 10 | 1 | 661 s |
