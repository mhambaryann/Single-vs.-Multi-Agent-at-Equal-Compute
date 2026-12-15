# Results summary

Generated 2026-12-16T02:42:30+04:00 by `python -m scripts.analyze`. Brackets are 95% bootstrap confidence intervals (10,000 resamples of items, seed 0).

| Task | Method | Model | Budget | Items | Runs | Accuracy [95% CI] | F1 [95% CI] | Tokens per run [95% CI] | Calls per run | Cut-off calls | No answer | Wall-clock |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| math L3+ | CoT | nvidia/nemotron-3.5-lightning-30b-a3b | 8000 | 11 | 11 | 72.7% [45.5%, 100.0%] | - | 3,409 [1,728, 5,329] | 1.0 | 3 | 3 | 300 s |
| math L3+ | SC k=3 | nvidia/nemotron-3.5-lightning-30b-a3b | 8000 | 11 | 11 | 63.6% [36.4%, 90.9%] | - | 5,851 [4,208, 7,430] | 3.0 | 14 | 4 | 453 s |
| math L3+ | BoN k=3 | nvidia/nemotron-3.5-lightning-30b-a3b | 8000 | 11 | 11 | 54.5% [27.3%, 81.8%] | - | 6,337 [5,773, 6,914] | 4.5 | 25 | 5 | 471 s |
| math L3+ | Debate r=1 | nvidia/nemotron-3.5-lightning-30b-a3b | 8000 | 11 | 11 | 45.5% [18.2%, 72.7%] | - | 7,971 [6,931, 8,888] | 5.0 | 31 | 6 | 506 s |
| math L3+ | Orch. w=2 | nvidia/nemotron-3.5-lightning-30b-a3b | 8000 | 11 | 11 | 54.5% [27.3%, 81.8%] | - | 7,980 [7,025, 8,785] | 4.0 | 29 | 5 | 570 s |
| math L3+ | Critic standard | nvidia/nemotron-3.5-lightning-30b-a3b | 8000 | 11 | 11 | 54.5% [27.3%, 81.8%] | - | 6,830 [5,698, 7,910] | 3.0 | 16 | 5 | 477 s |
