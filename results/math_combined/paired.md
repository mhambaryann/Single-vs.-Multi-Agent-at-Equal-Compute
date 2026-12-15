# Each method against chain-of-thought (same items)

Accuracy difference = method minus CoT, averaged over the items both ran (each item averaged over its repeats). A method is better or worse than CoT only if the whole 95% CI is above or below 0.

| Task | Method | Model | Budget | Shared items | Accuracy difference [95% CI] | Verdict | Extra tokens per run |
|---|---|---|---|---|---|---|---|
| math L3+ | SC k=3 | nvidia/nemotron-3.5-lightning-30b-a3b | 8000 | 11 | -9.1 pts [-27.3, +0.0] | no clear difference | +2,442 |
| math L3+ | BoN k=3 | nvidia/nemotron-3.5-lightning-30b-a3b | 8000 | 11 | -18.2 pts [-45.5, +0.0] | no clear difference | +2,927 |
| math L3+ | Debate r=1 | nvidia/nemotron-3.5-lightning-30b-a3b | 8000 | 11 | -27.3 pts [-54.5, +0.0] | no clear difference | +4,562 |
| math L3+ | Orch. w=2 | nvidia/nemotron-3.5-lightning-30b-a3b | 8000 | 11 | -18.2 pts [-45.5, +0.0] | no clear difference | +4,571 |
| math L3+ | Critic standard | nvidia/nemotron-3.5-lightning-30b-a3b | 8000 | 11 | -18.2 pts [-45.5, +0.0] | no clear difference | +3,420 |
