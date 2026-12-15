# Each method against chain-of-thought (same items)

Accuracy difference = method minus CoT, averaged over the items both ran (each item averaged over its repeats). A method is better or worse than CoT only if the whole 95% CI is above or below 0.

| Task | Method | Model | Budget | Shared items | Accuracy difference [95% CI] | Verdict | Extra tokens per run |
|---|---|---|---|---|---|---|---|
| hotpotqa | SC k=3 | nvidia/nemotron-3.5-lightning-30b-a3b | 8000 | 22 | +9.1 pts [-9.1, +27.3] | no clear difference | +4,670 |
| hotpotqa | BoN k=3 | nvidia/nemotron-3.5-lightning-30b-a3b | 8000 | 22 | +13.6 pts [+0.0, +27.3] | no clear difference | +11,421 |
| hotpotqa | Debate r=1 | nvidia/nemotron-3.5-lightning-30b-a3b | 8000 | 22 | +4.5 pts [-18.2, +27.3] | no clear difference | +10,517 |
| hotpotqa | Orch. w=2 | nvidia/nemotron-3.5-lightning-30b-a3b | 8000 | 22 | +13.6 pts [-4.5, +31.8] | no clear difference | +8,888 |
| hotpotqa | Critic standard | nvidia/nemotron-3.5-lightning-30b-a3b | 8000 | 22 | +4.5 pts [-9.1, +18.2] | no clear difference | +6,179 |
