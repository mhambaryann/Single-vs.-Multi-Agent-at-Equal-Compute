# Each method against chain-of-thought (same items)

Accuracy difference = method minus CoT, averaged over the items both ran (each item averaged over its repeats). A method is better or worse than CoT only if the whole 95% CI is above or below 0.

| Task | Method | Model | Budget | Shared items | Accuracy difference [95% CI] | Verdict | Extra tokens per run |
|---|---|---|---|---|---|---|---|
| hotpotqa | SC k=5 | nvidia/nemotron-3-ultra-550b-a55b | 3000 | 3 | +0.0 pts [+0.0, +0.0] | no clear difference | +7,395 |
| hotpotqa | BoN k=5 | nvidia/nemotron-3-ultra-550b-a55b | 3000 | 3 | +0.0 pts [+0.0, +0.0] | no clear difference | +12,696 |
| hotpotqa | Debate r=1 | nvidia/nemotron-3-ultra-550b-a55b | 3000 | 3 | -33.3 pts [-100.0, +0.0] | no clear difference | +8,118 |
| hotpotqa | Orch. w=2 | nvidia/nemotron-3-ultra-550b-a55b | 3000 | 3 | +0.0 pts [+0.0, +0.0] | no clear difference | +5,927 |
| hotpotqa | Critic standard | nvidia/nemotron-3-ultra-550b-a55b | 3000 | 3 | -33.3 pts [-100.0, +0.0] | no clear difference | +4,568 |
| math L5+ | SC k=5 | nvidia/nemotron-3-ultra-550b-a55b | 8000 | 3 | -66.7 pts [-100.0, +0.0] | no clear difference | +3,628 |
| math L5+ | BoN k=5 | nvidia/nemotron-3-ultra-550b-a55b | 8000 | 3 | -66.7 pts [-100.0, +0.0] | no clear difference | +1,628 |
| math L5+ | Debate r=1 | nvidia/nemotron-3-ultra-550b-a55b | 8000 | 3 | -66.7 pts [-100.0, +0.0] | no clear difference | +3,824 |
| math L5+ | Orch. w=2 | nvidia/nemotron-3-ultra-550b-a55b | 8000 | 3 | -33.3 pts [-100.0, +0.0] | no clear difference | +3,583 |
| math L5+ | Critic standard | nvidia/nemotron-3-ultra-550b-a55b | 8000 | 3 | -66.7 pts [-100.0, +0.0] | no clear difference | +3,236 |
