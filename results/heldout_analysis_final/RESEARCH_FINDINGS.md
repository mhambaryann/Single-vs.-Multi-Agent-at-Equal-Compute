# Held-out evaluation snapshot

Complete batches: 6/6; unique questions: 60; observations: 1800.

Five executions per question per method; only the complete balanced prefix is included. Historical and calibration results are excluded.
95% percentile bootstrap intervals (10,000 resamples, seed 0) resample questions, keeping their repeats together. Pairwise intervals are unadjusted for multiple comparisons. Small question counts limit inference.
Token matching is based on realized mean total tokens (prompt + completion), relative to the single-agent baseline. Tokens are a compute proxy, not measured FLOPs. Calibration-selected pairs are distinguished from exploratory matches.

| Task | Method | Budget | Accuracy [95% CI] | F1 | Mean tokens | Calls | Truncated runs | Missing answers | Job wall time (s) |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|
| math | cot | 8000 | 84.0% [70.7%, 95.3%] | NA | 2,467 | 150 | 12/150 | 12 | 3182.6 |
| math | self_consistency | 8000 | 78.0% [63.3%, 91.3%] | NA | 4,970 | 450 | 47/150 | 26 | 6432.1 |
| math | best_of_n | 8000 | 70.0% [54.0%, 84.7%] | NA | 6,509 | 724 | 128/150 | 40 | 7121.2 |
| math | debate | 4000 | 18.0% [8.0%, 28.7%] | NA | 5,132 | 750 | 137/150 | 122 | 5262.8 |
| math | orchestrator | 4000 | 28.0% [14.7%, 42.7%] | NA | 4,809 | 600 | 150/150 | 108 | 5457.7 |
| math | critic_refiner | 8000 | 63.3% [49.3%, 76.7%] | NA | 6,053 | 450 | 86/150 | 52 | 6829.7 |
| hotpotqa | cot | 4000 | 65.3% [50.0%, 80.0%] | 0.8282222222222223 | 2,352 | 150 | 5/150 | 5 | 1349.5 |
| hotpotqa | self_consistency | 8000 | 65.3% [50.0%, 80.0%] | 0.8328888888888889 | 7,038 | 450 | 12/150 | 3 | 3670.5 |
| hotpotqa | best_of_n | 4000 | 59.3% [43.3%, 74.7%] | 0.7164444444444444 | 10,418 | 741 | 149/150 | 26 | 4193.2 |
| hotpotqa | debate | 4000 | 18.0% [8.7%, 28.0%] | 0.21488888888888888 | 11,366 | 750 | 144/150 | 114 | 5520.2 |
| hotpotqa | orchestrator | 8000 | 60.0% [43.3%, 76.7%] | 0.7704550264550264 | 11,230 | 600 | 117/150 | 15 | 7468.9 |
| hotpotqa | critic_refiner | 4000 | 46.7% [31.3%, 62.0%] | 0.5573333333333335 | 7,668 | 450 | 141/150 | 56 | 4600.5 |

## Paired comparisons (multi minus single)

| Task | Single | Multi | Calibration gap | Actual gap | Accuracy difference (pp) [95% CI] |
|---|---|---|---:|---:|---|
| math | cot | debate | 160.7% | 108.0% | -66.0 [-79.3, -52.0] |
| math | cot | orchestrator | 146.9% | 94.9% | -56.0 [-71.3, -40.7] |
| math | cot | critic_refiner | 219.5% | 145.3% | -20.7 [-34.0, -8.0] |
| math | self_consistency | debate | 0.7% | 3.2% | -60.0 [-74.0, -45.3] |
| math | self_consistency | orchestrator | 4.6% | 3.2% | -50.0 [-66.0, -34.0] |
| math | self_consistency | critic_refiner | 23.5% | 21.8% | -14.7 [-24.0, -6.7] |
| math | best_of_n | debate | 25.1% | 21.2% | -52.0 [-66.0, -38.0] |
| math | best_of_n | orchestrator | 29.1% | 26.1% | -42.0 [-57.3, -28.0] |
| math | best_of_n | critic_refiner | 8.2% | 7.0% | -6.7 [-16.7, +2.0] |
| hotpotqa | cot | debate | 471.6% | 383.2% | -47.3 [-60.0, -34.7] |
| hotpotqa | cot | orchestrator | 431.8% | 377.4% | -5.3 [-12.0, +0.7] |
| hotpotqa | cot | critic_refiner | 260.3% | 226.0% | -18.7 [-27.3, -11.3] |
| hotpotqa | self_consistency | debate | 80.3% | 61.5% | -47.3 [-60.0, -34.7] |
| hotpotqa | self_consistency | orchestrator | 67.8% | 59.6% | -5.3 [-12.7, +2.0] |
| hotpotqa | self_consistency | critic_refiner | 13.7% | 9.0% | -18.7 [-27.3, -10.7] |
| hotpotqa | best_of_n | debate | 3.1% | 9.1% | -41.3 [-53.3, -29.3] |
| hotpotqa | best_of_n | orchestrator | 9.9% | 7.8% | +0.7 [-6.7, +8.0] |
| hotpotqa | best_of_n | critic_refiner | 38.9% | 26.4% | -12.7 [-20.7, -5.3] |

Calibration-selected matches confirmed on held-out data: 5/5.
All realized matches (including exploratory): 6/18.
A confidence interval including zero is not evidence of equivalence. Truncation associations do not establish causation. Missing token counts disable matching for the affected method.
See truncation_analysis.csv for aggregate failure counts and evaluation_coverage.json for the exact checkpoint hashes included. Job wall time is recorded accumulated runtime; it is not remote GPU time.
