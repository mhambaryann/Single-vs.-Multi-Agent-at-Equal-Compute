# Report audit: sources and checks for every reported number

Audit date: 2026-12-17. **Source of truth:** `origin/feature/final-submission` at commit `8aa0517`. The local `main` branch (`231cbd4`) does **not** contain the held-out results; it lacks `cb9541f` "Add complete held-out evaluation and final statistical results". All paths below are relative to a checkout of `feature/final-submission`.

## 1. How the numbers were checked

| Check | Method | Outcome |
|---|---|---|
| Held-out analysis | Re-ran `scripts.analyze_heldout --source results/finalization --max-batches 6` into a fresh directory | `method_summary.csv`, `paired_comparisons.csv`, `token_matching.csv` and `truncation_analysis.csv` are **byte-identical** to `results/heldout_analysis_final/` |
| Failure analysis | Re-ran `scripts.analyze_failures` with the reproduced coverage file | All 5 outputs are **byte-identical** to `results/failure_analysis_final/` |
| Totals | Independent script that reads the raw checkpoints directly, without the project's analysis code | 1,800 observations; 60 questions; 6,265 calls; 0 cached; 3,086 cut-off calls; tokens 5,633,281 / 6,368,462 / 12,001,743; job wall time 61,088.8 s; 551/672 vs. 433/1,128 correct; 579 missing answers, all in truncated executions. **All match the README.** |
| Paired CIs | Independent bootstrap of the 6 matched pairs with a different RNG (Python `random`, seed 12345) | Point estimates identical; CI bounds within ±1 pp of the analyzer's (e.g., MATH BoN vs. C–R upper bound +2.7 vs. +2.0). Conclusions unchanged. |
| Tests | `python -m pytest` on `final-submission` | **267 passed** |
| NeMo Gym held-out replay | `replay_results --heldout-source results/finalization` (no inference) | **New for this report:** 1,800/1,800 agree; 0 mismatches in prediction, correctness, reward and F1; 51.1 s; 984 observations with reward 1 (= 551 + 433 ✓). Saved to `report/nemo_gym_heldout_replay/`. |

## 2. Claim-to-source map

| Reported value | Source file | Measured or derived |
|---|---|---|
| Per-method accuracy, CI, F1, mean tokens, calls (Table 1) | `results/heldout_analysis_final/method_summary.csv` | measured; CIs derived (bootstrap) |
| Truncated executions and missing answers (Table 1, Fig. 4) | `results/heldout_analysis_final/truncation_analysis.csv`, `RESEARCH_FINDINGS.md` | measured |
| Paired differences and unadjusted CIs (Table 2, Fig. 3) | `results/heldout_analysis_final/paired_comparisons.csv` | derived |
| Bonferroni CIs | Computed during the audit as a sensitivity check (all 4 significant pairs stayed significant); **removed from the report** at the team's request, so Table 2 shows only the repository's bootstrap CIs | not reported |
| 5/5 calibration matches confirmed; 6/18 realized matches | `paired_comparisons.csv` (`confirmed_calibration_match`, `actual_matched`) | derived |
| Non-matched gaps of 21–383% | `paired_comparisons.csv` `actual_gap` (minimum 21.2%, maximum 383.2%) | derived |
| Frozen budgets and selection rule | `results/finalization/heldout_plan.json` | configuration |
| Calibration: 24 configurations, 120 observations | `results/finalization/calibration_summary.csv` | measured |
| MATH levels 8/10/12; HotpotQA 24 bridge / 6 comparison | `results/finalization/dataset_manifest.json` | counted |
| Role truncation (144/150, 92/97, 141/150); CoT mean 2,289 of 8,000 tokens | `results/failure_analysis_final/role_summary.csv`, `FAILURE_FINDINGS.md` | measured |
| Debate prompt share 67% (HotpotQA) | `method_summary.csv`: 1,141,199 / 1,704,864 | derived |
| Multi-agent tokens 3.3–4.8× CoT (HotpotQA) | 7,668 / 2,352 and 11,366 / 2,352 | derived |
| Ablations (Table 3) | `results/ablation_analysis/paired_ablations.csv` | measured (historical) |
| Gating results | `results/innovation/gating_summary.csv` | offline counterfactual |
| Adversarial status | `docs/adversarial_robustness.md` §10 ("Live robustness experiments have not yet been executed") | status |
| NeMo checks 7/7 and 12/12 | Re-run in `~/nemo-gym-env` (NeMo Gym 0.4.0, Python 3.12.16) on 2026-12-17 | measured |
| Historical replay 198/198 | `results/nemo_gym_historical_rerun/verification_summary.json` | measured |
| Live smoke test (638 tokens, correct) | `results/nemo_gym/live_smoke.json` | measured |
| Commits `ec5ee40` (calibration) and `9879173` (held-out) | README §9; `evaluation_coverage.json` (`git_commits: ["9879173"]`) | recorded |

## 3. Discrepancies found and how they were resolved

1. **Historical vs. held-out Debate on HotpotQA (72.7% vs. 18.0%).** Not a data error. The historical runs (`results/final/evaluation_manifest.json` files) used *B* = 8,000 for every method and temperature 0 for CoT and all multi-agent roles (0.7 only for SC and BoN), on different questions. The held-out run used *B* = 4,000 for Debate and temperature 0.7. Calibration shows HotpotQA Debate truncated 14/25 calls at 4k versus 1/25 at 8k (`calibration_summary.csv`). The report presents this as confounded (budget, temperature and questions) and does not pool the campaigns.
2. **Historical vs. held-out rankings in general** (for example, historical HotpotQA BoN and Orchestrator at 81.8%). Different design, so the historical results are reported only as context.
3. **`main` vs. `final-submission`.** `main` is 3 commits behind and lacks the held-out data, the final README and the analysis outputs. The report reflects `final-submission`.
4. **Test count.** An earlier README said 264 tests. The current count is 267: 3 tests were added with the NeMo held-out selection.
5. **README "held-out replay not performed".** It was performed for this report (§1). Update the README's NeMo Gym table if the report's statement is kept.
6. **CI bound differences of ≤ 0.7 pp** between independent bootstrap runs reflect Monte-Carlo variability. The report uses the analyzer's committed values.

## 4. Unresolved questions and items needing manual verification

- **Author names.** Added: Margarita Hambaryan, Serine Poghosyan, Elena Melkonyan.
- **Orchestrator planner fallback rate.** The fallback flag is not stored in the checkpoints, so how often malformed plans triggered the deterministic fallback in the held-out runs is unknown. The report does not claim a rate.
- **References.** At the team's request, the list was reduced to 3: Du et al. (2024), Wang et al. (2023) and Smit et al. (2024). Smit et al. was verified against PMLR 235 (pp. 45883–45905); spot-check the other two. Datasets (MATH-500, HotpotQA), LangGraph and NeMo Gym are now named without a formal citation; add their citations back if the course requires dataset and software citations.
- **Dataset licences** are not stated in the report. They are not needed for the analysis, but add them if the course requires it.
- **Hardware.** Inference ran on the NVIDIA hosted API. No local hardware or accelerator time was recorded, and the reported wall time is accumulated job time.

## 5. Limitations that must stay in the final report

- Only **6 of 18** pairs are token-matched. Do not generalize the 12 unmatched comparisons as equal-compute results.
- There are 30 questions per task. Repetitions are not independent items, and the CIs are bootstrap intervals not adjusted for multiple comparisons.
- The truncation–accuracy relation is **observational**.
- Ablations are historical, mostly 3 questions at ceiling, and partly cached.
- Adaptive gating is an **offline counterfactual** on historical data, not a live evaluation.
- Adversarial robustness is **implemented but not tested live**.
- NeMo Gym agreement reflects **shared graders**, not independent accuracy. No native NeMo Gym campaign was run, the YAML dataset paths are placeholders, and the live adapter uses the historical per-method temperatures.
- The results cover one model, one API, two English benchmarks and budgets limited to {4k, 8k}.

## 6. Final QA checklist

- Every number in Tables 1–3 and in the abstract was checked against the files above. ✓
- Figures 2–4 are generated by `report/make_figures.py` (saved in `report/report_figures/`, which `main.tex` uses directly) from the committed CSVs, with no hand-entered values. Figure 1 is a schematic checked against `baselines/*.py` and `agents/*.py` (budget splits: SC `B//k`; BoN `int(B·0.6)//k` per sample, rest per verifier; Debate and Orchestrator `divmod(B, n_calls)`; Critic–Refiner 40/20/40). ✓
- The abstract claims only measured results. The conclusion introduces no new findings. ✓
- No incomplete experiment is presented as completed: adversarial is "not validated", gating is "offline", native NeMo is "not run". ✓
- Build: see §7. The ACL version (`report/report.pdf`) is the only report. ✓

## 7. The report (`report/`)

- `main.tex` uses the official ACL style files (`acl.sty`, `acl_natbib.bst` from github.com/acl-org/acl-style-files, the same files as the Overleaf ACL template) in `[final]` (non-anonymous) mode, with bibliography `custom.bib`.
- An earlier single-column draft has been removed. Limitations follow the ACL convention: an unnumbered `Limitations` section after the conclusion.
- Build: `pdflatex main && bibtex main && pdflatex main && pdflatex main`. The build is clean (0 errors, 0 undefined references, 0 overfull boxes) and produces 7 pages (`report.pdf`).
- Font: the ACL template requires the `times` package, which renders as Nimbus Roman (a Times clone), not the Times New Roman TrueType font.
- `\usepackage{microtype}` is commented out because it is not installed locally. It is optional, and it can be re-enabled on Overleaf.
