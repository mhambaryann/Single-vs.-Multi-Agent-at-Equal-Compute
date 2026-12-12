# Project E: Single vs Multi-Agent at Equal Compute
AUA NLP course final project, group of 3. Deadline about Tue Dec 15, 23:53.

Question: multi-agent systems (debate, orchestrator with sub-agents, critic-refiner) are popular, but reported gains shrink against single-agent baselines given the same token budget. Find out when multi-agent designs actually help.

Must build:
- 3 multi-agent designs: two-solver debate with a judge; orchestrator with parallel sub-agents; solver-critic-refiner.
- Token-matched single-agent baselines: chain-of-thought, self-consistency@N, best-of-N with a verifier.
- 2 task types with programmatic verifiers: Task 1 math (GSM8K or a harder MATH subset, 300 items; a 20-item pilot decides, because if chain-of-thought is above 90% there is no room to see differences); Task 2 multi-hop QA (HotpotQA distractor setting, 150 items, exact match / F1).
- Ablations: number of rounds and agents, critic strictness, mixing different base models.

Evaluation: at least 300 items or at least 5 samples per item; 95% bootstrap confidence intervals; plot accuracy vs tokens consumed for every method; report tokens, model calls and wall-clock time for every experiment.

Stretch goals: a gating rule that decides when to escalate from single to multi-agent; regimes where multi-agent hurts; robustness to an adversarial agent.

Stack: LangGraph (version pinned). Evaluation harness: NeMo Gym if it works (beta, needs Python 3.13.14 or newer), otherwise our own small harness with a tasks JSONL and a verify() function.

Constraints: free APIs only (NVIDIA about 40 requests/min, OpenRouter :free 50 requests/day per account), local Ollama for debugging, public data only, keep concurrency at 1 or 2.

Grading: engineering 30%, rigor 20%, report 20%, innovation 20%, presentation 10%.
