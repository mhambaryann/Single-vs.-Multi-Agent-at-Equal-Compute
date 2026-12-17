# equal_compute resources server

This NeMo Gym resources server verifies answers for the *Single vs. Multi-Agent at
Equal Compute* project. It provides a `/verify` endpoint for two tasks:

| `task` | Grader | Output |
|---|---|---|
| `math` (MATH-500, level ≥ 3) | `tasks/math_hard.score`: last `Answer:` line or `\boxed{}`, LaTeX normalisation, numeric and fraction equivalence | `predicted`, `correct`, `reward` |
| `hotpotqa` (distractor setting) | `tasks/hotpot_task.score`: last `Answer:` line, SQuAD normalisation, exact match and token F1 | `predicted`, `correct`, `reward`, `f1` |

The reward is binary: `1.0` if correct, `0.0` otherwise. A missing answer is incorrect.
Any other `task` value is rejected with HTTP 422.

The server does not reimplement grading. It runs the project's own scoring functions
in the primary project interpreter (Python 3.13) through a subprocess, while NeMo Gym
runs under Python 3.12. The interpreter path defaults to `<repo>/.venv/bin/python` and
can be changed with `EQUAL_COMPUTE_PYTHON`.

Setup, reproduction commands, results and limitations are documented in
[`docs/nemo_gym.md`](../../../docs/nemo_gym.md).

Quick check (offline, from the repository root):

```bash
"$HOME/nemo-gym-env/bin/python" -m nemo_gym_integration.smoke_verify
```

## Status

* Validated by 7 endpoint checks, 12 mocked agent-adapter checks, a replay of 198 saved
  historical observations (100% scoring agreement, 0 mismatches) and one live smoke
  test.
* `configs/equal_compute.yaml` is the generated native config. Its dataset paths under
  `data/` are **placeholders** (the files do not exist) and `verified: false`. No native
  NeMo Gym benchmark campaign has been run with it.

# Data links

* MATH-500: https://huggingface.co/datasets/HuggingFaceH4/MATH-500
* HotpotQA (distractor): https://huggingface.co/datasets/hotpotqa/hotpot_qa

Only public data is used. No dataset files are bundled with this server.

# Licensing information

* Code: Apache 2.0 (NeMo Gym template header), together with the project's own code.
* Data: MATH, MIT License; HotpotQA, CC BY-SA 4.0. Check the dataset cards linked above.

Dependencies
- nemo_gym: Apache 2.0
