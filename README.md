# Single vs. Multi-Agent at Equal Compute

This project compares single-agent and multi-agent LLM setups that are given the same compute budget (tokens and calls).

## Setup

Requires Python 3.13 (tested with 3.13.18; NeMo Gym needs 3.13.14 or newer). Uses [uv](https://docs.astral.sh/uv/).

```bash
uv venv --python 3.13 .venv
source .venv/bin/activate
uv pip install -r requirements.txt
cp .env.example .env   # then fill in BASE_URL, MODEL_ID, API_KEY
```

See [CLAUDE.md](CLAUDE.md) for project rules: all model calls go through `llm.chat()`, concurrency stays low, every run is dated, and only public data is used.
