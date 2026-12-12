# CLAUDE.md

Rules for this project. Follow them in all code and experiments.

Read docs/PROJECT_BRIEF.md before planning any work.

## Configuration
- Read `BASE_URL`, `MODEL_ID` and `API_KEY` from `.env` with python-dotenv. Never put them in code, and never commit `.env`.
- `.env.example` lists the variables you need to set.

## Model calls
- Every model call goes through `chat()` in `llm.py`. Never call the client directly anywhere else.
- `chat()` must have:
  - a disk cache under `cache/`
  - throttling (rate limiting)
  - retry with exponential backoff
  - token logging (prompt and completion tokens for each call)

## Reproducibility
- Pin exact package versions (`==`) in `requirements.txt`.
- Record the date of every run in its outputs or logs.

## Concurrency
- Keep model-call concurrency at 1 or 2. Never go higher.

## Reporting
- Every experiment reports total tokens, number of model calls and wall-clock time.

## Data
- Use public data only.
