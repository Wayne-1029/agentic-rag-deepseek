# Verification Record

Verification date: 2026-07-13

## Completed locally

- `uv run ruff format --check .`: passed
- `uv run ruff check .`: passed
- Evaluation dataset validation: 10/10 cases parsed successfully
- Test suite: 34 passed
- Statement coverage: 84.99%, above the configured 80% CI gate
- Python package build: wheel and source distribution created successfully
- YAML parsing: GitHub Actions, Docker Compose, and Render Blueprint parsed successfully
- API process smoke test:
  - `GET /health/live`: 200
  - `GET /health/ready` without an API key: expected 503
  - OpenAPI includes `/v1/ask`, `/health/live`, and `/health/ready`

The verification environment supplied Python 3.13.5. The repository pins Python 3.12 for local setup, CI, and the Docker base image, and declares `requires-python = ">=3.12"`.

## Not executed in this environment

- A live 10-case DeepSeek evaluation was not run because no user API key was available. Run `uv run python evals/run_evals.py --fail-under 0.8` after configuring `.env`.
- A Docker image build was not executed because the artifact environment did not provide a Docker daemon. The Dockerfile received static checks, and GitHub Actions contains the real `docker build` quality gate.
- No remote Render, Railway, or VPS deployment was created because those actions require the user's Git provider, platform account, and secret configuration.
