# Agentic RAG Productionization Design

## Scope

Extend the verified DeepSeek Agentic RAG core with five independently testable layers: an offline evaluation harness, a FastAPI service, a production Docker image, GitHub Actions CI, and deployment-ready configuration/documentation.

## Architecture

The existing `run_verified_agent()` remains the single business-logic entry point. The API and evaluation harness consume it through small callable interfaces so both can inject fakes during tests. No retrieval, citation, or LLM behavior is duplicated in transport or evaluation code.

## Evaluation

A JSONL dataset stores questions and deterministic expectations: expected evidence sufficiency, required answer terms, required citation files, optional forbidden citation files, and maximum tool calls. The runner executes cases sequentially, captures latency and token/tool metadata, scores rule-based metrics, and writes timestamped JSON reports. Unit tests exercise scoring without network access; running the full dataset requires a DeepSeek API key.

## API

Expose `GET /health/live`, `GET /health/ready`, and `POST /v1/ask`. The ask endpoint validates input, calls the verified agent through dependency injection, and returns the answer, verified citations, evidence status, tool trace, token/request counts, repair count, latency, and request ID. Domain errors map to stable HTTP responses.

## Container and deployment

Use a Python 3.12 slim runtime, install locked dependencies with uv, run as a non-root user, bake the knowledge base into the image, and start one Uvicorn process through a Python module that reads `HOST` and `PORT`. Include Docker Compose for local use, a Render blueprint, and VPS/container deployment instructions. Secrets remain runtime environment variables.

## CI

On pull requests and pushes, install from `uv.lock`, run Ruff format and lint checks, execute tests with coverage, build the Python package, and build the Docker image without pushing. The workflow never requires a DeepSeek key because tests use fakes.

## Success criteria

- All existing tests remain green.
- Evaluation scoring is covered by deterministic unit tests.
- API endpoints are covered with FastAPI TestClient and fake agent runners.
- `uv run ruff format --check .`, `uv run ruff check .`, `uv run pytest`, and `uv build` pass.
- Dockerfile is deployment-ready; actual remote deployment requires user-owned platform credentials.
