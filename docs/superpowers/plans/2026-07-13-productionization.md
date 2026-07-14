# Agentic RAG Productionization Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add an offline evaluation harness, FastAPI service, Docker image, CI workflow, and deployment documentation around the existing verified Agentic RAG core.

**Architecture:** Keep `run_verified_agent()` as the only domain entry point. Add adapter layers for evaluation and HTTP transport with injected callables for deterministic tests. Package and deploy the same application with a locked uv environment and a single non-root container process.

**Tech Stack:** Python 3.12, DeepSeek OpenAI-compatible API, Pydantic v2, FastAPI, Uvicorn, pytest, Ruff, uv, Docker, GitHub Actions.

## Global Constraints

- Do not require a real DeepSeek API key in unit tests or CI.
- Preserve exact citation verification and bounded citation repair.
- Store evaluation cases as JSONL and reports as JSON.
- Run a single Uvicorn process per container.
- Keep runtime secrets out of images and source control.

---

### Task 1: Evaluation domain and scorer

**Files:**
- Create: `src/agentic_rag_deepseek/evaluation/models.py`
- Create: `src/agentic_rag_deepseek/evaluation/scoring.py`
- Create: `tests/test_evaluation.py`

- [ ] Write failing tests for case validation and rule-based scoring.
- [ ] Run the tests and confirm missing-module failures.
- [ ] Implement evaluation models and scorer.
- [ ] Run the focused tests and the full suite.

### Task 2: Evaluation runner and dataset

**Files:**
- Create: `src/agentic_rag_deepseek/evaluation/runner.py`
- Create: `src/agentic_rag_deepseek/evaluation/__init__.py`
- Create: `evals/dataset.jsonl`
- Create: `evals/run_evals.py`

- [ ] Add tests for dataset loading and report aggregation.
- [ ] Implement sequential execution, metadata capture, and JSON report persistence.
- [ ] Add ten grounded evaluation cases including insufficient-evidence cases.
- [ ] Verify CLI help and dataset loading without making API calls.

### Task 3: FastAPI service

**Files:**
- Create: `src/agentic_rag_deepseek/api/models.py`
- Create: `src/agentic_rag_deepseek/api/dependencies.py`
- Create: `src/agentic_rag_deepseek/api/main.py`
- Create: `src/agentic_rag_deepseek/api/server.py`
- Create: `tests/test_api.py`

- [ ] Write endpoint tests using a fake agent runner.
- [ ] Implement health and ask endpoints with stable error mapping.
- [ ] Verify OpenAPI generation and all endpoint tests.

### Task 4: Packaging, Docker, and CI

**Files:**
- Modify: `pyproject.toml`
- Modify: `.env.example`
- Create: `Dockerfile`
- Create: `.dockerignore`
- Create: `docker-compose.yml`
- Create: `.github/workflows/ci.yml`

- [ ] Add FastAPI/Uvicorn runtime dependencies and HTTP/coverage dev dependencies.
- [ ] Regenerate `uv.lock`.
- [ ] Add a non-root uv-based image and local Compose service.
- [ ] Add CI checks for Ruff, tests, coverage, package build, and Docker build.

### Task 5: Deployment and portfolio documentation

**Files:**
- Create: `render.yaml`
- Create: `deploy/README.md`
- Modify: `README.md`

- [ ] Document local API, evaluation, Docker, CI, Render/Railway/VPS deployment, architecture, metrics, limitations, and resume bullets.
- [ ] Verify all documented local commands that do not require Docker or a live API key.
- [ ] Create the final distributable archive.
