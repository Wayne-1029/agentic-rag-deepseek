# DeepSeek Agentic RAG

A production-oriented Agentic RAG service over engineering documents. DeepSeek autonomously discovers files, runs exact text searches, reads bounded source ranges, and returns a structured answer whose citations are rechecked against the original files before they reach the caller.

## Project positioning

> A verifiable engineering knowledge assistant built with DeepSeek Tool Calling, deterministic filesystem tools, exact citation validation, an offline evaluation harness, FastAPI, Docker, and GitHub Actions.

This project deliberately does **not** use a vector database. It targets code-like and runbook-like knowledge where exact identifiers, line-level evidence, freshness, and multi-hop document traversal are more important than fuzzy semantic similarity.

## Architecture

```text
Question
  │
  ▼
DeepSeek search loop
  ├─ list_files(pattern)
  ├─ grep(pattern, max_results)
  └─ read_file(path, offset, limit)
  │
  ▼
Search-stage draft
  │
  ▼
JSON finalizer
  │
  ▼
Pydantic validation
  │
  ▼
Exact file + line + quote verification
  ├─ valid ──────────────► Verified answer
  └─ invalid ─► one bounded repair ─► verify again
```

Production interfaces:

```text
Verified Agent Core
   ├─ FastAPI /v1/ask
   └─ Offline Eval Runner
```

Both interfaces reuse `run_verified_agent()`; retrieval and citation logic are not duplicated.

## Technology stack

- Python 3.12
- DeepSeek V4-Flash through the OpenAI-compatible SDK
- Manual Tool Calling Agent Loop
- Pydantic v2 structured output
- FastAPI and Uvicorn
- uv and locked dependencies
- Ruff
- pytest and pytest-cov
- Docker and Docker Compose
- GitHub Actions

## Reliability and security boundaries

- Knowledge access is restricted to `data/notes`.
- Resolved paths outside the knowledge root are rejected.
- `grep` returns at most 100 matches; default is 30.
- `read_file` returns at most 200 lines per call.
- Agent search steps have a hard limit.
- Tool failures are returned as agent-readable results instead of crashing recoverable runs.
- Final answers must conform to `SearchAnswer`.
- Evidence-sufficient answers require citations.
- Every citation is re-read and compared with the exact source lines.
- Citation repair is limited to one attempt by default.
- API errors use stable status codes and request IDs.
- Docker runs as a non-root user.

## Project structure

```text
.
├── data/notes/                     # Example engineering knowledge base
├── evals/
│   ├── dataset.jsonl               # 10 deterministic evaluation cases
│   ├── run_evals.py                # Evaluation CLI
│   └── results/                    # Timestamped JSON reports (ignored)
├── src/agentic_rag_deepseek/
│   ├── agent/                      # Search loop, finalizer, verification
│   ├── api/                        # FastAPI models, dependencies, server
│   ├── evaluation/                 # Dataset models, scorer, report runner
│   ├── llm/                        # DeepSeek client factory
│   └── tools/                      # list_files, grep, read_file
├── tests/                          # Network-free unit and API tests
├── .github/workflows/ci.yml
├── Dockerfile
├── docker-compose.yml
├── render.yaml
└── deploy/README.md
```

## Local setup

```powershell
uv sync
Copy-Item .env.example .env
```

Set the key in `.env`:

```dotenv
DEEPSEEK_API_KEY=your_key
```

Run the verified CLI demo:

```powershell
uv run python scripts\demo_verified_agent.py
```

## FastAPI

Start locally:

```powershell
uv run python -m agentic_rag_deepseek.api.server
```

Endpoints:

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/health/live` | Process liveness |
| `GET` | `/health/ready` | Knowledge base and DeepSeek configuration readiness |
| `POST` | `/v1/ask` | Run verified Agentic RAG |
| `GET` | `/docs` | Swagger UI |

Example request:

```powershell
curl.exe -X POST http://localhost:8000/v1/ask `
  -H "Content-Type: application/json" `
  -H "X-Request-ID: demo-001" `
  -d '{"question":"为什么 nightly heavy-deploy job 要在 03:47 UTC 运行？","max_steps":8}'
```

Response fields include:

- `answer`
- `evidence_sufficient`
- verified `citations`
- `tool_trace`
- request/tool/token usage
- citation repair count
- latency and request ID

## Offline evaluation

The dataset contains eight answerable cases and two insufficient-evidence cases. Each case specifies:

- expected evidence sufficiency
- answer concept groups, with aliases
- required and forbidden citation files
- optional maximum tool-call count
- tags

Validate the dataset without using the API:

```powershell
uv run python evals\run_evals.py --validate-only
```

Run a small smoke evaluation:

```powershell
uv run python evals\run_evals.py --max-cases 2
```

Run the complete evaluation and require an 80% pass rate:

```powershell
uv run python evals\run_evals.py --fail-under 0.8
```

Each run saves `evals/results/eval_<timestamp>.json` with:

- total and per-case pass/fail results
- evidence-sufficiency accuracy
- concept and citation checks
- latency
- API requests and tool calls
- input/output tokens
- repair attempts
- captured exceptions

The scoring layer is deterministic. It does not use another LLM as a judge.

## Quality checks

```powershell
uv run ruff format --check .
uv run ruff check .
uv run pytest --cov=agentic_rag_deepseek --cov-report=term-missing
uv build
```

Tests use fake model clients and fake tool executors, so CI does not need a DeepSeek key.

## Docker

```powershell
docker build -t deepseek-agentic-rag:1.0.0 .
docker run --rm --env-file .env -p 8000:8000 deepseek-agentic-rag:1.0.0
```

Or:

```powershell
docker compose up --build
```

The image uses a pinned uv binary, locked production dependencies, a non-root user, an exec-form Python command, and a liveness health check.

## CI and deployment

GitHub Actions performs:

1. locked dependency installation
2. Ruff format checking
3. Ruff linting
4. evaluation-dataset validation
5. pytest with an 80% coverage gate
6. wheel and source-distribution build
7. Docker image build

Deployment options and exact steps are documented in [`deploy/README.md`](deploy/README.md). The repository includes a Render Blueprint; Railway and ordinary Linux VPS deployment use the same Dockerfile.

## Engineering trade-offs

### Why Agentic RAG here

- Exact timestamps, error codes, symbols, and file references matter.
- The filesystem remains the live source of truth.
- Tool traces expose how evidence was found.
- The agent can follow references across documents.

### Where this approach is weaker

- Fuzzy paraphrase retrieval is weaker than embeddings.
- Multi-step search has greater latency and token cost.
- Agent decisions are less deterministic than fixed top-k retrieval.
- The current pure-Python grep should be replaced with ripgrep or hybrid retrieval for very large corpora.

## Resume bullet

After running the evaluation set and replacing the placeholders with measured numbers:

> Built and deployed a DeepSeek-powered Agentic RAG service for engineering knowledge, implementing autonomous file discovery, regex retrieval, bounded source reading, Pydantic structured output, and exact line-level citation verification; added a 10-case offline evaluation harness, FastAPI API, non-root Docker image, and GitHub Actions CI with an 80% coverage gate, achieving **X%** evaluation pass rate at **Y ms** average latency.

Do not put `X%` or `Y ms` on a resume until they come from a saved evaluation report.
