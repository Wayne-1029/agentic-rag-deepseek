# Deployment Guide

The application is deployed as one stateless Docker container. The Markdown knowledge base is baked into the image, while `DEEPSEEK_API_KEY` is injected at runtime.

## Required environment variables

```dotenv
DEEPSEEK_API_KEY=your_real_key
```

Optional variables:

```dotenv
DEEPSEEK_BASE_URL=https://api.deepseek.com
DEEPSEEK_MODEL=deepseek-v4-flash
KNOWLEDGE_BASE_DIR=data/notes
AGENT_MAX_STEPS=8
CITATION_REPAIR_ATTEMPTS=1
HOST=0.0.0.0
PORT=8000
LOG_LEVEL=INFO
```

Never bake `.env` into an image or commit it to Git.

## Local Docker

```powershell
Copy-Item .env.example .env
# Fill DEEPSEEK_API_KEY in .env

docker compose up --build
```

Verify:

```powershell
curl.exe http://localhost:8000/health/live
curl.exe http://localhost:8000/health/ready
```

Ask a question:

```powershell
curl.exe -X POST http://localhost:8000/v1/ask `
  -H "Content-Type: application/json" `
  -d '{"question":"为什么 nightly heavy-deploy 在 03:47 UTC 运行？"}'
```

## Render

The repository includes `render.yaml`.

1. Push the project to GitHub.
2. In Render, create a Blueprint from the repository.
3. Enter `DEEPSEEK_API_KEY` when Render asks for the unsynced secret.
4. Render builds `Dockerfile`, checks `/health/ready`, and deploys after linked CI checks pass.
5. Open `/docs` for Swagger UI after deployment.

The included blueprint uses a free web instance for portfolio demonstrations. Change `plan` when stable latency or always-on availability is required.

## Railway

Railway detects the root `Dockerfile` automatically.

1. Create a project from the GitHub repository.
2. Add `DEEPSEEK_API_KEY` under Variables.
3. Deploy. Railway provides `PORT`; `api.server` reads it automatically.
4. Configure `/health/ready` as the service health-check path.
5. Generate a public domain and test `/docs` and `/v1/ask`.

No Railway-specific configuration file is required for this repository.

## Linux VPS

Install Docker, clone the repository, then:

```bash
cp .env.example .env
# edit .env and set DEEPSEEK_API_KEY

docker build -t deepseek-agentic-rag:1.0.0 .
docker run -d \
  --name deepseek-agentic-rag \
  --restart unless-stopped \
  --env-file .env \
  -p 127.0.0.1:8000:8000 \
  deepseek-agentic-rag:1.0.0
```

Put Nginx, Caddy, or another TLS-terminating reverse proxy in front of `127.0.0.1:8000`. Do not expose the service publicly without rate limiting and an authentication layer because every successful request can incur model cost.

## Operational checks

- Liveness: `GET /health/live`
- Readiness: `GET /health/ready`
- API docs: `GET /docs`
- Container logs: `docker logs deepseek-agentic-rag`
- Local test suite: `uv run pytest`
- Evaluation dataset validation: `uv run python evals/run_evals.py --validate-only`
- Live evaluation: `uv run python evals/run_evals.py --fail-under 0.8`

## What is not automated

This repository is deployment-ready but does not contain platform credentials. A live deployment cannot be created until the repository is pushed to the user's Git provider and a DeepSeek key is configured on the chosen platform.
