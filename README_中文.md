# DeepSeek Agentic RAG

一个面向生产环境的工程文档 Agentic RAG 服务。DeepSeek 可以自主发现文件、执行精确文本搜索、读取受限范围的源文档，并返回结构化答案；答案中的引用会在返回给调用方之前，重新与原始文件进行逐行校验。

## 项目定位

> 一个基于 DeepSeek Tool Calling、确定性文件系统工具、精确引用校验、离线评测框架、FastAPI、Docker 和 GitHub Actions 构建的可验证工程知识助手。

本项目有意**不使用向量数据库**。它主要面向代码、运行手册、架构决策记录等工程知识场景。在这些场景中，精确标识符、行级证据、知识新鲜度和跨文档多跳追踪，通常比模糊语义相似度更重要。

## 系统架构

```text
用户问题
  │
  ▼
DeepSeek 搜索循环
  ├─ list_files(pattern)
  ├─ grep(pattern, max_results)
  └─ read_file(path, offset, limit)
  │
  ▼
搜索阶段草稿
  │
  ▼
JSON Finalizer
  │
  ▼
Pydantic 结构校验
  │
  ▼
文件 + 行号 + 原文精确验证
  ├─ 验证通过 ──────────────► 返回可验证答案
  └─ 验证失败 ─► 最多一次受限修复 ─► 再次验证
```

生产接口：

```text
Verified Agent Core
   ├─ FastAPI /v1/ask
   └─ Offline Eval Runner
```

FastAPI 和离线评测都复用 `run_verified_agent()`，检索逻辑和引用验证逻辑不会重复实现。

## 技术栈

- Python 3.12
- 通过 OpenAI-compatible SDK 调用 DeepSeek V4-Flash
- 手写 Tool Calling Agent Loop
- Pydantic v2 结构化输出
- FastAPI 和 Uvicorn
- uv 与锁定依赖
- Ruff
- pytest 和 pytest-cov
- Docker 和 Docker Compose
- GitHub Actions

## 可靠性与安全边界

- 知识库访问被限制在 `data/notes` 目录中。
- 所有解析后位于知识库根目录之外的路径都会被拒绝。
- `grep` 最多返回 100 条匹配结果，默认返回 30 条。
- `read_file` 每次最多返回 200 行。
- Agent 搜索步骤设置硬性上限。
- 可恢复的工具错误会作为 Agent 可读结果返回，而不是直接导致整个运行崩溃。
- 最终答案必须符合 `SearchAnswer` 结构。
- 当 `evidence_sufficient=true` 时，答案必须至少包含一个引用。
- 每条引用都会重新读取源文件，并与指定行原文进行精确比对。
- 引用修复默认最多执行一次。
- API 错误使用稳定的 HTTP 状态码和 Request ID。
- Docker 容器使用非 root 用户运行。

## 项目结构

```text
.
├── data/notes/                     # 示例工程知识库
├── evals/
│   ├── dataset.jsonl               # 10 条确定性评测用例
│   ├── run_evals.py                # 评测命令行入口
│   └── results/                    # 带时间戳的 JSON 报告（已忽略）
├── src/agentic_rag_deepseek/
│   ├── agent/                      # 搜索循环、Finalizer、引用验证
│   ├── api/                        # FastAPI 模型、依赖注入、服务入口
│   ├── evaluation/                 # 数据集模型、评分器、报告执行器
│   ├── llm/                        # DeepSeek Client 工厂
│   └── tools/                      # list_files、grep、read_file
├── tests/                          # 不依赖网络的单元测试和 API 测试
├── .github/workflows/ci.yml
├── Dockerfile
├── docker-compose.yml
├── render.yaml
└── deploy/README.md
```

## 本地安装

```powershell
uv sync
Copy-Item .env.example .env
```

在 `.env` 中配置 API Key：

```dotenv
DEEPSEEK_API_KEY=your_key
```

运行带结构化输出和引用验证的 CLI 示例：

```powershell
uv run python scripts\demo_verified_agent.py
```

## FastAPI

本地启动：

```powershell
uv run python -m agentic_rag_deepseek.api.server
```

接口说明：

| 方法 | 路径 | 作用 |
|---|---|---|
| `GET` | `/health/live` | 检查服务进程是否存活 |
| `GET` | `/health/ready` | 检查知识库和 DeepSeek 配置是否就绪 |
| `POST` | `/v1/ask` | 执行带引用验证的 Agentic RAG |
| `GET` | `/docs` | 打开 Swagger UI |

请求示例：

```powershell
curl.exe -X POST http://localhost:8000/v1/ask `
  -H "Content-Type: application/json" `
  -H "X-Request-ID: demo-001" `
  -d '{"question":"为什么 nightly heavy-deploy job 要在 03:47 UTC 运行？","max_steps":8}'
```

响应字段包括：

- `answer`
- `evidence_sufficient`
- 已验证的 `citations`
- `tool_trace`
- API 请求次数、工具调用次数和 Token 使用量
- 引用修复次数
- 延迟和 Request ID

## 离线评测

评测数据集包含 8 条可回答问题和 2 条证据不足问题。每条用例定义：

- 预期的证据充分性
- 带别名的答案概念组
- 必须引用和禁止引用的文件
- 可选的最大工具调用次数
- 标签

仅验证评测数据集，不调用 DeepSeek API：

```powershell
uv run python evals\run_evals.py --validate-only
```

运行少量冒烟评测：

```powershell
uv run python evals\run_evals.py --max-cases 2
```

运行完整评测，并要求通过率至少为 80%：

```powershell
uv run python evals\run_evals.py --fail-under 0.8
```

每次运行都会保存：

```text
evals/results/eval_<timestamp>.json
```

报告包含：

- 总体和单条用例的通过/失败结果
- 证据充分性准确率
- 答案概念和引用检查
- 延迟
- API 请求次数和工具调用次数
- 输入/输出 Token
- 引用修复次数
- 捕获到的异常

评分层是确定性的，不使用另一个 LLM 作为裁判。

## 质量检查

```powershell
uv run ruff format --check .
uv run ruff check .
uv run pytest --cov=agentic_rag_deepseek --cov-report=term-missing
uv build
```

测试使用 Fake Model Client 和 Fake Tool Executor，因此 CI 不需要配置 DeepSeek API Key。

## Docker

```powershell
docker build -t deepseek-agentic-rag:1.0.0 .
docker run --rm --env-file .env -p 8000:8000 deepseek-agentic-rag:1.0.0
```

或者：

```powershell
docker compose up --build
```

镜像使用固定版本的 uv、锁定的生产依赖、非 root 用户、exec-form Python 启动命令和存活健康检查。

## CI 与部署

GitHub Actions 自动执行：

1. 安装锁定依赖
2. Ruff 格式检查
3. Ruff lint 检查
4. 评测数据集校验
5. pytest，并设置 80% 覆盖率门槛
6. 构建 wheel 和 source distribution
7. 构建 Docker 镜像

部署方式和详细步骤位于：

```text
deploy/README.md
```

仓库中包含 Render Blueprint。Railway 和普通 Linux VPS 部署复用同一个 Dockerfile。

## 工程取舍

### 为什么这里选择 Agentic RAG

- 时间戳、错误码、符号名和文件引用需要精确匹配。
- 文件系统始终是实时的知识源。
- 工具调用轨迹可以展示证据是如何被找到的。
- Agent 可以顺着文档中的引用继续跨文档检索。

### 这种方案的局限

- 对模糊改写和近义表达的检索能力弱于 Embedding。
- 多步搜索会增加延迟和 Token 成本。
- Agent 决策的确定性低于固定 Top-K 检索。
- 当知识库规模很大时，当前纯 Python `grep` 应替换为 ripgrep 或混合检索。

## 简历项目描述

完成真实评测后，将占位符替换为实际测量结果：

> 构建并部署基于 DeepSeek 的工程知识 Agentic RAG 服务，实现自主文件发现、正则全文检索、受限范围源文档读取、Pydantic 结构化输出和行级精确引用校验；补充 10 条离线评测集、FastAPI 服务、非 root Docker 镜像和 GitHub Actions CI，并设置 80% 测试覆盖率门槛，最终达到 **X%** 评测通过率和 **Y ms** 平均延迟。

在没有从已保存的评测报告中取得真实数据之前，不要把 `X%` 或 `Y ms` 写进简历。
