from collections.abc import Callable

import pytest
from fastapi.testclient import TestClient

from agentic_rag_deepseek.agent import (
    AgentStepLimitExceeded,
    Citation,
    SearchAnswer,
    StructuredOutputError,
    ToolTrace,
    VerifiedAgentRunResult,
)
from agentic_rag_deepseek.api.dependencies import get_agent_runner
from agentic_rag_deepseek.api.main import create_app


def make_result() -> VerifiedAgentRunResult:
    return VerifiedAgentRunResult(
        output=SearchAnswer(
            answer="部署在 03:47 UTC，为 ETL 留出缓冲。",
            citations=[
                Citation(
                    file="07-data-pipeline-docs.md",
                    line_start=45,
                    line_end=47,
                    quote="source quote",
                )
            ],
            evidence_sufficient=True,
        ),
        tool_trace=[
            ToolTrace(
                step=1,
                tool_name="grep",
                arguments_json='{"pattern":"03:47"}',
                result_preview="match",
            )
        ],
        requests=3,
        input_tokens=100,
        output_tokens=20,
        repair_attempts=0,
    )


def make_client(runner: Callable[..., VerifiedAgentRunResult]) -> TestClient:
    app = create_app()
    app.dependency_overrides[get_agent_runner] = lambda: runner
    return TestClient(app)


def test_liveness_endpoint() -> None:
    client = make_client(lambda *_args, **_kwargs: make_result())

    response = client.get("/health/live")

    assert response.status_code == 200
    assert response.json() == {"status": "alive"}


def test_ask_endpoint_returns_verified_answer() -> None:
    captured: dict[str, object] = {}

    def runner(question: str, **kwargs: object) -> VerifiedAgentRunResult:
        captured["question"] = question
        captured.update(kwargs)
        return make_result()

    client = make_client(runner)
    response = client.post(
        "/v1/ask",
        json={"question": "为什么部署在 03:47？", "max_steps": 6},
        headers={"X-Request-ID": "req-test"},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["request_id"] == "req-test"
    assert body["answer"].startswith("部署在 03:47")
    assert body["evidence_sufficient"] is True
    assert body["citations"][0]["file"] == "07-data-pipeline-docs.md"
    assert body["tool_trace"][0]["tool_name"] == "grep"
    assert body["usage"] == {
        "requests": 3,
        "input_tokens": 100,
        "output_tokens": 20,
        "repair_attempts": 0,
        "tool_calls": 1,
    }
    assert body["latency_ms"] >= 0
    assert captured == {
        "question": "为什么部署在 03:47？",
        "max_steps": 6,
        "verbose": False,
    }


def test_ask_endpoint_validates_empty_question() -> None:
    client = make_client(lambda *_args, **_kwargs: make_result())

    response = client.post("/v1/ask", json={"question": "   "})

    assert response.status_code == 422


@pytest.mark.parametrize(
    ("error", "expected_status", "expected_code"),
    [
        (AgentStepLimitExceeded("limit"), 504, "agent_step_limit_exceeded"),
        (StructuredOutputError("bad json"), 502, "invalid_model_output"),
        (RuntimeError("DEEPSEEK_API_KEY is missing"), 503, "service_not_configured"),
    ],
)
def test_ask_endpoint_maps_domain_errors(
    error: Exception,
    expected_status: int,
    expected_code: str,
) -> None:
    def runner(*_args: object, **_kwargs: object) -> VerifiedAgentRunResult:
        raise error

    client = make_client(runner)
    response = client.post("/v1/ask", json={"question": "test"})

    assert response.status_code == expected_status
    assert response.json()["detail"]["code"] == expected_code
    assert "request_id" in response.json()["detail"]
