import logging
import time
from typing import Annotated
from uuid import uuid4

from fastapi import Depends, FastAPI, Header, HTTPException, Response, status

from agentic_rag_deepseek.agent import (
    AgentStepLimitExceeded,
    CitationVerificationError,
    StructuredOutputError,
)
from agentic_rag_deepseek.api.dependencies import AgentRunner, get_agent_runner
from agentic_rag_deepseek.api.models import (
    AskRequest,
    AskResponse,
    CitationResponse,
    HealthResponse,
    ReadinessResponse,
    ToolTraceResponse,
    UsageResponse,
)
from agentic_rag_deepseek.config import settings

logger = logging.getLogger(__name__)


def create_app() -> FastAPI:
    app = FastAPI(
        title="DeepSeek Agentic RAG API",
        version="1.0.0",
        description=(
            "Verified engineering-document question answering with autonomous "
            "file search and exact source citations."
        ),
    )

    @app.get("/health/live", response_model=HealthResponse, tags=["health"])
    def liveness() -> HealthResponse:
        return HealthResponse(status="alive")

    @app.get(
        "/health/ready",
        response_model=ReadinessResponse,
        tags=["health"],
        responses={503: {"description": "Service is not fully configured"}},
    )
    def readiness() -> ReadinessResponse:
        knowledge_base_ready = settings.knowledge_base_path.is_dir()
        deepseek_configured = settings.deepseek_api_key is not None
        if not knowledge_base_ready or not deepseek_configured:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail={
                    "code": "service_not_ready",
                    "knowledge_base_ready": knowledge_base_ready,
                    "deepseek_configured": deepseek_configured,
                },
            )
        return ReadinessResponse(
            status="ready",
            knowledge_base_ready=True,
            deepseek_configured=True,
        )

    @app.post(
        "/v1/ask",
        response_model=AskResponse,
        tags=["agent"],
        responses={
            502: {"description": "Model output or citation verification failed"},
            503: {"description": "DeepSeek is not configured"},
            504: {"description": "Agent search step limit exceeded"},
        },
    )
    def ask(
        payload: AskRequest,
        response: Response,
        runner: Annotated[AgentRunner, Depends(get_agent_runner)],
        x_request_id: Annotated[str | None, Header(alias="X-Request-ID")] = None,
    ) -> AskResponse:
        request_id = x_request_id or str(uuid4())
        response.headers["X-Request-ID"] = request_id
        started = time.perf_counter()

        try:
            result = runner(
                payload.question,
                max_steps=payload.max_steps,
                verbose=False,
            )
        except AgentStepLimitExceeded as exc:
            raise _http_error(504, "agent_step_limit_exceeded", request_id, str(exc)) from exc
        except (StructuredOutputError, CitationVerificationError) as exc:
            raise _http_error(502, "invalid_model_output", request_id, str(exc)) from exc
        except RuntimeError as exc:
            if "DEEPSEEK_API_KEY" in str(exc):
                raise _http_error(503, "service_not_configured", request_id, str(exc)) from exc
            logger.exception("Agent runtime failure request_id=%s", request_id)
            raise _http_error(
                500, "agent_runtime_error", request_id, "Agent execution failed."
            ) from exc
        except Exception as exc:  # noqa: BLE001 - HTTP boundary must hide internals
            logger.exception("Unexpected agent failure request_id=%s", request_id)
            raise _http_error(
                500, "internal_error", request_id, "Unexpected server error."
            ) from exc

        latency_ms = round((time.perf_counter() - started) * 1000, 2)
        return AskResponse(
            request_id=request_id,
            answer=result.answer,
            evidence_sufficient=result.output.evidence_sufficient,
            citations=[
                CitationResponse.model_validate(item.model_dump()) for item in result.citations
            ],
            tool_trace=[
                ToolTraceResponse.model_validate(item.__dict__) for item in result.tool_trace
            ],
            usage=UsageResponse(
                requests=result.requests,
                input_tokens=result.input_tokens,
                output_tokens=result.output_tokens,
                repair_attempts=result.repair_attempts,
                tool_calls=len(result.tool_trace),
            ),
            latency_ms=latency_ms,
        )

    return app


def _http_error(status_code: int, code: str, request_id: str, message: str) -> HTTPException:
    return HTTPException(
        status_code=status_code,
        detail={
            "code": code,
            "message": message,
            "request_id": request_id,
        },
    )


app = create_app()
