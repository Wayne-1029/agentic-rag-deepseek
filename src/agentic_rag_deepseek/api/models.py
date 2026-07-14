from pydantic import BaseModel, Field, field_validator


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    max_steps: int | None = Field(default=None, ge=1, le=50)

    @field_validator("question")
    @classmethod
    def strip_question(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("question must not be blank")
        return stripped


class CitationResponse(BaseModel):
    file: str
    line_start: int
    line_end: int
    quote: str


class ToolTraceResponse(BaseModel):
    step: int
    tool_name: str
    arguments_json: str
    result_preview: str


class UsageResponse(BaseModel):
    requests: int
    input_tokens: int
    output_tokens: int
    repair_attempts: int
    tool_calls: int


class AskResponse(BaseModel):
    request_id: str
    answer: str
    evidence_sufficient: bool
    citations: list[CitationResponse]
    tool_trace: list[ToolTraceResponse]
    usage: UsageResponse
    latency_ms: float


class HealthResponse(BaseModel):
    status: str


class ReadinessResponse(BaseModel):
    status: str
    knowledge_base_ready: bool
    deepseek_configured: bool
