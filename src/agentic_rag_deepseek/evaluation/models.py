from datetime import UTC, datetime

from pydantic import BaseModel, Field, model_validator


class EvalCase(BaseModel):
    """One deterministic evaluation case and its rule-based expectations."""

    id: str = Field(min_length=1)
    question: str = Field(min_length=1)
    expected_evidence_sufficient: bool
    required_answer_concepts: list[list[str]] = Field(default_factory=list)
    required_citation_files: list[str] = Field(default_factory=list)
    forbidden_citation_files: list[str] = Field(default_factory=list)
    max_tool_calls: int | None = Field(default=None, ge=0)
    tags: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_concept_groups(self) -> "EvalCase":
        if any(
            not group or any(not term.strip() for term in group)
            for group in self.required_answer_concepts
        ):
            raise ValueError("required_answer_concepts must contain non-empty term groups.")
        return self


class EvalMetrics(BaseModel):
    evidence_sufficient_match: bool
    answer_concepts_match: bool
    required_citations_match: bool
    forbidden_citations_absent: bool
    tool_call_limit_match: bool


class EvalCaseResult(BaseModel):
    id: str
    question: str
    passed: bool
    answer: str = ""
    evidence_sufficient: bool | None = None
    citation_files: list[str] = Field(default_factory=list)
    missing_concepts: list[list[str]] = Field(default_factory=list)
    missing_citation_files: list[str] = Field(default_factory=list)
    forbidden_citation_files_found: list[str] = Field(default_factory=list)
    metrics: EvalMetrics
    latency_ms: float = Field(ge=0)
    requests: int = Field(default=0, ge=0)
    tool_calls: int = Field(default=0, ge=0)
    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    repair_attempts: int = Field(default=0, ge=0)
    error: str | None = None


class EvalSummary(BaseModel):
    total_cases: int = Field(ge=0)
    passed_cases: int = Field(ge=0)
    failed_cases: int = Field(ge=0)
    pass_rate: float = Field(ge=0, le=1)
    execution_success_rate: float = Field(ge=0, le=1)
    evidence_sufficient_accuracy: float = Field(ge=0, le=1)
    answer_concept_accuracy: float = Field(ge=0, le=1)
    required_citation_accuracy: float = Field(ge=0, le=1)
    forbidden_citation_accuracy: float = Field(ge=0, le=1)
    tool_call_limit_accuracy: float = Field(ge=0, le=1)
    average_latency_ms: float = Field(ge=0)
    total_requests: int = Field(ge=0)
    total_tool_calls: int = Field(ge=0)
    total_input_tokens: int = Field(ge=0)
    total_output_tokens: int = Field(ge=0)
    total_repairs: int = Field(ge=0)


class EvalReport(BaseModel):
    eval_run_id: str
    created_at: datetime
    summary: EvalSummary
    failed_case_ids: list[str]
    results: list[EvalCaseResult]

    @classmethod
    def create(
        cls,
        *,
        results: list[EvalCaseResult],
        eval_run_id: str | None = None,
    ) -> "EvalReport":
        total_cases = len(results)
        passed_cases = sum(result.passed for result in results)
        failed_cases = total_cases - passed_cases
        average_latency_ms = (
            sum(result.latency_ms for result in results) / total_cases if total_cases else 0.0
        )
        metric_denominator = total_cases or 1
        now = datetime.now(UTC)
        return cls(
            eval_run_id=eval_run_id or now.strftime("eval_%Y%m%dT%H%M%SZ"),
            created_at=now,
            summary=EvalSummary(
                total_cases=total_cases,
                passed_cases=passed_cases,
                failed_cases=failed_cases,
                pass_rate=passed_cases / total_cases if total_cases else 0.0,
                execution_success_rate=(
                    sum(result.error is None for result in results) / metric_denominator
                    if total_cases
                    else 0.0
                ),
                evidence_sufficient_accuracy=(
                    sum(result.metrics.evidence_sufficient_match for result in results)
                    / metric_denominator
                    if total_cases
                    else 0.0
                ),
                answer_concept_accuracy=(
                    sum(result.metrics.answer_concepts_match for result in results)
                    / metric_denominator
                    if total_cases
                    else 0.0
                ),
                required_citation_accuracy=(
                    sum(result.metrics.required_citations_match for result in results)
                    / metric_denominator
                    if total_cases
                    else 0.0
                ),
                forbidden_citation_accuracy=(
                    sum(result.metrics.forbidden_citations_absent for result in results)
                    / metric_denominator
                    if total_cases
                    else 0.0
                ),
                tool_call_limit_accuracy=(
                    sum(result.metrics.tool_call_limit_match for result in results)
                    / metric_denominator
                    if total_cases
                    else 0.0
                ),
                average_latency_ms=round(average_latency_ms, 2),
                total_requests=sum(result.requests for result in results),
                total_tool_calls=sum(result.tool_calls for result in results),
                total_input_tokens=sum(result.input_tokens for result in results),
                total_output_tokens=sum(result.output_tokens for result in results),
                total_repairs=sum(result.repair_attempts for result in results),
            ),
            failed_case_ids=[result.id for result in results if not result.passed],
            results=results,
        )
