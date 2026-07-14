from agentic_rag_deepseek.agent import VerifiedAgentRunResult
from agentic_rag_deepseek.evaluation.models import (
    EvalCase,
    EvalCaseResult,
    EvalMetrics,
)


def score_case(
    case: EvalCase,
    result: VerifiedAgentRunResult,
    *,
    latency_ms: float,
) -> EvalCaseResult:
    """Score one verified answer using deterministic expectations."""

    normalized_answer = result.answer.casefold()
    citation_files = sorted({citation.file for citation in result.citations})
    citation_file_set = set(citation_files)

    missing_concepts = [
        group
        for group in case.required_answer_concepts
        if not any(term.casefold() in normalized_answer for term in group)
    ]
    missing_citation_files = sorted(set(case.required_citation_files) - citation_file_set)
    forbidden_found = sorted(set(case.forbidden_citation_files) & citation_file_set)

    metrics = EvalMetrics(
        evidence_sufficient_match=(
            result.output.evidence_sufficient == case.expected_evidence_sufficient
        ),
        answer_concepts_match=not missing_concepts,
        required_citations_match=not missing_citation_files,
        forbidden_citations_absent=not forbidden_found,
        tool_call_limit_match=(
            case.max_tool_calls is None or len(result.tool_trace) <= case.max_tool_calls
        ),
    )
    passed = all(metrics.model_dump().values())

    return EvalCaseResult(
        id=case.id,
        question=case.question,
        passed=passed,
        answer=result.answer,
        evidence_sufficient=result.output.evidence_sufficient,
        citation_files=citation_files,
        missing_concepts=missing_concepts,
        missing_citation_files=missing_citation_files,
        forbidden_citation_files_found=forbidden_found,
        metrics=metrics,
        latency_ms=round(latency_ms, 2),
        requests=result.requests,
        tool_calls=len(result.tool_trace),
        input_tokens=result.input_tokens,
        output_tokens=result.output_tokens,
        repair_attempts=result.repair_attempts,
    )
