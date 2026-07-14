import json
from pathlib import Path

import pytest

from agentic_rag_deepseek.agent import Citation, SearchAnswer, VerifiedAgentRunResult
from agentic_rag_deepseek.evaluation import (
    EvalCase,
    load_dataset,
    run_evaluation,
    score_case,
)


def make_result(
    *,
    answer: str,
    files: list[str],
    evidence_sufficient: bool = True,
    tool_calls: int = 2,
) -> VerifiedAgentRunResult:
    citations = [Citation(file=file, line_start=1, line_end=1, quote="evidence") for file in files]
    return VerifiedAgentRunResult(
        output=SearchAnswer(
            answer=answer,
            citations=citations,
            evidence_sufficient=evidence_sufficient,
        ),
        tool_trace=[object() for _ in range(tool_calls)],  # type: ignore[list-item]
        requests=3,
        input_tokens=100,
        output_tokens=20,
        repair_attempts=0,
    )


def test_score_case_passes_when_all_expectations_match() -> None:
    case = EvalCase(
        id="deploy-time",
        question="为什么部署在 03:47？",
        expected_evidence_sufficient=True,
        required_answer_concepts=[["03:47"], ["ETL"], ["缓冲", "buffer"]],
        required_citation_files=["07-data-pipeline-docs.md"],
        max_tool_calls=3,
    )
    result = make_result(
        answer="03:47 UTC 为 ETL 留出缓冲。",
        files=["07-data-pipeline-docs.md"],
        tool_calls=2,
    )

    scored = score_case(case, result, latency_ms=120.5)

    assert scored.passed is True
    assert scored.metrics.evidence_sufficient_match is True
    assert scored.metrics.answer_concepts_match is True
    assert scored.metrics.required_citations_match is True
    assert scored.metrics.forbidden_citations_absent is True
    assert scored.metrics.tool_call_limit_match is True


def test_score_case_fails_when_required_concept_is_missing() -> None:
    case = EvalCase(
        id="refund",
        question="退款规则？",
        expected_evidence_sufficient=True,
        required_answer_concepts=[["50"], ["support", "客服"]],
        required_citation_files=["02-billing-runbook.md"],
    )
    result = make_result(
        answer="退款需要审核。",
        files=["02-billing-runbook.md"],
    )

    scored = score_case(case, result, latency_ms=10)

    assert scored.passed is False
    assert scored.metrics.answer_concepts_match is False
    assert scored.missing_concepts == [["50"], ["support", "客服"]]


def test_score_case_supports_insufficient_evidence_cases() -> None:
    case = EvalCase(
        id="unknown",
        question="公司的宠物政策是什么？",
        expected_evidence_sufficient=False,
        required_answer_concepts=[["不足", "没有找到", "无法确认"]],
    )
    result = make_result(
        answer="知识库证据不足，无法确认。",
        files=[],
        evidence_sufficient=False,
        tool_calls=1,
    )

    scored = score_case(case, result, latency_ms=20)

    assert scored.passed is True
    assert scored.metrics.evidence_sufficient_match is True


def test_load_dataset_reads_jsonl_and_reports_line_errors(tmp_path: Path) -> None:
    dataset = tmp_path / "dataset.jsonl"
    dataset.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "id": "one",
                        "question": "q",
                        "expected_evidence_sufficient": False,
                    }
                ),
                "{invalid",
            ]
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="line 2"):
        load_dataset(dataset)


def test_run_evaluation_aggregates_results() -> None:
    cases = [
        EvalCase(
            id="pass",
            question="known",
            expected_evidence_sufficient=True,
            required_answer_concepts=[["known"]],
            required_citation_files=["a.md"],
        ),
        EvalCase(
            id="fail",
            question="unknown",
            expected_evidence_sufficient=False,
            required_answer_concepts=[["不足"]],
        ),
    ]

    def runner(question: str) -> VerifiedAgentRunResult:
        if question == "known":
            return make_result(answer="known", files=["a.md"])
        return make_result(answer="错误回答", files=["a.md"], evidence_sufficient=True)

    report = run_evaluation(cases, runner=runner)

    assert report.summary.total_cases == 2
    assert report.summary.passed_cases == 1
    assert report.summary.failed_cases == 1
    assert report.summary.pass_rate == 0.5
    assert report.summary.total_requests == 6
    assert report.summary.total_input_tokens == 200
    assert report.summary.total_output_tokens == 40
    assert report.failed_case_ids == ["fail"]
