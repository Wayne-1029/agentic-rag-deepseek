import json
import time
from collections.abc import Callable, Iterable
from pathlib import Path

from pydantic import ValidationError

from agentic_rag_deepseek.agent import VerifiedAgentRunResult, run_verified_agent
from agentic_rag_deepseek.evaluation.models import (
    EvalCase,
    EvalCaseResult,
    EvalMetrics,
    EvalReport,
)
from agentic_rag_deepseek.evaluation.scoring import score_case

AgentRunner = Callable[[str], VerifiedAgentRunResult]


def load_dataset(path: Path) -> list[EvalCase]:
    """Load UTF-8 JSONL evaluation cases with line-aware errors."""

    if not path.exists():
        raise FileNotFoundError(f"Evaluation dataset not found: {path}")

    cases: list[EvalCase] = []
    for line_number, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        try:
            cases.append(EvalCase.model_validate_json(line))
        except ValidationError as exc:
            raise ValueError(f"Invalid evaluation case at line {line_number}: {exc}") from exc
    return cases


def run_evaluation(
    cases: Iterable[EvalCase],
    *,
    runner: AgentRunner | None = None,
) -> EvalReport:
    """Run cases sequentially and aggregate deterministic metrics."""

    active_runner = runner or _default_runner
    case_list = list(cases)
    results: list[EvalCaseResult] = []
    total_cases = len(case_list)

    for index, case in enumerate(case_list, start=1):
        print(
            f"\n[{index}/{total_cases}] Running {case.id}",
            flush=True,
        )
        print(
            f"Question: {case.question}",
            flush=True,
        )

        started = time.perf_counter()

        try:
            agent_result = active_runner(case.question)
            latency_ms = (time.perf_counter() - started) * 1000

            case_result = score_case(
                case,
                agent_result,
                latency_ms=latency_ms,
            )
        except Exception as exc:  # noqa: BLE001
            latency_ms = (time.perf_counter() - started) * 1000

            case_result = _error_result(
                case,
                exc,
                latency_ms=latency_ms,
            )

        results.append(case_result)

        status = "PASS" if case_result.passed else "FAIL"

        print(
            f"Result: {status} | "
            f"Latency: {case_result.latency_ms:.2f} ms",
            flush=True,
        )

        if case_result.error:
            print(
                f"Error: {case_result.error}",
                flush=True,
            )

    return EvalReport.create(results=results)


def save_report(report: EvalReport, output_dir: Path) -> Path:
    """Persist a timestamped JSON report and return its path."""

    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{report.eval_run_id}.json"
    output_path.write_text(
        json.dumps(report.model_dump(mode="json"), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return output_path


def _default_runner(question: str) -> VerifiedAgentRunResult:
    return run_verified_agent(question, verbose=False)


def _error_result(case: EvalCase, error: Exception, *, latency_ms: float) -> EvalCaseResult:
    return EvalCaseResult(
        id=case.id,
        question=case.question,
        passed=False,
        metrics=EvalMetrics(
            evidence_sufficient_match=False,
            answer_concepts_match=False,
            required_citations_match=False,
            forbidden_citations_absent=False,
            tool_call_limit_match=False,
        ),
        latency_ms=round(latency_ms, 2),
        error=f"{type(error).__name__}: {error}",
    )
