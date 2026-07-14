import argparse
from pathlib import Path

from agentic_rag_deepseek.evaluation import load_dataset, run_evaluation, save_report

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the Agentic RAG offline evaluation set.")
    parser.add_argument(
        "--dataset",
        type=Path,
        default=PROJECT_ROOT / "evals" / "dataset.jsonl",
        help="Path to a UTF-8 JSONL evaluation dataset.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "evals" / "results",
        help="Directory for timestamped JSON reports.",
    )
    parser.add_argument("--max-cases", type=int, default=None)
    parser.add_argument("--fail-under", type=float, default=0.0)
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Validate and count cases without calling DeepSeek.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    cases = load_dataset(args.dataset)
    if args.max_cases is not None:
        if args.max_cases < 1:
            raise ValueError("--max-cases must be at least 1")
        cases = cases[: args.max_cases]

    if args.validate_only:
        print(f"Dataset valid: {len(cases)} cases")
        return 0

    report = run_evaluation(cases)
    report_path = save_report(report, args.output_dir)
    summary = report.summary

    print("\nEVAL SUMMARY")
    print(f"Passed: {summary.passed_cases}/{summary.total_cases}")
    print(f"Pass rate: {summary.pass_rate:.1%}")
    print(f"Execution success: {summary.execution_success_rate:.1%}")
    print(f"Evidence accuracy: {summary.evidence_sufficient_accuracy:.1%}")
    print(f"Answer concept accuracy: {summary.answer_concept_accuracy:.1%}")
    print(f"Required citation accuracy: {summary.required_citation_accuracy:.1%}")
    print(f"Tool-call-limit accuracy: {summary.tool_call_limit_accuracy:.1%}")
    print(f"Average latency: {summary.average_latency_ms:.2f} ms")
    print(f"Requests: {summary.total_requests}")
    print(f"Tool calls: {summary.total_tool_calls}")
    print(f"Tokens: {summary.total_input_tokens} input + {summary.total_output_tokens} output")
    print(f"Repairs: {summary.total_repairs}")
    print(f"Saved report: {report_path}")

    if report.failed_case_ids:
        print(f"Failed cases: {', '.join(report.failed_case_ids)}")

    return 0 if summary.pass_rate >= args.fail_under else 1


if __name__ == "__main__":
    raise SystemExit(main())
