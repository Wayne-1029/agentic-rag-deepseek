from collections.abc import Callable
from dataclasses import dataclass, field

from agentic_rag_deepseek.agent.finalizer import finalize_answer, repair_answer
from agentic_rag_deepseek.agent.loop import (
    AgentClientProtocol,
    ToolExecutor,
    ToolTrace,
    run_agent,
)
from agentic_rag_deepseek.agent.models import Citation, SearchAnswer
from agentic_rag_deepseek.agent.tool_registry import execute_tool
from agentic_rag_deepseek.agent.verification import (
    CitationVerificationError,
    verify_search_answer,
)
from agentic_rag_deepseek.config import settings
from agentic_rag_deepseek.llm import create_deepseek_client

AnswerVerifier = Callable[[SearchAnswer], None]


@dataclass
class VerifiedAgentRunResult:
    output: SearchAnswer
    tool_trace: list[ToolTrace] = field(default_factory=list)
    requests: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    repair_attempts: int = 0

    @property
    def answer(self) -> str:
        return self.output.answer

    @property
    def citations(self) -> list[Citation]:
        return self.output.citations


def run_verified_agent(
    question: str,
    *,
    client: AgentClientProtocol | None = None,
    max_steps: int | None = None,
    verbose: bool = True,
    tool_executor: ToolExecutor = execute_tool,
    answer_verifier: AnswerVerifier = verify_search_answer,
    repair_attempts: int | None = None,
) -> VerifiedAgentRunResult:
    """Run search, JSON finalization, exact citation verification, and bounded repair."""

    if repair_attempts is not None and repair_attempts < 0:
        raise ValueError("repair_attempts must be at least 0.")

    active_client = client or create_deepseek_client()
    max_repairs = settings.citation_repair_attempts if repair_attempts is None else repair_attempts

    search_result = run_agent(
        question,
        client=active_client,
        max_steps=max_steps,
        verbose=verbose,
        tool_executor=tool_executor,
    )

    if verbose:
        print("\n=== Finalization ===")

    finalization = finalize_answer(
        client=active_client,
        messages=search_result.messages,
    )
    current_output = finalization.output
    finalizer_requests = 1
    finalizer_input_tokens = finalization.input_tokens
    finalizer_output_tokens = finalization.output_tokens
    repairs_used = 0

    while True:
        try:
            answer_verifier(current_output)
            break
        except CitationVerificationError as exc:
            if repairs_used >= max_repairs:
                raise

            repairs_used += 1
            if verbose:
                print(f"引用验证失败，执行第 {repairs_used} 次受限修复。")

            repaired = repair_answer(
                client=active_client,
                messages=search_result.messages,
                invalid_output=current_output,
                verification_error=str(exc),
            )
            current_output = repaired.output
            finalizer_requests += 1
            finalizer_input_tokens += repaired.input_tokens
            finalizer_output_tokens += repaired.output_tokens

    if verbose:
        print("结构化答案与引用验证通过。")

    return VerifiedAgentRunResult(
        output=current_output,
        tool_trace=search_result.tool_trace,
        requests=search_result.requests + finalizer_requests,
        input_tokens=search_result.input_tokens + finalizer_input_tokens,
        output_tokens=search_result.output_tokens + finalizer_output_tokens,
        repair_attempts=repairs_used,
    )
