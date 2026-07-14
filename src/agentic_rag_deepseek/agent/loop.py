from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Protocol

from agentic_rag_deepseek.agent.tool_registry import TOOL_DEFINITIONS, execute_tool
from agentic_rag_deepseek.config import settings
from agentic_rag_deepseek.llm import create_deepseek_client

SYSTEM_PROMPT = """
你是一个面向内部工程知识库的检索助手。

所有事实性答案必须来自知识库工具返回的证据，不要依赖模型自身背景知识。
你可以使用 list_files、grep 和 read_file。

检索要求：
- 不清楚文件范围时先 list_files。
- 用 grep 根据时间、错误码、服务名、配置项或关键词查找候选行。
- grep 只用于定位；在回答关键结论前，应调用 read_file 阅读上下文。
- 文档引用其他文档时，继续追踪相关文档。
- 没有足够证据时明确说明证据不足。
- 搜索阶段可以生成中文草稿，但不要编造文件名或行号。

搜索停止规则：
- list_files 最多调用一次。
- 对同一个问题最多尝试 3 组不同的 grep 关键词。
- grep 没有返回候选文件时，不要盲目调用 read_file。
- 连续两次 grep 都没有相关结果时，停止搜索。
- 已使用 6 次工具仍没有直接证据时，结束搜索并明确说明证据不足。
- 不要仅因为文件名可能相关就反复读取整个文件。
""".strip()


class ChatCompletionsProtocol(Protocol):
    def create(self, **kwargs: Any) -> Any:
        """Create one chat completion."""


class ChatProtocol(Protocol):
    @property
    def completions(self) -> ChatCompletionsProtocol:
        """Return the completion interface."""
        ...


class AgentClientProtocol(Protocol):
    @property
    def chat(self) -> ChatProtocol:
        """Return the chat interface."""
        ...


ToolExecutor = Callable[[str, str], str]


class AgentStepLimitExceeded(RuntimeError):
    """Raised when the search loop exceeds its configured step limit."""


@dataclass
class ToolTrace:
    step: int
    tool_name: str
    arguments_json: str
    result_preview: str


@dataclass
class AgentRunResult:
    answer: str
    messages: list[Any] = field(default_factory=list, repr=False)
    tool_trace: list[ToolTrace] = field(default_factory=list)
    requests: int = 0
    input_tokens: int = 0
    output_tokens: int = 0


def run_agent(
    question: str,
    *,
    client: AgentClientProtocol | None = None,
    max_steps: int | None = None,
    verbose: bool = True,
    tool_executor: ToolExecutor = execute_tool,
) -> AgentRunResult:
    """Run the manual DeepSeek tool-calling search loop."""

    if not question.strip():
        raise ValueError("Question must not be empty.")
    if max_steps is not None and max_steps < 1:
        raise ValueError("max_steps must be at least 1.")

    active_client = client or create_deepseek_client()
    step_limit = settings.agent_max_steps if max_steps is None else max_steps

    messages: list[Any] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]
    traces: list[ToolTrace] = []
    total_input_tokens = 0
    total_output_tokens = 0

    for step in range(1, step_limit + 1):
        if verbose:
            print(f"\n=== Agent Step {step} ===")

        response = active_client.chat.completions.create(
            model=settings.deepseek_model,
            messages=messages,
            tools=TOOL_DEFINITIONS,
            stream=False,
            extra_body={"thinking": {"type": "disabled"}},
        )
        response_message = response.choices[0].message
        messages.append(response_message)
        total_input_tokens, total_output_tokens = _add_usage(
            response,
            total_input_tokens,
            total_output_tokens,
        )

        tool_calls = response_message.tool_calls
        if not tool_calls:
            final_answer = response_message.content
            if not final_answer:
                raise RuntimeError("The model returned neither tool calls nor a final answer.")
            if verbose:
                print("模型已生成搜索阶段草稿。")
            return AgentRunResult(
                answer=final_answer,
                messages=list(messages),
                tool_trace=traces,
                requests=step,
                input_tokens=total_input_tokens,
                output_tokens=total_output_tokens,
            )

        for tool_call in tool_calls:
            tool_name = tool_call.function.name
            arguments_json = tool_call.function.arguments
            if verbose:
                print(f"调用工具：{tool_name}")
                print(f"参数：{arguments_json}")

            tool_result = tool_executor(tool_name, arguments_json)
            preview = _preview_tool_result(tool_result)
            if verbose:
                print(f"结果预览：{preview}")

            traces.append(
                ToolTrace(
                    step=step,
                    tool_name=tool_name,
                    arguments_json=arguments_json,
                    result_preview=preview,
                )
            )
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": tool_result,
                }
            )

    raise AgentStepLimitExceeded(f"Agent did not finish within {step_limit} steps.")


def _add_usage(response: Any, input_tokens: int, output_tokens: int) -> tuple[int, int]:
    if response.usage is None:
        return input_tokens, output_tokens
    return (
        input_tokens + response.usage.prompt_tokens,
        output_tokens + response.usage.completion_tokens,
    )


def _preview_tool_result(result: str, max_characters: int = 300) -> str:
    compact = " ".join(result.split())
    if len(compact) <= max_characters:
        return compact
    return f"{compact[:max_characters]}..."
