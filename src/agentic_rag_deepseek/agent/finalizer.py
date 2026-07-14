from dataclasses import dataclass
from typing import Any

from agentic_rag_deepseek.agent.loop import AgentClientProtocol
from agentic_rag_deepseek.agent.models import (
    SearchAnswer,
    StructuredOutputError,
    parse_search_answer,
)
from agentic_rag_deepseek.config import settings

FINALIZER_PROMPT = """
基于以上用户问题、工具结果和搜索阶段草稿，输出最终 JSON。
只输出合法 JSON 对象，不要输出 Markdown 代码块或其他文字。

JSON 格式：
{
  "answer": "给用户看的中文答案",
  "citations": [
    {
      "file": "相对于知识库根目录的文件路径",
      "line_start": 1,
      "line_end": 1,
      "quote": "指定连续行的完整原文，不包含行号前缀"
    }
  ],
  "evidence_sufficient": true
}

规则：
1. 所有事实性结论必须来自工具返回的知识库证据。
2. file、line_start、line_end、quote 必须对应。
3. quote 必须逐字复制指定连续行，不包含“12: ”等行号前缀。
4. 使用最小且足够的连续行范围。
5. 不得编造文件名、行号或原文。
6. 证据不足时 evidence_sufficient=false、citations=[]，并明确说明不足。
7. evidence_sufficient=true 时 citations 至少有一项。
""".strip()

REPAIR_PROMPT_TEMPLATE = """
上一版 JSON 已通过结构校验，但引用验证失败。

验证错误：
{verification_error}

上一版 JSON：
{invalid_json}

请仅修复引用相关字段，必要时把 evidence_sufficient 改为 false。
只输出完整合法 JSON，不要输出 Markdown 或解释。
quote 必须逐字复制此前工具结果中真实存在的连续原文，不包含行号前缀。
""".strip()


@dataclass
class FinalizationResult:
    output: SearchAnswer
    input_tokens: int = 0
    output_tokens: int = 0


def finalize_answer(
    *,
    client: AgentClientProtocol,
    messages: list[Any],
) -> FinalizationResult:
    """Generate the first structured answer."""

    return _request_structured_answer(
        client=client,
        messages=[*messages, {"role": "user", "content": FINALIZER_PROMPT}],
    )


def repair_answer(
    *,
    client: AgentClientProtocol,
    messages: list[Any],
    invalid_output: SearchAnswer,
    verification_error: str,
) -> FinalizationResult:
    """Ask the model to repair one invalid citation set."""

    prompt = REPAIR_PROMPT_TEMPLATE.format(
        verification_error=verification_error,
        invalid_json=invalid_output.model_dump_json(indent=2),
    )
    return _request_structured_answer(
        client=client,
        messages=[
            *messages,
            {"role": "user", "content": FINALIZER_PROMPT},
            {"role": "assistant", "content": invalid_output.model_dump_json()},
            {"role": "user", "content": prompt},
        ],
    )


def _request_structured_answer(
    *,
    client: AgentClientProtocol,
    messages: list[Any],
) -> FinalizationResult:
    response = client.chat.completions.create(
        model=settings.deepseek_model,
        messages=messages,
        response_format={"type": "json_object"},
        max_tokens=2000,
        stream=False,
        extra_body={"thinking": {"type": "disabled"}},
    )
    content = response.choices[0].message.content
    if content is None:
        raise StructuredOutputError("Invalid structured answer: finalizer returned empty content.")

    output = parse_search_answer(content)
    input_tokens = 0
    output_tokens = 0
    if response.usage is not None:
        input_tokens = response.usage.prompt_tokens
        output_tokens = response.usage.completion_tokens

    return FinalizationResult(
        output=output,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
    )
