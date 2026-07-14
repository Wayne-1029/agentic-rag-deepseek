from typing import Any

import pytest

from agentic_rag_deepseek.agent.loop import AgentStepLimitExceeded, run_agent
from tests.fakes import FakeClient, make_text_response, make_tool_response


def test_run_agent_executes_tool_and_returns_final_answer() -> None:
    client = FakeClient(
        [
            make_tool_response(
                tool_name="grep",
                arguments_json='{"pattern":"03:47 UTC"}',
            ),
            make_text_response("部署时间用于避开 ETL。"),
        ]
    )
    executed: list[tuple[str, str]] = []

    def fake_executor(name: str, arguments: str) -> str:
        executed.append((name, arguments))
        return "07-data-pipeline-docs.md:3: deploy starts at 03:47 UTC"

    result = run_agent(
        "为什么是 03:47？",
        client=client,
        max_steps=3,
        verbose=False,
        tool_executor=fake_executor,
    )

    assert result.answer == "部署时间用于避开 ETL。"
    assert result.requests == 2
    assert result.input_tokens == 30
    assert result.output_tokens == 10
    assert executed == [("grep", '{"pattern":"03:47 UTC"}')]
    assert result.messages[-2] == {
        "role": "tool",
        "tool_call_id": "call_1",
        "content": "07-data-pipeline-docs.md:3: deploy starts at 03:47 UTC",
    }


def test_run_agent_returns_direct_answer_without_tool() -> None:
    client = FakeClient([make_text_response("证据不足。")])

    def unexpected_executor(name: str, arguments: str) -> str:
        pytest.fail(f"Unexpected tool: {name}({arguments})")

    result = run_agent(
        "问题",
        client=client,
        max_steps=2,
        verbose=False,
        tool_executor=unexpected_executor,
    )
    assert result.answer == "证据不足。"
    assert result.tool_trace == []


def test_run_agent_rejects_invalid_inputs() -> None:
    client = FakeClient([])
    with pytest.raises(ValueError, match="Question must not be empty"):
        run_agent("   ", client=client, verbose=False)
    with pytest.raises(ValueError, match="max_steps must be at least 1"):
        run_agent("question", client=client, max_steps=0, verbose=False)


def test_run_agent_stops_at_step_limit() -> None:
    client = FakeClient(
        [
            make_tool_response(tool_name="grep", arguments_json='{"pattern":"a"}'),
            make_tool_response(
                tool_name="grep",
                arguments_json='{"pattern":"b"}',
                tool_call_id="call_2",
            ),
        ]
    )

    with pytest.raises(AgentStepLimitExceeded, match="within 2 steps"):
        run_agent(
            "keep searching",
            client=client,
            max_steps=2,
            verbose=False,
            tool_executor=lambda _name, _arguments: "No matches",
        )


def test_run_agent_rejects_empty_model_response() -> None:
    client = FakeClient([make_text_response(None)])
    with pytest.raises(RuntimeError, match="neither tool calls nor a final answer"):
        run_agent("question", client=client, max_steps=2, verbose=False)


def test_client_protocol_is_satisfied_by_fake_client() -> None:
    client: Any = FakeClient([make_text_response("ok")])
    assert client.chat.completions is client.completions
