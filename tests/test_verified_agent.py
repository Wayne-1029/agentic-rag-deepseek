import json
from pathlib import Path

import pytest

from agentic_rag_deepseek.agent import (
    CitationVerificationError,
    StructuredOutputError,
    run_verified_agent,
)
from agentic_rag_deepseek.tools import filesystem
from tests.fakes import FakeClient, make_text_response, make_tool_response


def write_file(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def test_verified_agent_returns_valid_structured_answer(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    write_file(tmp_path / "notes.md", "ETL starts at 03:30.\nDeploy starts at 03:47.")
    monkeypatch.setattr(filesystem, "NOTES_DIR", tmp_path.resolve())
    final_json = json.dumps(
        {
            "answer": "部署时间避开 ETL。",
            "citations": [
                {
                    "file": "notes.md",
                    "line_start": 1,
                    "line_end": 2,
                    "quote": "ETL starts at 03:30.\nDeploy starts at 03:47.",
                }
            ],
            "evidence_sufficient": True,
        },
        ensure_ascii=False,
    )
    client = FakeClient(
        [
            make_tool_response(tool_name="grep", arguments_json='{"pattern":"03:47"}'),
            make_text_response("draft"),
            make_text_response(final_json, prompt_tokens=30, completion_tokens=10),
        ]
    )
    result = run_verified_agent(
        "why",
        client=client,
        max_steps=3,
        verbose=False,
        repair_attempts=1,
        tool_executor=lambda _name, _args: "notes.md:2: Deploy starts at 03:47.",
    )
    assert result.answer == "部署时间避开 ETL。"
    assert result.requests == 3
    assert result.input_tokens == 60
    assert result.output_tokens == 20
    assert result.repair_attempts == 0
    assert client.completions.calls[2]["response_format"] == {"type": "json_object"}
    assert "tools" not in client.completions.calls[2]


def test_verified_agent_repairs_bad_citation_once(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    write_file(tmp_path / "notes.md", "Deploy starts at 03:47.")
    monkeypatch.setattr(filesystem, "NOTES_DIR", tmp_path.resolve())
    bad_json = json.dumps(
        {
            "answer": "wrong citation first",
            "citations": [
                {
                    "file": "notes.md",
                    "line_start": 1,
                    "line_end": 1,
                    "quote": "Deploy starts at 04:00.",
                }
            ],
            "evidence_sufficient": True,
        }
    )
    fixed_json = json.dumps(
        {
            "answer": "部署在 03:47。",
            "citations": [
                {
                    "file": "notes.md",
                    "line_start": 1,
                    "line_end": 1,
                    "quote": "Deploy starts at 03:47.",
                }
            ],
            "evidence_sufficient": True,
        },
        ensure_ascii=False,
    )
    client = FakeClient(
        [
            make_text_response("draft"),
            make_text_response(bad_json),
            make_text_response(fixed_json),
        ]
    )
    result = run_verified_agent(
        "when",
        client=client,
        max_steps=2,
        verbose=False,
        repair_attempts=1,
    )
    assert result.answer == "部署在 03:47。"
    assert result.repair_attempts == 1
    assert result.requests == 3


def test_verified_agent_raises_after_repair_budget_exhausted(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    write_file(tmp_path / "notes.md", "actual")
    monkeypatch.setattr(filesystem, "NOTES_DIR", tmp_path.resolve())
    bad_json = json.dumps(
        {
            "answer": "bad",
            "citations": [
                {
                    "file": "notes.md",
                    "line_start": 1,
                    "line_end": 1,
                    "quote": "invented",
                }
            ],
            "evidence_sufficient": True,
        }
    )
    client = FakeClient([make_text_response("draft"), make_text_response(bad_json)])
    with pytest.raises(CitationVerificationError):
        run_verified_agent(
            "question",
            client=client,
            max_steps=2,
            verbose=False,
            repair_attempts=0,
        )


def test_verified_agent_rejects_invalid_finalizer_json() -> None:
    client = FakeClient([make_text_response("draft"), make_text_response("{invalid")])
    with pytest.raises(StructuredOutputError, match="Invalid structured answer"):
        run_verified_agent(
            "question",
            client=client,
            max_steps=2,
            verbose=False,
        )


def test_verified_agent_accepts_insufficient_evidence() -> None:
    final_json = json.dumps(
        {
            "answer": "知识库证据不足。",
            "citations": [],
            "evidence_sufficient": False,
        },
        ensure_ascii=False,
    )
    client = FakeClient([make_text_response("draft"), make_text_response(final_json)])
    result = run_verified_agent(
        "unknown",
        client=client,
        max_steps=2,
        verbose=False,
    )
    assert result.answer == "知识库证据不足。"
    assert result.citations == []
