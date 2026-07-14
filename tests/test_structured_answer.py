from pathlib import Path

import pytest
from pydantic import ValidationError

from agentic_rag_deepseek.agent.models import (
    Citation,
    SearchAnswer,
    StructuredOutputError,
    parse_search_answer,
)
from agentic_rag_deepseek.agent.verification import (
    CitationVerificationError,
    verify_citation,
    verify_search_answer,
)
from agentic_rag_deepseek.tools import filesystem


def write_file(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def test_parse_search_answer_returns_model() -> None:
    result = parse_search_answer('{"answer":"ok","citations":[],"evidence_sufficient":false}')
    assert result.answer == "ok"


def test_parse_search_answer_rejects_invalid_json() -> None:
    with pytest.raises(StructuredOutputError, match="Invalid structured answer"):
        parse_search_answer("{invalid")


def test_citation_rejects_reversed_range() -> None:
    with pytest.raises(ValidationError, match="line_end must be greater"):
        Citation(file="a.md", line_start=2, line_end=1, quote="x")


def test_sufficient_answer_requires_citation() -> None:
    with pytest.raises(ValidationError, match="At least one citation"):
        SearchAnswer(answer="x", citations=[], evidence_sufficient=True)


def test_verify_citation_accepts_exact_text(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    write_file(tmp_path / "notes.md", "first\nsecond\nthird")
    monkeypatch.setattr(filesystem, "NOTES_DIR", tmp_path.resolve())
    verify_citation(
        Citation(
            file="notes.md",
            line_start=2,
            line_end=3,
            quote="second\nthird",
        )
    )


def test_verify_citation_rejects_wrong_quote(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    write_file(tmp_path / "notes.md", "actual")
    monkeypatch.setattr(filesystem, "NOTES_DIR", tmp_path.resolve())
    with pytest.raises(CitationVerificationError, match="does not match source text"):
        verify_citation(Citation(file="notes.md", line_start=1, line_end=1, quote="invented"))


def test_verify_search_answer_checks_all_citations(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    write_file(tmp_path / "a.md", "alpha")
    write_file(tmp_path / "b.md", "beta")
    monkeypatch.setattr(filesystem, "NOTES_DIR", tmp_path.resolve())
    verify_search_answer(
        SearchAnswer(
            answer="both",
            evidence_sufficient=True,
            citations=[
                Citation(file="a.md", line_start=1, line_end=1, quote="alpha"),
                Citation(file="b.md", line_start=1, line_end=1, quote="beta"),
            ],
        )
    )
