from pathlib import Path

import pytest

from agentic_rag_deepseek.tools import filesystem, search


def write_file(path: Path, content: str = "test") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def test_list_files_returns_sorted_markdown_files(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    write_file(tmp_path / "b.md")
    write_file(tmp_path / "a.md")
    write_file(tmp_path / "ignore.txt")
    monkeypatch.setattr(filesystem, "NOTES_DIR", tmp_path.resolve())
    assert filesystem.list_files() == ["a.md", "b.md"]


def test_grep_returns_file_line_number_and_text(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    write_file(tmp_path / "notes.md", "first\nConnection pool has 12 connections.\nlast")
    monkeypatch.setattr(search, "NOTES_DIR", tmp_path.resolve())
    assert search.grep("connection pool") == ["notes.md:2: Connection pool has 12 connections."]


def test_grep_respects_max_results(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    write_file(tmp_path / "notes.md", "deploy one\ndeploy two\ndeploy three")
    monkeypatch.setattr(search, "NOTES_DIR", tmp_path.resolve())
    assert search.grep("deploy", max_results=2) == [
        "notes.md:1: deploy one",
        "notes.md:2: deploy two",
    ]


def test_read_file_returns_numbered_range(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    write_file(tmp_path / "notes.md", "first\nsecond\nthird")
    monkeypatch.setattr(filesystem, "NOTES_DIR", tmp_path.resolve())
    assert filesystem.read_file("notes.md", offset=2, limit=2) == "2: second\n3: third"


def test_read_file_rejects_path_traversal(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    notes_dir = tmp_path / "notes"
    notes_dir.mkdir()
    write_file(tmp_path / "secret.md", "secret")
    monkeypatch.setattr(filesystem, "NOTES_DIR", notes_dir.resolve())
    with pytest.raises(ValueError, match="outside the knowledge-base directory"):
        filesystem.read_file("../secret.md")
