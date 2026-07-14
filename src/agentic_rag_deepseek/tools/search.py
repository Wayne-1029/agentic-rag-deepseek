import re
from pathlib import Path

from agentic_rag_deepseek.config import settings

NOTES_DIR = settings.knowledge_base_path


def grep(pattern: str, max_results: int = 30) -> list[str]:
    """Search Markdown files line by line with a case-insensitive regex."""

    _validate_arguments(pattern, max_results)
    _validate_notes_directory()

    try:
        regex = re.compile(pattern, re.IGNORECASE)
    except re.error as exc:
        raise ValueError(f"Invalid regular expression: {pattern!r}") from exc

    root = NOTES_DIR.resolve()
    hits: list[str] = []

    for file_path in sorted(NOTES_DIR.rglob("*.md")):
        resolved = file_path.resolve()
        if not _is_safe_markdown_file(resolved, root):
            continue

        try:
            lines = resolved.read_text(encoding="utf-8").splitlines()
        except UnicodeDecodeError as exc:
            raise ValueError(f"File is not valid UTF-8 text: {resolved}") from exc

        relative_path = resolved.relative_to(root).as_posix()
        for line_number, line in enumerate(lines, start=1):
            if regex.search(line) is None:
                continue
            hits.append(f"{relative_path}:{line_number}: {line.strip()}")
            if len(hits) >= max_results:
                return hits

    return hits


def _validate_arguments(pattern: str, max_results: int) -> None:
    if not pattern.strip():
        raise ValueError("Search pattern must not be empty.")
    if max_results < 1:
        raise ValueError("max_results must be at least 1.")
    if max_results > 100:
        raise ValueError("max_results must not exceed 100.")


def _validate_notes_directory() -> None:
    if not NOTES_DIR.exists():
        raise FileNotFoundError(f"Knowledge base directory does not exist: {NOTES_DIR}")
    if not NOTES_DIR.is_dir():
        raise NotADirectoryError(f"Knowledge base path is not a directory: {NOTES_DIR}")


def _is_safe_markdown_file(file_path: Path, root: Path) -> bool:
    return (
        file_path.is_file() and file_path.is_relative_to(root) and file_path.suffix.lower() == ".md"
    )
