from pathlib import Path

from agentic_rag_deepseek.config import settings

NOTES_DIR = settings.knowledge_base_path
READ_MAX_LINES = 200


def list_files(pattern: str = "*.md") -> list[str]:
    """List files matching a glob pattern inside the knowledge base."""

    _validate_notes_directory()

    try:
        candidates = NOTES_DIR.glob(pattern)
    except (NotImplementedError, ValueError) as exc:
        raise ValueError(f"Invalid glob pattern: {pattern!r}") from exc

    root = NOTES_DIR.resolve()
    matches: list[str] = []

    for candidate in candidates:
        resolved = candidate.resolve()
        if not resolved.is_file() or not resolved.is_relative_to(root):
            continue
        matches.append(resolved.relative_to(root).as_posix())

    return sorted(matches)


def read_file(path: str, offset: int = 1, limit: int = READ_MAX_LINES) -> str:
    """Read a bounded line range and return lines with human-friendly numbers."""

    _validate_read_arguments(path, offset, limit)
    _validate_notes_directory()
    target = resolve_safe_path(path)

    if not target.exists():
        raise FileNotFoundError(f"File not found: {path}")
    if not target.is_file():
        raise IsADirectoryError(f"Path is not a file: {path}")

    try:
        lines = target.read_text(encoding="utf-8").splitlines()
    except UnicodeDecodeError as exc:
        raise ValueError(f"File is not valid UTF-8 text: {path}") from exc

    start_index = offset - 1
    if start_index >= len(lines):
        raise ValueError(f"offset {offset} exceeds file length of {len(lines)} lines.")

    end_index = min(start_index + limit, len(lines))
    selected = lines[start_index:end_index]
    return "\n".join(
        f"{line_number}: {line}" for line_number, line in enumerate(selected, start=offset)
    )


def resolve_safe_path(path: str) -> Path:
    """Resolve a relative path and reject paths outside the knowledge base."""

    root = NOTES_DIR.resolve()
    target = (root / path).resolve()
    if not target.is_relative_to(root):
        raise ValueError(f"Path is outside the knowledge-base directory: {path!r}")
    return target


def _validate_notes_directory() -> None:
    if not NOTES_DIR.exists():
        raise FileNotFoundError(f"Knowledge base directory does not exist: {NOTES_DIR}")
    if not NOTES_DIR.is_dir():
        raise NotADirectoryError(f"Knowledge base path is not a directory: {NOTES_DIR}")


def _validate_read_arguments(path: str, offset: int, limit: int) -> None:
    if not path.strip():
        raise ValueError("File path must not be empty.")
    if offset < 1:
        raise ValueError("offset must be at least 1.")
    if limit < 1:
        raise ValueError("limit must be at least 1.")
    if limit > READ_MAX_LINES:
        raise ValueError(f"limit must not exceed {READ_MAX_LINES} lines.")
