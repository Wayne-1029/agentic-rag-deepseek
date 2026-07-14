from agentic_rag_deepseek.agent.models import Citation, SearchAnswer
from agentic_rag_deepseek.tools import read_file


class CitationVerificationError(ValueError):
    """Raised when a citation cannot be verified against its source."""


def verify_citation(citation: Citation) -> None:
    """Verify one exact quote against the cited line range."""

    line_count = citation.line_end - citation.line_start + 1

    try:
        numbered_source = read_file(
            citation.file,
            offset=citation.line_start,
            limit=line_count,
        )
    except (
        FileNotFoundError,
        IsADirectoryError,
        NotADirectoryError,
        UnicodeDecodeError,
        ValueError,
    ) as exc:
        raise CitationVerificationError(
            "Could not read citation source "
            f"{citation.file}:{citation.line_start}-{citation.line_end}: {exc}"
        ) from exc

    actual_quote = _remove_line_number_prefixes(numbered_source)
    if _normalize_quote(actual_quote) != _normalize_quote(citation.quote):
        raise CitationVerificationError(
            "Citation quote does not match source text at "
            f"{citation.file}:{citation.line_start}-{citation.line_end}.\n"
            f"Expected source:\n{actual_quote}\n"
            f"Model quote:\n{citation.quote}"
        )


def verify_search_answer(answer: SearchAnswer) -> None:
    """Verify every citation in a structured answer."""

    for citation in answer.citations:
        verify_citation(citation)


def _remove_line_number_prefixes(numbered_text: str) -> str:
    source_lines: list[str] = []
    for numbered_line in numbered_text.splitlines():
        _, separator, source_line = numbered_line.partition(": ")
        if not separator:
            raise CitationVerificationError(
                f"Unexpected numbered source-line format: {numbered_line!r}"
            )
        source_lines.append(source_line)
    return "\n".join(source_lines)


def _normalize_quote(text: str) -> str:
    return "\n".join(line.rstrip() for line in text.strip().splitlines())
