from pydantic import BaseModel, Field, ValidationError, model_validator


class StructuredOutputError(ValueError):
    """Raised when model output cannot be parsed as SearchAnswer."""


class Citation(BaseModel):
    """One verifiable source supporting the final answer."""

    file: str = Field(min_length=1)
    line_start: int = Field(ge=1)
    line_end: int = Field(ge=1)
    quote: str = Field(min_length=1)

    @model_validator(mode="after")
    def validate_line_range(self) -> "Citation":
        if self.line_end < self.line_start:
            raise ValueError("line_end must be greater than or equal to line_start.")
        return self


class SearchAnswer(BaseModel):
    """Structured user-facing answer with evidence status and citations."""

    answer: str = Field(min_length=1)
    citations: list[Citation] = Field(default_factory=list)
    evidence_sufficient: bool

    @model_validator(mode="after")
    def validate_evidence_and_citations(self) -> "SearchAnswer":
        if self.evidence_sufficient and not self.citations:
            raise ValueError("At least one citation is required when evidence_sufficient is true.")
        return self


def parse_search_answer(content: str) -> SearchAnswer:
    """Parse JSON text and validate the structured answer schema."""

    if not content.strip():
        raise StructuredOutputError("Invalid structured answer: model returned empty content.")

    try:
        return SearchAnswer.model_validate_json(content)
    except ValidationError as exc:
        raise StructuredOutputError(f"Invalid structured answer: {exc}") from exc
