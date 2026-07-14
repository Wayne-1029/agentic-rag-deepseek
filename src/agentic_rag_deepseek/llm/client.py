from openai import OpenAI

from agentic_rag_deepseek.config import settings


def create_deepseek_client() -> OpenAI:
    """Create an OpenAI-compatible DeepSeek client."""

    return OpenAI(
        api_key=settings.require_deepseek_api_key(),
        base_url=settings.deepseek_base_url,
        timeout=60.0,
        max_retries=2,
    )
