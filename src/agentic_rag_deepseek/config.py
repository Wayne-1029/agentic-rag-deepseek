from pathlib import Path

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """Application settings loaded from environment variables or .env."""

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    knowledge_base_dir: Path = Field(
        default=Path("data/notes"),
        validation_alias="KNOWLEDGE_BASE_DIR",
    )
    deepseek_api_key: SecretStr | None = Field(
        default=None,
        validation_alias="DEEPSEEK_API_KEY",
    )
    deepseek_base_url: str = Field(
        default="https://api.deepseek.com",
        validation_alias="DEEPSEEK_BASE_URL",
    )
    deepseek_model: str = Field(
        default="deepseek-v4-flash",
        validation_alias="DEEPSEEK_MODEL",
    )
    agent_max_steps: int = Field(
        default=8,
        ge=1,
        le=50,
        validation_alias="AGENT_MAX_STEPS",
    )
    citation_repair_attempts: int = Field(
        default=1,
        ge=0,
        le=2,
        validation_alias="CITATION_REPAIR_ATTEMPTS",
    )

    @property
    def knowledge_base_path(self) -> Path:
        """Return the absolute configured knowledge-base path."""

        path = self.knowledge_base_dir
        if not path.is_absolute():
            path = PROJECT_ROOT / path
        return path.resolve()

    def require_deepseek_api_key(self) -> str:
        """Return the API key or raise a clear configuration error."""

        if self.deepseek_api_key is None:
            raise RuntimeError("DEEPSEEK_API_KEY is missing. Add it to the project .env file.")
        return self.deepseek_api_key.get_secret_value()


settings = Settings()
