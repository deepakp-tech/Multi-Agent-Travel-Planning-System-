"""Application settings, loaded from environment variables and .env.

GROQ_API_KEY is required: the app refuses to start without it. Tool keys are
optional; an agent whose key is missing runs without its tools. Keys are
SecretStr so they never appear in reprs, logs or tracebacks.
"""

import os
from functools import lru_cache
from pathlib import Path

import certifi
from pydantic import AliasChoices, Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
        env_ignore_empty=True,  # treat `KEY=` in .env as unset
    )

    groq_api_key: SecretStr
    agent_model: str = "openai/gpt-oss-120b"
    guardrail_model: str = "openai/gpt-oss-20b"

    database_url: SecretStr | None = None

    tavily_api_key: SecretStr | None = None
    aviation_stack_api_key: SecretStr | None = Field(
        default=None,
        validation_alias=AliasChoices("AVIATION_STACK_API_KEY", "AVIATIONSTACK_API_KEY"),
    )
    weather_api_key: SecretStr | None = None

    @property
    def postgres_url(self) -> str | None:
        """DATABASE_URL with sslmode=require appended if no sslmode is given."""
        if self.database_url is None:
            return None
        url = self.database_url.get_secret_value().strip()
        if not url:
            return None
        if "sslmode=" not in url:
            url += ("&" if "?" in url else "?") + "sslmode=require"
        return url


@lru_cache
def get_settings() -> Settings:
    """Load settings once. Raises pydantic.ValidationError if a required key is missing."""
    return Settings()


def configure_ssl() -> None:
    """Use certifi's CA bundle (avoids SSL errors with some Python/Conda installs on macOS)."""
    os.environ.setdefault("SSL_CERT_FILE", certifi.where())
    os.environ.setdefault("REQUESTS_CA_BUNDLE", certifi.where())
