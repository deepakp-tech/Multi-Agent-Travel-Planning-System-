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

# Product branding, used by the API title, /health and docs.
APP_NAME = "Sahayatri"
APP_TAGLINE = "Your multi-agent travel companion"
SERVICE_ID = "sahayatri"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
        env_ignore_empty=True,  # treat `KEY=` in .env as unset
    )

    groq_api_key: SecretStr
    # Each Groq model has its own free-tier rate limit, so roles are spread across two.
    agent_model: str = "openai/gpt-oss-120b"  # supervisor, budget, itinerary, final
    specialist_model: str = "openai/gpt-oss-20b"  # flight/hotel/weather agents (and review)
    guardrail_model: str = "openai/gpt-oss-20b"
    # The experiences agent runs while the 120b model is otherwise idle (specialist phase),
    # which keeps the 20b model under its tokens-per-minute limit.
    experiences_model: str = "openai/gpt-oss-120b"

    # Rate-limit handling (see app/llm.py)
    llm_concurrency: int = Field(default=2, ge=1)  # LLM calls in flight, across all runs
    llm_max_retries: int = Field(default=5, ge=0)  # our retries on 429; Groq's own are off
    # One longer retry-after fails fast instead. 30 s, not 20: at the end of a full run
    # the 120b bucket often asks for 20-25 s (Step 10, measured live).
    llm_max_retry_wait_seconds: float = 30.0
    llm_max_total_wait_seconds: float = 45.0  # total 429 waiting per LLM call

    # Specialist agents
    specialist_timeout_seconds: float = 90.0
    specialist_recursion_limit: int = 12
    tool_result_max_chars: int = 2000  # per MCP tool result, after compaction
    tool_cache_ttl_seconds: float = Field(default=1800.0, ge=0)  # 0 disables the cache
    tool_cache_max_entries: int = Field(default=256, ge=1)

    # Clarifying questions (Step 7b): where users most likely live. Only a hint for
    # suggested destinations and budget currency; the request always wins.
    home_country: str = "India"

    # Review (Step 6) and human revisions (Step 7)
    review_llm_enabled: bool = True  # cheap LLM check after the deterministic checks
    max_review_rounds: int = Field(default=1, ge=0)  # re-dispatch rounds per pass
    max_revisions: int = Field(default=2, ge=0)  # human "request changes" loops

    database_url: SecretStr | None = None

    tavily_api_key: SecretStr | None = None
    aviation_stack_api_key: SecretStr | None = Field(
        default=None,
        validation_alias=AliasChoices("AVIATION_STACK_API_KEY", "AVIATIONSTACK_API_KEY"),
    )
    weather_api_key: SecretStr | None = None
    # Evaluation only (evals/): the Gemini judge. Not used by the app.
    google_api_key: SecretStr | None = None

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
