"""Smoke tests: settings, graph compilation and startup helpers, all without API keys."""

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langgraph.checkpoint.memory import InMemorySaver
from pydantic import ValidationError

from app.config import Settings
from app.graph.builder import build_graph

ALL_ENV_KEYS = (
    "GROQ_API_KEY",
    "DATABASE_URL",
    "TAVILY_API_KEY",
    "AVIATION_STACK_API_KEY",
    "AVIATIONSTACK_API_KEY",
    "WEATHER_API_KEY",
)


@pytest.fixture
def clean_env(monkeypatch):
    for key in ALL_ENV_KEYS:
        monkeypatch.delenv(key, raising=False)
    return monkeypatch


def test_settings_require_groq_key(clean_env):
    with pytest.raises(ValidationError, match="groq_api_key"):
        Settings(_env_file=None)


def test_settings_optional_keys_and_defaults(clean_env):
    clean_env.setenv("GROQ_API_KEY", "test-key")
    settings = Settings(_env_file=None)
    assert settings.agent_model == "openai/gpt-oss-120b"
    assert settings.guardrail_model == "openai/gpt-oss-20b"
    assert settings.postgres_url is None
    assert settings.weather_api_key is None
    assert "test-key" not in repr(settings)  # SecretStr keeps keys out of logs


def test_aviationstack_key_accepts_both_names(clean_env):
    clean_env.setenv("GROQ_API_KEY", "test-key")
    clean_env.setenv("AVIATIONSTACK_API_KEY", "abc")
    assert Settings(_env_file=None).aviation_stack_api_key.get_secret_value() == "abc"


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("postgresql://u:p@h/db", "postgresql://u:p@h/db?sslmode=require"),
        ("postgresql://u:p@h/db?a=1", "postgresql://u:p@h/db?a=1&sslmode=require"),
        ("postgresql://u:p@h/db?sslmode=disable", "postgresql://u:p@h/db?sslmode=disable"),
    ],
)
def test_postgres_url_adds_sslmode(clean_env, url, expected):
    clean_env.setenv("GROQ_API_KEY", "test-key")
    clean_env.setenv("DATABASE_URL", url)
    assert Settings(_env_file=None).postgres_url == expected


def test_graph_compiles_without_keys(clean_env):
    graph = build_graph(GenericFakeChatModel(messages=iter([])), {}, InMemorySaver())
    assert set(graph.get_graph().nodes) >= {
        "supervisor",
        "guardrail_blocked",
        "flight_agent",
        "hotel_agent",
        "weather_agent",
        "budget_agent",
        "itinerary_agent",
        "human_approval",
        "final_agent",
    }


def test_empty_values_count_as_missing(clean_env):
    clean_env.setenv("GROQ_API_KEY", "")
    with pytest.raises(ValidationError, match="groq_api_key"):
        Settings(_env_file=None)
    clean_env.setenv("GROQ_API_KEY", "test-key")
    clean_env.setenv("TAVILY_API_KEY", "")
    assert Settings(_env_file=None).tavily_api_key is None
