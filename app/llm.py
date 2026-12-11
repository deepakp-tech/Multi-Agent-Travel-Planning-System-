"""Chat model factory.

Models are created lazily so modules can be imported (e.g. by tests) without API keys.
"""

from functools import lru_cache

from langchain_groq import ChatGroq

from app.config import get_settings


@lru_cache
def get_llm() -> ChatGroq:
    settings = get_settings()
    return ChatGroq(model=settings.agent_model, api_key=settings.groq_api_key)
