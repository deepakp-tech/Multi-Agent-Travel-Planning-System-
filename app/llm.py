"""Chat models, one per role, behind a shared rate-limit gate.

Groq's free tier allows 8,000 tokens/minute per model. Three things keep a run
inside that:
  * roles are spread over two models (each has its own limit) and every role has
    its own max_tokens and reasoning effort;
  * a global semaphore caps LLM calls in flight, so parallel agents don't burst;
  * 429s are retried by us, honouring retry-after, instead of by the Groq client
    (whose hidden retries showed up as ~60 s stalls). A wait longer than the
    configured maximum fails fast with LLMBusyError, which the API turns into a
    "busy, try again in a minute" response.

Models are created lazily so modules can be imported (e.g. by tests) without API keys.
"""

import asyncio
import logging
import random
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any, TypeVar

import groq
from langchain_core.language_models import BaseChatModel
from langchain_groq import ChatGroq
from pydantic import PrivateAttr

from app.config import Settings, get_settings
from app.observability import provider_error_code

logger = logging.getLogger(__name__)
T = TypeVar("T")


class LLMBusyError(Exception):
    """The provider kept rate-limiting us (429) beyond what we are willing to wait."""


class LLMRequestTooLargeError(Exception):
    """A single request exceeds the provider's per-request token limit (Groq 413)."""


def _retry_after_seconds(exc: groq.APIStatusError) -> float | None:
    headers = getattr(exc.response, "headers", None) or {}
    for name, scale in (("retry-after-ms", 0.001), ("retry-after", 1.0)):
        value = headers.get(name)
        if value is not None:
            try:
                return float(value) * scale
            except ValueError:
                continue
    return None


TOOL_USE_FAILED_RETRIES = 2
# Groq error codes for a malformed model output (random; a new attempt usually works):
# tool_use_failed = broken tool-call JSON; json_validate_failed = strict structured output
# that does not match the schema (seen Step 10: an ItineraryPlan slot outside its enum).
MALFORMED_OUTPUT_CODES = ("tool_use_failed", "json_validate_failed")


class RateLimitGate:
    """Global concurrency cap plus retry-after-aware retries for every LLM call.

    Retries are bounded by waiting time, not just by count: many short retry-afters
    (common when parallel agents share one model's per-minute budget) are fine, but
    one long retry-after, or too much waiting in total, fails fast with LLMBusyError.
    """

    def __init__(
        self,
        concurrency: int,
        max_retries: int,
        max_wait_seconds: float,
        max_total_wait_seconds: float = 45.0,
    ):
        self.semaphore = asyncio.Semaphore(concurrency)
        self.max_retries = max_retries
        self.max_wait_seconds = max_wait_seconds
        self.max_total_wait_seconds = max_total_wait_seconds

    async def run(self, call: Callable[[], Awaitable[T]], model: str) -> T:
        attempt, waited, tool_use_retries = 0, 0.0, 0
        while True:
            reason = "Rate limited"
            async with self.semaphore:  # released while we sleep below
                try:
                    return await call()
                except groq.RateLimitError as exc:
                    wait = _retry_after_seconds(exc)
                except (groq.APIConnectionError, groq.InternalServerError) as exc:
                    # Network drops, timeouts and 5xx are transient. ChatGroq's own
                    # retries are off (max_retries=0), so they are retried here, with
                    # backoff and the same limits as 429s (found live in Step 7b).
                    reason, wait = f"Transient {type(exc).__name__}", None
                except groq.BadRequestError as exc:
                    # gpt-oss sometimes emits a malformed tool call (seen: broken JSON in a
                    # long AgentResult facts list); Groq rejects it with 400
                    # tool_use_failed. It is random, so a few immediate retries. Measured
                    # Dec 2026: one retry was not enough under load (Step 7b).
                    code = provider_error_code(exc)
                    if (
                        code not in MALFORMED_OUTPUT_CODES
                        or tool_use_retries >= TOOL_USE_FAILED_RETRIES
                    ):
                        raise
                    tool_use_retries += 1
                    logger.warning(
                        "%s on %s: retry %d/%d",
                        code,
                        model,
                        tool_use_retries,
                        TOOL_USE_FAILED_RETRIES,
                    )
                    continue
                except groq.APIStatusError as exc:
                    if exc.status_code == 413:
                        raise LLMRequestTooLargeError(model) from exc
                    raise
            if wait is None:
                wait = 2.0 * 2**attempt + random.uniform(0, 1)  # no header: exp. backoff
            if (
                attempt >= self.max_retries
                or wait > self.max_wait_seconds
                or waited + wait > self.max_total_wait_seconds
            ):
                logger.warning(
                    "%s on %s: giving up (attempt %d, retry-after %.1fs, waited %.1fs)",
                    reason,
                    model,
                    attempt + 1,
                    wait,
                    waited,
                )
                raise LLMBusyError(model)
            attempt += 1
            waited += wait
            logger.warning("%s on %s: retry %d in %.1fs", reason, model, attempt, wait)
            await asyncio.sleep(wait)


class GatedChatGroq(ChatGroq):
    """ChatGroq whose every request goes through a RateLimitGate.

    _agenerate is the single path that ainvoke, with_structured_output and
    create_agent's tool-calling loop all go through, so wrapping it covers them all.
    """

    _gate: RateLimitGate | None = PrivateAttr(default=None)

    def with_gate(self, gate: RateLimitGate) -> "GatedChatGroq":
        self._gate = gate
        return self

    async def _agenerate(self, messages, stop=None, run_manager=None, **kwargs: Any):
        parent = super()._agenerate
        if self._gate is None:
            return await parent(messages, stop=stop, run_manager=run_manager, **kwargs)
        return await self._gate.run(
            lambda: parent(messages, stop=stop, run_manager=run_manager, **kwargs),
            self.model_name,
        )


@dataclass(frozen=True)
class RoleConfig:
    max_tokens: int  # output cap; includes gpt-oss reasoning tokens
    reasoning_effort: str


# max_tokens is a throughput setting on Groq, not just a cost cap: a request is admitted
# by reserving prompt + max_tokens against the tokens-per-minute budget (the unused part
# is refunded afterwards), so oversized caps cause 429s when agents run in parallel.
# Caps are measured peak output (incl. reasoning) plus headroom.
ROLES = {
    "guardrail": RoleConfig(max_tokens=250, reasoning_effort="low"),  # peak ~115
    "supervisor": RoleConfig(max_tokens=1000, reasoning_effort="medium"),  # peak ~560
    "clarifier": RoleConfig(max_tokens=1600, reasoning_effort="low"),  # up to 6 questions
    "specialist": RoleConfig(max_tokens=900, reasoning_effort="low"),  # peak ~550
    "writer": RoleConfig(max_tokens=1200, reasoning_effort="low"),  # budget, peak ~660
    # structured ItineraryPlan (~120 tokens of JSON per day, plus reasoning). Its own role
    # so the budget call doesn't reserve this much TPM too (Step 10, measured live).
    "itinerary": RoleConfig(max_tokens=3000, reasoning_effort="low"),
}


@dataclass(frozen=True)
class Models:
    guardrail: BaseChatModel  # small, fast classifier
    supervisor: BaseChatModel  # intake extraction + task planning + revisions
    specialist: BaseChatModel  # flight / hotel / weather tool-calling agents, review
    writer: BaseChatModel  # budget
    itinerary: BaseChatModel  # structured itinerary (same model, larger output cap)
    experiences: BaseChatModel  # experiences agent (a different TPM bucket than specialist)
    clarifier: BaseChatModel  # clarifying questions

    @classmethod
    def single(cls, llm: BaseChatModel) -> "Models":
        """Use one model for every role (tests)."""
        return cls(
            guardrail=llm,
            supervisor=llm,
            specialist=llm,
            writer=llm,
            itinerary=llm,
            experiences=llm,
            clarifier=llm,
        )


def _model(name: str, role: str, settings: Settings, gate: RateLimitGate) -> GatedChatGroq:
    cfg = ROLES[role]
    return GatedChatGroq(
        model=name,
        api_key=settings.groq_api_key,
        max_tokens=cfg.max_tokens,
        reasoning_effort=cfg.reasoning_effort,
        max_retries=0,  # 429s are retried by RateLimitGate, which honours retry-after
    ).with_gate(gate)


def get_models(settings: Settings | None = None) -> Models:
    """Build the role models and their shared gate. Call once, at startup."""
    settings = settings or get_settings()
    gate = RateLimitGate(
        settings.llm_concurrency,
        settings.llm_max_retries,
        settings.llm_max_retry_wait_seconds,
        settings.llm_max_total_wait_seconds,
    )
    return Models(
        guardrail=_model(settings.guardrail_model, "guardrail", settings, gate),
        supervisor=_model(settings.agent_model, "supervisor", settings, gate),
        specialist=_model(settings.specialist_model, "specialist", settings, gate),
        writer=_model(settings.agent_model, "writer", settings, gate),
        itinerary=_model(settings.agent_model, "itinerary", settings, gate),
        experiences=_model(settings.experiences_model, "specialist", settings, gate),
        clarifier=_model(settings.agent_model, "clarifier", settings, gate),
    )
