"""MCP tool-call interceptors.

ToolResultCache (outermost) answers repeated identical tool calls from memory, which
saves the tiny aviationstack quota and Tavily calls across runs and revisions.
ResultSizeCap trims every MCP tool result before the agent sees it, so a single
large response (a Tavily search with page content, a 100-row flight board) can't
push a prompt past Groq's per-request token limit. JSON results are compacted
first, keeping the useful fields (titles, URLs, snippets, figures); only what is
still too long is cut, with a marker saying so.
"""

import contextlib
import json
import logging
import time
from collections import OrderedDict
from collections.abc import Awaitable, Callable
from typing import Any

from langchain_mcp_adapters.interceptors import MCPToolCallRequest, MCPToolCallResult
from mcp.types import CallToolResult, TextContent

logger = logging.getLogger(__name__)

# Fields that cost tokens without helping an agent answer.
DROP_KEYS = frozenset(
    {
        "raw_content",
        "images",
        "favicon",
        "response_time",
        "request_id",
        "follow_up_questions",
        "auto_parameters",
        "usage",
        "score",
    }
)
MAX_LIST_ITEMS = 5
MAX_STRING_CHARS = 400


def compact(value: Any) -> Any:
    """Drop empty/unhelpful fields, keep the first few list items, shorten long strings."""
    if isinstance(value, dict):
        out = {}
        for key, item in value.items():
            if key in DROP_KEYS:
                continue
            item = compact(item)
            if item not in (None, "", [], {}):
                out[key] = item
        return out
    if isinstance(value, list):
        return [compact(item) for item in value[:MAX_LIST_ITEMS]]
    if isinstance(value, str) and len(value) > MAX_STRING_CHARS:
        return value[:MAX_STRING_CHARS] + "…"
    return value


def cap_text(text: str, max_chars: int) -> str:
    """Compact JSON text (if it is JSON), then hard-cap the length."""
    with contextlib.suppress(ValueError, TypeError):  # not JSON: cap it as plain text
        text = json.dumps(compact(json.loads(text)), ensure_ascii=False, separators=(",", ":"))
    if len(text) <= max_chars:
        return text
    return text[:max_chars] + f" …[truncated {len(text) - max_chars} chars]"


class ResultSizeCap:
    """Interceptor: cap the text of every MCP tool result at `max_chars`."""

    def __init__(self, max_chars: int):
        self.max_chars = max_chars

    async def __call__(
        self,
        request: MCPToolCallRequest,
        handler: Callable[[MCPToolCallRequest], Awaitable[MCPToolCallResult]],
    ) -> MCPToolCallResult:
        result = await handler(request)
        if not isinstance(result, CallToolResult):
            return result
        before = after = 0
        content = []
        for block in result.content:
            if isinstance(block, TextContent):
                capped = cap_text(block.text, self.max_chars)
                before, after = before + len(block.text), after + len(capped)
                block = TextContent(type="text", text=capped)
            content.append(block)
        logger.info(
            "tool_result %s.%s chars=%d->%d", request.server_name, request.name, before, after
        )
        # structuredContent duplicates the text; drop it so nothing uncapped is kept.
        return result.model_copy(update={"content": content, "structuredContent": None})


def _normalise(value: Any) -> Any:
    """Args as a canonical value: strings trimmed, case-folded and single-spaced; None dropped."""
    if isinstance(value, dict):
        return {k: _normalise(v) for k, v in sorted(value.items()) if v is not None}
    if isinstance(value, list | tuple):
        return [_normalise(item) for item in value]
    if isinstance(value, str):
        return " ".join(value.split()).casefold()
    return value


def cache_key(request: MCPToolCallRequest) -> str:
    args = json.dumps(_normalise(request.args or {}), sort_keys=True, ensure_ascii=False)
    return f"{request.server_name}.{request.name}:{args}"


def _is_error(result: CallToolResult) -> bool:
    """MCP errors, and API errors returned as ordinary JSON text ({"error": ...})."""
    if result.isError:
        return True
    for block in result.content:
        if isinstance(block, TextContent):
            with contextlib.suppress(ValueError, TypeError):
                data = json.loads(block.text)
                if isinstance(data, dict) and (data.get("error") or data.get("ok") is False):
                    return True
    return False


class ToolResultCache:
    """Interceptor: in-memory TTL cache of successful tool results.

    Keyed by server + tool + normalised args, so "Goa" and " goa " share an entry and
    different args never collide. Errors (including a quota error) are never cached.
    Per process, bounded by `max_entries` (least recently used evicted first).
    """

    def __init__(self, ttl_seconds: float, max_entries: int = 256, clock=time.monotonic):
        self.ttl = ttl_seconds
        self.max_entries = max_entries
        self.clock = clock
        self._entries: OrderedDict[str, tuple[float, CallToolResult]] = OrderedDict()

    @property
    def enabled(self) -> bool:
        return self.ttl > 0

    async def __call__(
        self,
        request: MCPToolCallRequest,
        handler: Callable[[MCPToolCallRequest], Awaitable[MCPToolCallResult]],
    ) -> MCPToolCallResult:
        if not self.enabled:
            return await handler(request)
        key = cache_key(request)
        now = self.clock()
        entry = self._entries.get(key)
        if entry and now - entry[0] < self.ttl:
            self._entries.move_to_end(key)
            logger.info(
                "tool_cache hit %s.%s age=%.0fs", request.server_name, request.name, now - entry[0]
            )
            return entry[1].model_copy(deep=True)
        result = await handler(request)
        if isinstance(result, CallToolResult) and not _is_error(result):
            self._entries[key] = (now, result.model_copy(deep=True))
            self._entries.move_to_end(key)
            while len(self._entries) > self.max_entries:
                self._entries.popitem(last=False)
        return result
