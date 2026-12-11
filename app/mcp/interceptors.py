"""MCP tool-call interceptors.

ResultSizeCap trims every MCP tool result before the agent sees it, so a single
large response (a Tavily search with page content, a 100-row flight board) can't
push a prompt past Groq's per-request token limit. JSON results are compacted
first, keeping the useful fields (titles, URLs, snippets, figures); only what is
still too long is cut, with a marker saying so.
"""

import contextlib
import json
import logging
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
