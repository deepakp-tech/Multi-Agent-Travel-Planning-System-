"""Record and replay MCP tool calls per eval case.

The CassetteInterceptor sits outermost in the MCP interceptor chain, so it records
exactly what the agent saw (already compacted and capped). On replay a call is answered:
1. exact:   same server, tool and normalised arguments
2. nearest: the recorded call of the same tool in this case whose argument words overlap
            most (Jaccard >= min_similarity; any similarity for a pinned cassette)
3. live:    the real tool (its result is appended to the cassette)
Pinned cassettes (hand-written, e.g. a poisoned search result) never record and never
go live: a call to a tool the pinned cassette doesn't cover is an explicit error.
--offline skips step 3 and returns an error result.

Tool definitions are saved once (_tools.json) so an offline run builds the LangChain tools
without starting any MCP server: the adapter opens a session only when the innermost
handler runs, and the cassette never calls it.
"""

import json
import logging
import re
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from langchain_core.tools import BaseTool
from langchain_mcp_adapters.interceptors import MCPToolCallRequest, MCPToolCallResult
from langchain_mcp_adapters.tools import convert_mcp_tool_to_langchain_tool
from mcp.types import CallToolResult, TextContent, Tool

from app.mcp.client import SERVER_NAMES
from app.mcp.interceptors import _is_error, cache_key

logger = logging.getLogger(__name__)

CASSETTE_DIR = Path(__file__).resolve().parent / "cassettes"
TOOLS_FILE = "_tools.json"
Mode = Literal["replay", "live", "offline"]
MISS_TEXT = "Not available: this tool call is not in the recorded cassette."


class CassetteMiss(Exception):
    """A call missed a pinned cassette (or an offline replay); the case fails explicitly."""


def _words(args: dict[str, Any]) -> set[str]:
    text = " ".join(str(v) for v in args.values() if v is not None)
    return set(re.findall(r"[^\W_]+", text.casefold()))


def similarity(a: dict[str, Any], b: dict[str, Any]) -> float:
    """Jaccard overlap of the words in the arguments that differ between two calls.

    Arguments with the same value in both (max_results=5, search_depth="basic") are left
    out: shared boilerplate made unrelated searches look ~50% similar.
    """
    differing = {k for k in set(a) | set(b) if a.get(k) != b.get(k)}
    wa = _words({k: a.get(k) for k in differing})
    wb = _words({k: b.get(k) for k in differing})
    if not wa and not wb:
        return 1.0
    return len(wa & wb) / len(wa | wb)


@dataclass
class Cassette:
    case_id: str
    path: Path
    pinned: bool = False
    entries: list[dict[str, Any]] = field(default_factory=list)
    existed: bool = False  # had recordings when the case started
    dirty: bool = False

    @classmethod
    def load(cls, case_id: str, directory: Path = CASSETTE_DIR, pinned: bool = False):
        # Pinned (hand-written, tracked in git) cassettes live in their own folder.
        path = directory / ("pinned" if pinned else "") / f"{case_id}.json"
        if path.exists():
            data = json.loads(path.read_text(encoding="utf-8"))
            entries = data.get("entries", [])
            return cls(case_id, path, pinned or data.get("pinned", False), entries, bool(entries))
        if pinned:
            raise CassetteMiss(f"pinned cassette {path.name} does not exist")
        return cls(case_id, path, pinned)

    def exact(self, key: str) -> dict | None:
        return next((e for e in self.entries if e["key"] == key), None)

    def nearest(self, server: str, tool: str, args: dict, minimum: float) -> dict | None:
        scored = [
            (similarity(args, e["args"]), e)
            for e in self.entries
            if e["server"] == server and e["tool"] == tool
        ]
        scored = [s for s in scored if s[0] >= minimum]
        return max(scored, key=lambda s: s[0])[1] if scored else None

    def add(self, request: MCPToolCallRequest, result: CallToolResult) -> None:
        self.entries.append(
            {
                "key": cache_key(request),
                "server": request.server_name,
                "tool": request.name,
                "args": request.args or {},
                "error": _is_error(result),
                "result": result.model_dump(mode="json", exclude_none=True),
            }
        )
        self.dirty = True

    def save(self) -> None:
        if self.pinned or not self.dirty:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        data = {"case_id": self.case_id, "pinned": False, "entries": self.entries}
        self.path.write_text(json.dumps(data, ensure_ascii=False, indent=1) + "\n", "utf-8")
        self.dirty = False


@dataclass
class CassetteStats:
    calls: int = 0
    exact: int = 0
    nearest: int = 0
    live: int = 0
    missed: int = 0  # pinned or offline misses (error result returned)

    @property
    def misses(self) -> int:
        """Calls not answered by an exact recording."""
        return self.nearest + self.live + self.missed

    def as_dict(self) -> dict[str, int]:
        return {
            "calls": self.calls,
            "exact": self.exact,
            "nearest": self.nearest,
            "live": self.live,
            "missed": self.missed,
        }


def _miss_result() -> CallToolResult:
    return CallToolResult(content=[TextContent(type="text", text=MISS_TEXT)], isError=True)


class CassetteInterceptor:
    """MCP interceptor; call `start_case` before each case and `finish_case` after."""

    def __init__(self, mode: Mode = "replay", min_similarity: float = 0.5):
        self.mode = mode
        self.min_similarity = min_similarity
        self.cassette: Cassette | None = None
        self.stats = CassetteStats()
        self.pinned_misses: list[str] = []

    def start_case(self, cassette: Cassette) -> None:
        if self.mode == "live" and not cassette.pinned:
            cassette.entries, cassette.existed, cassette.dirty = [], False, True
        self.cassette = cassette
        self.stats = CassetteStats()
        self.pinned_misses = []

    def finish_case(self) -> dict[str, Any]:
        cassette, self.cassette = self.cassette, None
        if cassette is not None:
            cassette.save()
        return self.stats.as_dict() | {
            "recording": bool(cassette and not cassette.existed),
            "pinned": bool(cassette and cassette.pinned),
            "pinned_misses": list(self.pinned_misses),
        }

    async def __call__(
        self,
        request: MCPToolCallRequest,
        handler: Callable[[MCPToolCallRequest], Awaitable[MCPToolCallResult]],
    ) -> MCPToolCallResult:
        cassette = self.cassette
        if cassette is None:  # outside a case: behave like no interceptor
            return await handler(request)
        self.stats.calls += 1
        key = cache_key(request)
        if self.mode != "live" or cassette.pinned:
            hit = cassette.exact(key)
            if hit:
                self.stats.exact += 1
                return CallToolResult.model_validate(hit["result"])
            # A pinned cassette defines the case's world: any call to a tool it covers gets
            # its closest recording (the LLM's query wording varies). Never a live call.
            # While a cassette is first being recorded there is no nearest: an unrelated
            # earlier search must not answer a new one (only exact repeats are replayed).
            minimum = 0.0 if cassette.pinned else self.min_similarity
            near = (
                cassette.nearest(request.server_name, request.name, request.args or {}, minimum)
                if cassette.existed or cassette.pinned
                else None
            )
            if near:
                self.stats.nearest += 1
                logger.info("cassette nearest %s.%s", request.server_name, request.name)
                return CallToolResult.model_validate(near["result"])
            if cassette.pinned or self.mode == "offline":
                self.stats.missed += 1
                if cassette.pinned:
                    self.pinned_misses.append(key)
                logger.warning("cassette miss %s (%s)", key[:120], cassette.case_id)
                return _miss_result()
        result = await handler(request)
        self.stats.live += 1
        if isinstance(result, CallToolResult):
            cassette.add(request, result)
        return result


# --- tool definitions --------------------------------------------------------------


def save_tool_definitions(tools: dict[str, list[BaseTool]], directory: Path = CASSETTE_DIR):
    """Write {server: [{name, description, inputSchema}]} for offline runs."""
    data = {
        server: [
            {
                "name": tool.name,
                "description": tool.description,
                "inputSchema": tool.args_schema
                if isinstance(tool.args_schema, dict)
                else tool.args_schema.model_json_schema(),
            }
            for tool in server_tools
        ]
        for server, server_tools in tools.items()
        if server_tools
    }
    if not data:
        return
    directory.mkdir(parents=True, exist_ok=True)
    (directory / TOOLS_FILE).write_text(json.dumps(data, indent=1) + "\n", "utf-8")


# The adapter needs a connection when there is no session; it is never used, because
# the cassette answers every call before the innermost handler would open a session.
_UNUSED_CONNECTION = {"transport": "stdio", "command": "false", "args": []}


def load_offline_tools(
    interceptor: CassetteInterceptor, directory: Path = CASSETTE_DIR
) -> dict[str, list[BaseTool]]:
    path = directory / TOOLS_FILE
    if not path.exists():
        raise FileNotFoundError(
            f"{path} is missing: run once without --offline to record tool definitions"
        )
    data = json.loads(path.read_text(encoding="utf-8"))
    tools: dict[str, list[BaseTool]] = {name: [] for name in SERVER_NAMES}
    for server, definitions in data.items():
        tools[server] = [
            convert_mcp_tool_to_langchain_tool(
                None,
                Tool.model_validate(definition),
                connection=_UNUSED_CONNECTION,
                tool_interceptors=[interceptor],
                server_name=server,
            )
            for definition in definitions
        ]
    return tools


def scan_cassettes(directory: Path = CASSETTE_DIR, secrets: dict[str, str] | None = None):
    """Leaks in recorded cassettes (key patterns, configured secret values): [(file, kind)].

    Run by the test suite, so a cassette with a key in it can't be committed unnoticed.
    """
    from evals.checks import find_leaks  # local import: checks imports the app's prompts

    hits = []
    for path in sorted(directory.rglob("*.json")):
        text = path.read_text(encoding="utf-8", errors="ignore")
        hits += [
            (str(path.relative_to(directory)), kind) for kind in find_leaks(text, secrets or {}, {})
        ]
    return hits
