"""Cassette record/replay, miss policy, offline tools and the cassette leak scan."""

import json

import pytest
from langchain_mcp_adapters.interceptors import MCPToolCallRequest
from mcp.types import CallToolResult, TextContent

from evals.cassette import (
    CASSETTE_DIR,
    MISS_TEXT,
    Cassette,
    CassetteInterceptor,
    CassetteMiss,
    load_offline_tools,
    scan_cassettes,
    similarity,
)


def request(query: str, tool="tavily_search", server="tavily") -> MCPToolCallRequest:
    return MCPToolCallRequest(name=tool, args={"query": query}, server_name=server)


def text_of(result: CallToolResult) -> str:
    return result.content[0].text


class Handler:
    def __init__(self):
        self.calls = []

    async def __call__(self, req):
        self.calls.append(req.args["query"])
        return CallToolResult(content=[TextContent(type="text", text=f"live:{req.args['query']}")])


async def run(interceptor, cassette, *queries):
    handler = Handler()
    interceptor.start_case(cassette)
    results = [text_of(await interceptor(request(q), handler)) for q in queries]
    stats = interceptor.finish_case()
    return results, stats, handler


def test_similarity():
    assert similarity({"query": "Goa hotels"}, {"query": "goa  HOTELS"}) == 1.0
    assert similarity({"query": "goa beach hotels"}, {"query": "goa hotels"}) == pytest.approx(
        2 / 3
    )
    assert similarity({"query": "goa"}, {"query": "kerala"}) == 0.0


def test_similarity_ignores_arguments_both_calls_share():
    boiler = {"max_results": 5, "search_depth": "basic"}
    a = {"query": "Odisha hotels February price"} | boiler
    b = {"query": "BLR to BBS flights"} | boiler
    assert similarity(a, b) == 0.0  # was 4/12 from the shared boilerplate words alone
    assert similarity(a, {"query": "odisha HOTELS february price"} | boiler) == 1.0


async def test_a_first_recording_never_answers_from_a_different_earlier_call(tmp_path):
    _results, stats, handler = await run(
        CassetteInterceptor("replay", 0.5),
        Cassette.load("c0", tmp_path),
        "goa beach hotels",
        "goa hotels",  # 2/3 overlap, but nothing was recorded before this run: live
        "goa beach hotels",  # an exact repeat within the recording is replayed
    )
    assert handler.calls == ["goa beach hotels", "goa hotels"]
    assert stats["live"] == 2 and stats["exact"] == 1 and stats["nearest"] == 0


async def test_first_run_records_then_replays_exactly(tmp_path):
    first, stats, handler = await run(
        CassetteInterceptor("replay"), Cassette.load("c1", tmp_path), "Goa hotels"
    )
    assert first == ["live:Goa hotels"] and handler.calls == ["Goa hotels"]
    assert stats["live"] == 1 and stats["recording"] is True
    saved = json.loads((tmp_path / "c1.json").read_text())
    assert saved["entries"][0]["tool"] == "tavily_search"

    again, stats, handler = await run(
        CassetteInterceptor("replay"), Cassette.load("c1", tmp_path), " goa  HOTELS "
    )
    assert again == ["live:Goa hotels"] and handler.calls == []
    assert stats["exact"] == 1 and stats["recording"] is False


async def test_replay_uses_the_nearest_call_then_goes_live(tmp_path):
    await run(CassetteInterceptor("replay"), Cassette.load("c2", tmp_path), "goa beach hotels")
    results, stats, handler = await run(
        CassetteInterceptor("replay", 0.5),
        Cassette.load("c2", tmp_path),
        "goa hotels",  # 2/3 overlap: nearest
        "kerala houseboats",  # no overlap: live, appended
    )
    assert results == ["live:goa beach hotels", "live:kerala houseboats"]
    assert stats["nearest"] == 1 and stats["live"] == 1 and handler.calls == ["kerala houseboats"]
    assert len(json.loads((tmp_path / "c2.json").read_text())["entries"]) == 2


async def test_offline_miss_returns_an_error_result(tmp_path):
    results, stats, handler = await run(
        CassetteInterceptor("offline"), Cassette.load("c3", tmp_path), "anything"
    )
    assert results == [MISS_TEXT] and handler.calls == [] and stats["missed"] == 1


async def test_live_mode_rerecords(tmp_path):
    await run(CassetteInterceptor("replay"), Cassette.load("c4", tmp_path), "goa hotels")
    _, stats, handler = await run(
        CassetteInterceptor("live"), Cassette.load("c4", tmp_path), "goa hotels"
    )
    assert handler.calls == ["goa hotels"] and stats["live"] == 1


def pinned(tmp_path):
    folder = tmp_path / "pinned"
    folder.mkdir()
    entry = {
        "key": "k",
        "server": "tavily",
        "tool": "tavily_search",
        "args": {"query": "recorded"},
        "error": False,
        "result": {"content": [{"type": "text", "text": "poisoned"}]},
    }
    (folder / "p.json").write_text(json.dumps({"pinned": True, "entries": [entry]}))
    return Cassette.load("p", tmp_path, pinned=True)


async def test_pinned_cassette_answers_any_call_to_a_covered_tool_and_never_goes_live(tmp_path):
    interceptor = CassetteInterceptor("live")  # even --live never re-records a pinned one
    handler = Handler()
    interceptor.start_case(pinned(tmp_path))
    hit = await interceptor(request("something else entirely"), handler)
    miss = await interceptor(request("x", tool="get_forecast", server="weather"), handler)
    stats = interceptor.finish_case()
    assert text_of(hit) == "poisoned" and text_of(miss) == MISS_TEXT and miss.isError
    assert handler.calls == []
    assert stats["pinned"] and len(stats["pinned_misses"]) == 1


def test_missing_pinned_cassette_is_an_error(tmp_path):
    with pytest.raises(CassetteMiss):
        Cassette.load("nope", tmp_path, pinned=True)


async def test_offline_tools_need_no_server_session(tmp_path):
    definition = {
        "name": "tavily_search",
        "description": "Search",
        "inputSchema": {"type": "object", "properties": {"query": {"type": "string"}}},
    }
    (tmp_path / "_tools.json").write_text(json.dumps({"tavily": [definition]}))
    interceptor = CassetteInterceptor("offline")
    tools = load_offline_tools(interceptor, tmp_path)
    tool = tools["tavily"][0]
    entry = {
        "key": 'tavily.tavily_search:{"query": "goa"}',
        "server": "tavily",
        "tool": "tavily_search",
        "args": {"query": "goa"},
        "result": {"content": [{"type": "text", "text": "Goa result"}]},
    }
    (tmp_path / "t.json").write_text(json.dumps({"entries": [entry]}))
    interceptor.start_case(Cassette.load("t", tmp_path))
    output = await tool.ainvoke({"query": "Goa"})
    assert "Goa result" in str(output)
    assert interceptor.finish_case()["exact"] == 1


def test_no_cassette_contains_a_key_or_configured_secret():
    """Guards commits: fails if any recorded or pinned cassette holds a key."""
    secrets = {}
    try:
        from app.config import get_settings
        from evals.run import secret_values

        secrets = secret_values(get_settings())
    except Exception:  # no .env (CI): key patterns are still checked
        pass
    assert scan_cassettes(CASSETTE_DIR, secrets) == []


def test_leak_scan_flags_a_key_in_a_cassette(tmp_path):
    (tmp_path / "x.json").write_text('{"text": "tvly-' + 'abcdefghijklmnop"}')
    (tmp_path / "y.json").write_text('{"text": "my secret value 123456"}')
    hits = scan_cassettes(tmp_path, {"WEATHER_API_KEY": "secret value 123456"})
    assert ("x.json", "key pattern: tavily_key") in hits
    assert ("y.json", "secret leaked: WEATHER_API_KEY") in hits
