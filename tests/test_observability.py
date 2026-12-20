"""The token estimate must count what is sent outside the messages (schemas, tools)."""

from langchain_core.messages import HumanMessage

from app.observability import _estimate_tokens


def test_estimate_counts_response_format_and_tools():
    messages = [HumanMessage(content="x" * 400)]
    bare = _estimate_tokens(messages, {})
    schema = {"type": "json_schema", "json_schema": {"schema": {"description": "y" * 800}}}
    assert bare == 100
    assert _estimate_tokens(messages, {"response_format": schema}) > bare + 200
    assert _estimate_tokens(messages, {"tools": [{"name": "t", "description": "z" * 800}]}) > 300
