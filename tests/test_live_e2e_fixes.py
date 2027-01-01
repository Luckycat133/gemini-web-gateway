"""Regression tests for the 4 live multi-surface E2E gateway bugs."""

from __future__ import annotations

from typing import Any

import pytest
from starlette.testclient import TestClient

from gemini_web_gateway import http_api
from gemini_web_gateway.refusal_detector import _detect_tool_amnesia_match, _is_tool_amnesia_refusal
from gemini_web_gateway.stream_filter import _StreamTagFilter


def _collect_text(flt: _StreamTagFilter, chunks: list[str]) -> str:
    events: list[tuple[str, Any]] = []
    for chunk in chunks:
        events.extend(flt.feed(chunk))
    events.extend(flt.finalize())
    return "".join(str(payload) for kind, payload in events if kind == "text")


def _install_fake_exec_stream(monkeypatch: pytest.MonkeyPatch, captured: list[dict[str, Any]]) -> None:
    async def _fake_execute_gemini_stream(**kwargs: Any):
        captured.append(kwargs)

        async def _gen():
            yield (
                "done",
                {
                    "chat_id": "c_test_req",
                    "text": "ok",
                    "thinking": "",
                    "tool_calls": [],
                    "emitted_blocks": [{"type": "text", "text": "ok"}],
                    "images": [],
                },
            )

        return False, "c_test_req", 0, _gen()

    monkeypatch.setenv("GEMINI_API_SKIP_WARMUP", "1")
    monkeypatch.setattr(http_api, "_execute_gemini_stream", _fake_execute_gemini_stream)


@pytest.mark.parametrize(
    ("tool_choice", "expected_required"),
    [
        ({"type": "any"}, True),
        ({"type": "tool", "name": "get_weather"}, True),
        ({"type": "auto"}, False),
        (None, False),
    ],
)
def test_routes_anthropic_forwards_require_tool_call(
    monkeypatch: pytest.MonkeyPatch,
    tool_choice: dict[str, Any] | None,
    expected_required: bool,
) -> None:
    captured: list[dict[str, Any]] = []
    _install_fake_exec_stream(monkeypatch, captured)
    body: dict[str, Any] = {
        "model": "gemini-4-neon",
        "max_tokens": 256,
        "tools": [
            {
                "name": "get_weather",
                "description": "Fetch current weather",
                "input_schema": {"type": "object", "properties": {"city": {"type": "string"}}},
            }
        ],
        "messages": [{"role": "user", "content": "Weather in Tokyo?"}],
    }
    if tool_choice is not None:
        body["tool_choice"] = tool_choice

    with TestClient(http_api.create_app()) as tc:
        resp = tc.post("/v1/messages", json=body)
    assert resp.status_code == 200
    assert len(captured) == 1
    assert captured[0]["require_tool_call"] is expected_required


@pytest.mark.parametrize(
    ("tool_choice", "expected_required"),
    [
        ("required", True),
        ({"type": "function", "function": {"name": "get_weather"}}, True),
        ("auto", False),
        (None, False),
    ],
)
def test_routes_openai_forwards_require_tool_call(
    monkeypatch: pytest.MonkeyPatch,
    tool_choice: Any,
    expected_required: bool,
) -> None:
    captured: list[dict[str, Any]] = []
    _install_fake_exec_stream(monkeypatch, captured)
    body: dict[str, Any] = {
        "model": "gemini-4-neon",
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Fetch current weather",
                    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
                },
            }
        ],
        "messages": [{"role": "user", "content": "Weather in Tokyo?"}],
    }
    if tool_choice is not None:
        body["tool_choice"] = tool_choice

    with TestClient(http_api.create_app()) as tc:
        resp = tc.post("/v1/chat/completions", json=body)
    assert resp.status_code == 200
    assert len(captured) == 1
    assert captured[0]["require_tool_call"] is expected_required


def test_declared_tool_amnesia_catches_client_side_named_tool_and_ignores_quotes() -> None:
    live_reply = "Note that I cannot execute the client-side `get_stock_price` tool directly here."
    match = _detect_tool_amnesia_match(live_reply, allowed_tools={"get_stock_price"})
    assert match is not None
    assert _is_tool_amnesia_refusal(live_reply, allowed_tools={"get_stock_price"}) is True

    # Quoted / reviewed snippets and fenced code blocks must NOT false-positive.
    quoted = 'The log contained "Note that I cannot execute the client-side get_stock_price tool directly here."'
    fenced = "```text\nNote that I cannot execute the client-side `get_stock_price` tool directly here.\n```"
    assert _is_tool_amnesia_refusal(quoted, allowed_tools={"get_stock_price"}) is False
    assert _is_tool_amnesia_refusal(fenced, allowed_tools={"get_stock_price"}) is False


def test_gemini_activity_off_native_leak_detected_only_with_tools_and_outside_quotes_or_fences() -> None:
    en_leak = (
        "I cannot check your calendar because Gemini Apps Activity is off. "
        "Please enable it at https://myactivity.google.com/product/gemini."
    )
    zh_leak = (
        "由于 Gemini 应用活动记录（Gemini Apps Activity）处于关闭状态，我无法访问您的日程。"
        "请前往 [活动页](https://myactivity.google.com/product/gemini) 开启。"
    )
    for sample in (en_leak, zh_leak):
        match = _detect_tool_amnesia_match(sample, allowed_tools={"calendar_list"})
        assert match is not None
        assert match[0] == "native_activity_leak"
        # Pure 1-on-1 chat (no tools) must NEVER trigger tool-amnesia retry.
        assert _detect_tool_amnesia_match(sample, allowed_tools=set()) is None
        assert _detect_tool_amnesia_match(sample, allowed_tools=None) is None

    # Code-fenced and inline-backticked mentions must be ignored even with tools enabled.
    fenced = (
        "```markdown\n"
        "Gemini Apps Activity is off: https://myactivity.google.com/product/gemini\n"
        "```"
    )
    backticked = "Gemini Apps Activity settings live at `https://myactivity.google.com/product/gemini`."
    assert _detect_tool_amnesia_match(fenced, allowed_tools={"calendar_list"}) is None
    assert _detect_tool_amnesia_match(backticked, allowed_tools={"calendar_list"}) is None


def test_stream_filter_strips_standalone_dead_guc_placeholder_urls_outside_fences() -> None:
    # Single chunk & mid-URL streaming chunk splits
    raw = "http://googleusercontent.com/card_content/0\nIn Tokyo, it is 20°C and sunny."
    for step in (len(raw), 5, 11):
        flt = _StreamTagFilter(set())
        chunks = [raw[i : i + step] for i in range(0, len(raw), step)]
        assert _collect_text(flt, chunks) == "In Tokyo, it is 20°C and sunny."

    # Also strips https + immersive_entry_chip while preserving surrounding paragraphs
    with_intro = (
        "Weather update:\n\n"
        "https://googleusercontent.com/immersive_entry_chip/12\n\n"
        "Clear skies tonight."
    )
    flt_intro = _StreamTagFilter({"get_weather"})
    chunks_intro = [with_intro[i : i + 9] for i in range(0, len(with_intro), 9)]
    assert _collect_text(flt_intro, chunks_intro) == "Weather update:\n\nClear skies tonight."

    # Preserves code-fenced placeholder URLs verbatim
    fenced = "```text\nhttp://googleusercontent.com/card_content/0\n```\n"
    flt_fenced = _StreamTagFilter(set())
    assert _collect_text(flt_fenced, [fenced[i : i + 7] for i in range(0, len(fenced), 7)]) == fenced

    # Preserves action_card_content/<uuid> verbatim (needed by refusal_detector)
    action_card = (
        "Are you sure?\n\n"
        "http://googleusercontent.com/action_card_content/3c80c7e7-70b3-49ea-97b0-d0808724ea9b"
    )
    flt_card = _StreamTagFilter({"Bash"})
    assert _collect_text(flt_card, [action_card[i : i + 13] for i in range(0, len(action_card), 13)]) == action_card
