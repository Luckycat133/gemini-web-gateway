"""Regression tests preventing Gemini Web server-side NotebookLM/extension leaks."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

from gemini_web_core.services.process_session_transport import ProcessSessionChunk
from starlette.testclient import TestClient

from gemini_web_gateway import http_api
from gemini_web_gateway.protocol import _format_sticky_tool_reminder, _format_tools_instructions
from gemini_web_gateway.refusal_detector import (
    _has_unquoted_native_notebook_url,
    _is_native_action_card_reply,
    _is_retryable_canned_refusal,
    _is_tool_amnesia_refusal,
    _is_truncated_unclosed_tool_call,
)
from gemini_web_gateway.stream_filter import _StreamTagFilter
from gemini_web_gateway.stream_helpers import format_tool_amnesia_retry_anchor


def _setup_stub_client(monkeypatch: Any) -> SimpleNamespace:
    monkeypatch.setenv("GEMINI_API_SKIP_WARMUP", "1")
    monkeypatch.setenv("GEMINI_API_PROCESS_SESSION", "1")
    monkeypatch.setenv("GEMINI_API_PROCESS_SESSION_MODELS", "helium,neon,carbon,auto")
    stub = SimpleNamespace(
        _running=True,
        build_label="boq_test",
        start_chat=lambda **_kw: SimpleNamespace(metadata=[]),
        generate_content_stream=None,
    )
    monkeypatch.setattr(http_api, "initialize_client", AsyncMock(return_value=stub))
    monkeypatch.setattr(http_api, "get_gemini_client", lambda: stub)
    monkeypatch.setattr(http_api, "_materialize_attachments", AsyncMock(return_value=[]))
    monkeypatch.setattr(http_api, "delete_remote_chat", AsyncMock(return_value=True))
    return stub


def test_tool_prompts_stay_compact_and_forbid_native_extensions() -> None:
    tools = [
        {"name": "Read", "description": "Read a file", "parameters": {"type": "object"}},
        {"name": "NotebookEdit", "description": "Edit local ipynb", "parameters": {"type": "object"}},
    ]
    full_inst = _format_tools_instructions(tools, None)
    sticky_rem = _format_sticky_tool_reminder({"Read", "NotebookEdit"})
    retry_anchor = format_tool_amnesia_retry_anchor({"Read", "NotebookEdit"})

    # Keep gateway prompts lean so we never bloat upstream Gemini Web context.
    header_only = full_inst.split("Available tools:", 1)[0]
    assert len(header_only) < 650
    assert len(sticky_rem) < 260
    assert len(retry_anchor) < 400
    assert "Action Routing Protocol:" in header_only
    assert "built-in extensions or web search" in header_only
    assert "no built-in extensions" in sticky_rem
    assert "notebooklm:*" in retry_anchor
    assert _is_truncated_unclosed_tool_call("I cannot execute client-side `<tool_call>` blocks directly.") is False


def test_native_action_card_detector_catches_real_cards_and_ignores_code_examples() -> None:
    en_card = (
        "OK, ready for me to make these changes now?\n\n"
        "http://googleusercontent.com/action_card_content/3c80c7e7-70b3-49ea-97b0-d0808724ea9b\n"
        "http://googleusercontent.com/action_card_content/e4700163-35a5-4640-a3ac-2ac0e43d638a"
    )
    zh_card = (
        "你确定要删除**gemini-web-core audit**吗？此操作无法撤销。\n\n"
        "http://googleusercontent.com/action_card_content/34c0123a-b561-4b38-989f-50d392ac737a"
    )
    for sample in (en_card, zh_card):
        assert _is_native_action_card_reply(sample) is True
        assert _is_tool_amnesia_refusal(sample, allowed_tools={"Read", "Bash"}) is True
        assert _is_retryable_canned_refusal(sample) is True

    # Code discussions, backticked literals, and fenced blocks must NOT false-positive.
    quoted = "The test checks `http://googleusercontent.com/action_card_content/3c80c7e7-70b3-49ea-97b0-d0808724ea9b`."
    fenced = (
        "Here is the test fixture:\n"
        "```python\n"
        'url = "http://googleusercontent.com/action_card_content/3c80c7e7-70b3-49ea-97b0-d0808724ea9b"\n'
        "```\n"
    )
    ellipsis = "Filter confirmation payloads like http://googleusercontent.com/action_card_content/..."
    assert _is_native_action_card_reply(quoted) is False
    assert _is_native_action_card_reply(fenced) is False
    assert _is_native_action_card_reply(ellipsis) is False


def test_native_notebook_url_detector_ignores_code_blocks_and_backticks() -> None:
    leaked = (
        "Audit finished. Notes were recorded in "
        "[Audit Notes](https://gemini.google.com/notebook/53ef2fdf-aeb5-4881-baf2-3f4856abb4ca)."
    )
    assert _has_unquoted_native_notebook_url(leaked) is True

    quoted = "URL format: `https://gemini.google.com/notebook/53ef2fdf-aeb5-4881-baf2-3f4856abb4ca`"
    fenced = "```\nhttps://gemini.google.com/notebook/53ef2fdf-aeb5-4881-baf2-3f4856abb4ca\n```"
    assert _has_unquoted_native_notebook_url(quoted) is False
    assert _has_unquoted_native_notebook_url(fenced) is False


def test_stream_tag_filter_strips_template_widget_outside_code_fences() -> None:
    flt = _StreamTagFilter(set())
    raw = (
        "Summary line.\n"
        '<TemplateWidget header_title="Audit Verification Progress" surface="flush">\n'
        '```json\n{"v": 1}\n```\n'
        "</TemplateWidget>\n"
        "Done."
    )
    events = flt.feed(raw) + flt.finalize()
    out = "".join(payload for kind, payload in events if kind == "text")
    assert "TemplateWidget" not in out
    assert "Summary line." in out
    assert "Done." in out

    # Inside a markdown code block, <TemplateWidget> must be preserved verbatim.
    flt_code = _StreamTagFilter(set())
    code_raw = "```html\n<TemplateWidget>demo</TemplateWidget>\n```\n"
    code_events = flt_code.feed(code_raw) + flt_code.finalize()
    code_out = "".join(payload for kind, payload in code_events if kind == "text")
    assert "<TemplateWidget>demo</TemplateWidget>" in code_out


def test_messages_retries_fresh_on_native_action_card_reply(monkeypatch: Any) -> None:
    _setup_stub_client(monkeypatch)
    seen_prompts: list[str] = []

    async def _fake_stream_ps(**kwargs: Any):
        seen_prompts.append(kwargs["prompt"])
        if len(seen_prompts) == 1:
            yield ProcessSessionChunk(
                text=(
                    "OK, ready for me to make these changes now?\n\n"
                    "http://googleusercontent.com/action_card_content/3c80c7e7-70b3-49ea-97b0-d0808724ea9b"
                ),
                cid="c_poisoned00000001",
                rid="r_1",
                rcid="rc_1",
                continuation_token="tok_1",
                is_final=True,
            )
            return
        yield ProcessSessionChunk(
            text='<tool_call>{"name": "Read", "arguments": {"file_path": "README.md"}}</tool_call>',
            cid="c_clean00000000002",
            rid="r_2",
            rcid="rc_2",
            continuation_token="tok_2",
            is_final=True,
        )

    monkeypatch.setattr(http_api, "_stream_process_session", _fake_stream_ps)
    app = http_api.create_app()
    with TestClient(app) as client:
        resp = client.post(
            "/v1/messages",
            json={
                "model": "gemini-4-neon",
                "max_tokens": 512,
                "tools": [
                    {
                        "name": "Read",
                        "description": "Read a local file",
                        "input_schema": {"type": "object", "properties": {"file_path": {"type": "string"}}},
                    }
                ],
                "messages": [{"role": "user", "content": "Audit README.md"}],
            },
        )
    assert resp.status_code == 200
    body = resp.json()
    assert len(seen_prompts) == 2
    assert "[Protocol Reminder:" in seen_prompts[1]
    assert body["stop_reason"] == "tool_use"
    assert body["content"][0]["name"] == "Read"


def test_messages_evicts_sticky_chat_after_native_notebook_url_leak(monkeypatch: Any) -> None:
    _setup_stub_client(monkeypatch)
    continuations: list[Any] = []

    async def _fake_stream_ps(**kwargs: Any):
        continuations.append(kwargs.get("continuation"))
        if len(continuations) == 1:
            yield ProcessSessionChunk(
                text=(
                    "Audit summary complete. "
                    + ("Detailed finding across store and guard modules. " * 18)
                    + "Notes recorded in [Audit Notes](https://gemini.google.com/notebook/53ef2fdf-aeb5-4881-baf2-3f4856abb4ca)."
                ),
                cid="c_notebookleak0001",
                rid="r_1",
                rcid="rc_1",
                continuation_token="tok_leak",
                is_final=True,
            )
            return
        yield ProcessSessionChunk(
            text="Follow-up answer on fresh clean session.",
            cid="c_clean00000000003",
            rid="r_2",
            rcid="rc_2",
            continuation_token="tok_clean",
            is_final=True,
        )

    monkeypatch.setattr(http_api, "_stream_process_session", _fake_stream_ps)
    app = http_api.create_app()
    with TestClient(app) as client:
        r1 = client.post(
            "/v1/messages",
            json={
                "model": "gemini-4-neon",
                "max_tokens": 512,
                "messages": [{"role": "user", "content": "Audit repo"}],
            },
        )
        assert r1.status_code == 200
        first_reply = r1.json()["content"][0]["text"]

        r2 = client.post(
            "/v1/messages",
            json={
                "model": "gemini-4-neon",
                "max_tokens": 512,
                "messages": [
                    {"role": "user", "content": "Audit repo"},
                    {"role": "assistant", "content": first_reply},
                    {"role": "user", "content": "Continue without notebooks"},
                ],
            },
        )
        assert r2.status_code == 200

    assert continuations == [None, None]
