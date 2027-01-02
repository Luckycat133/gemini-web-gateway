"""Unit tests for the lightweight Gemini Web HTTP API with sticky sessions."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from starlette.testclient import TestClient

from gemini_web_gateway import http_api


from tests._http_api_helpers import _make_fake_client  # noqa: F401


@pytest.mark.parametrize("status", ["running", "finished", "skipped", "disabled"])
def test_health_reports_approval_watcher_lifecycle(monkeypatch, status):
    from gemini_auto_approver import __version__ as approver_version

    monkeypatch.setenv("GEMINI_API_SKIP_WARMUP", "1" if status == "skipped" else "0")
    monkeypatch.setenv("GEMINI_TASK_PREFER_CONVERSATION_ALLOW", "true")
    monkeypatch.setattr(http_api, "initialize_client", AsyncMock())
    monkeypatch.setattr(http_api, "cleanup_due_remote_chats", AsyncMock())
    monkeypatch.setattr(http_api, "_sweep_interval", lambda: 0)
    monkeypatch.setattr(http_api, "web_task_approvals_enabled", lambda: status != "disabled")

    async def watch():
        if status == "running":
            await asyncio.Event().wait()

    observer = AsyncMock(side_effect=watch)
    monkeypatch.setattr(http_api, "watch_web_task_approvals", observer)
    app = http_api.create_app()
    with TestClient(app) as tc:
        health = tc.get("/health").json()
        assert health["web_task_approvals_enabled"] == (status != "disabled")
        assert health["task_approval_watcher_running"] == (status == "running")
        assert health["task_prefer_conversation_allow"] is True
        assert health["mac_app_approver_version"] == approver_version
        assert observer.await_count == int(status in {"running", "finished"})
    assert app.state.approval_task is None


def test_stream_tag_filter_recovers_unclosed_tool_call_before_next_tool_call():
    """HAPI Turn 11: complete Bash <tool_call> missing </tool_call> before second <tool_call>."""
    tag_filter = http_api._StreamTagFilter({"Bash", "WebSearch"})
    raw = (
        '<tool_call> {"name": "Bash", "arguments": {"command": "echo ok", "description": "Check models"}} '
        '<tool_call> {"name": "WebSearch", "arguments": {"query": "site:docs.z.ai glm-5.4"}} </tool_call>'
    )
    events = tag_filter.feed(raw) + tag_filter.finalize()
    tool_events = [payload for kind, payload in events if kind == "tool_use"]
    text_events = [payload for kind, payload in events if kind == "text"]

    assert [t["name"] for t in tool_events] == ["Bash", "WebSearch"]
    assert tool_events[0]["input"] == {"command": "echo ok", "description": "Check models"}
    assert tool_events[1]["input"] == {"query": "site:docs.z.ai glm-5.4"}
    assert text_events == []


def test_stream_tag_filter_recovers_valid_second_tool_call_after_truncated_first():
    """HAPI Turns 1-10: truncated first <tool_call> spliced into valid second <tool_call>."""
    tag_filter = http_api._StreamTagFilter({"Bash", "WebSearch"})
    raw = (
        '<tool_call> {"name": "Bash", "arguments": {"command": "python3 - <<\'PY\'\\n(\'aihubmix\', \''
        '<tool_call> {"name": "WebSearch", "arguments": {"query": "site:docs.z.ai glm-5.4"}} </tool_call>'
    )
    events = tag_filter.feed(raw) + tag_filter.finalize()
    tool_events = [payload for kind, payload in events if kind == "tool_use"]
    text_events = [payload for kind, payload in events if kind == "text"]

    assert [t["name"] for t in tool_events] == ["WebSearch"]
    assert tool_events[0]["input"] == {"query": "site:docs.z.ai glm-5.4"}
    assert any("aihubmix" in str(t) for t in text_events)


def test_stream_tag_filter_recovers_unclosed_valid_tool_call_at_eof():
    tag_filter = http_api._StreamTagFilter({"Bash"})
    raw = '<tool_call> {"name": "Bash", "arguments": {"command": "ls -la"}}'
    events = tag_filter.feed(raw) + tag_filter.finalize()
    tool_events = [payload for kind, payload in events if kind == "tool_use"]

    assert [t["name"] for t in tool_events] == ["Bash"]
    assert tool_events[0]["input"] == {"command": "ls -la"}


def test_spill_large_prompt_to_file_preserves_user_goal_for_large_tool_results():
    """HAPI Symptom B: large [tool_result:...] spill must preserve the user goal instead of claiming it is at EOF."""
    messages = [
        http_api._parse_message({"role": "user", "content": "Update all crouter providers to latest"}),
        http_api._parse_message(
            {
                "role": "assistant",
                "content": [
                    {"type": "tool_use", "id": "tu_1", "name": "Read", "input": {"path": "providers/anthropic.sh"}}
                ],
            }
        ),
        http_api._parse_message(
            {
                "role": "user",
                "content": [{"type": "tool_result", "tool_use_id": "tu_1", "content": "#!/bin/bash\n" + ("x" * 20000)}],
            }
        ),
    ]
    latest_text = http_api._extract_latest_user_text(messages)
    latest_goal = http_api._extract_latest_user_goal(messages)
    assert latest_text.startswith("[tool_result:tu_1]")
    assert latest_goal == "Update all crouter providers to latest"

    large_prompt = http_api._serialize_fresh_prompt("sys", messages) + ("z" * 100000)
    wrapper, ctx_path, ctx_tmp_dir = http_api._spill_large_prompt_to_file(
        large_prompt,
        latest_text,
        max_inline_bytes=60000,
        latest_user_goal=latest_goal,
    )
    try:
        assert ctx_path is not None and ctx_path.is_file()
        assert ctx_path.read_text(encoding="utf-8") == large_prompt
        assert "[tool_result:...]" in wrapper
        assert "Current user request:\nUpdate all crouter providers to latest" in wrapper
        assert "The latest user request is at the end of `message.txt`" not in wrapper
        assert "omitted" not in wrapper.lower()
        assert "truncated" not in wrapper.lower()
    finally:
        if ctx_tmp_dir is not None:
            http_api.shutil.rmtree(ctx_tmp_dir, ignore_errors=True)


def test_stream_tag_filter_parses_xml_function_cite_and_unclosed_tool_calls():
    flt = http_api._StreamTagFilter({"Read", "Bash", "Edit"})
    raw = (
        "<tool_call>\n"
        "<function=Read>\n"
        "<parameter=file_path>/tmp/demo.py</parameter>\n"
        "<parameter=offset>10</parameter>\n"
        "</function>\n"
        "</tool_call>\n"
        "<tool_call>\n"
        '{"name": "Edit", "arguments": {"file_path": "/tmp/demo.py", "replace_all": true}}[cite: 1]\n'
        "</tool_call>\n"
        "<tool_call>\n"
        '{"name": "Bash", "arguments": {"command": "echo ok"}}\n'
        "<tool_call>\n"
        "```json\n"
        '{"name": "Read", "arguments": {"file_path": "/tmp/end.py"}}\n'
        "```"
    )
    events = flt.feed(raw) + flt.finalize()
    tool_events = [payload for kind, payload in events if kind == "tool_use"]
    assert [(t["name"], t["input"]) for t in tool_events] == [
        ("Read", {"file_path": "/tmp/demo.py", "offset": 10}),
        ("Edit", {"file_path": "/tmp/demo.py", "replace_all": True}),
        ("Bash", {"command": "echo ok"}),
        ("Read", {"file_path": "/tmp/end.py"}),
    ]


def test_spill_large_prompt_preserves_tools_bridge_and_user_goal(monkeypatch):
    import shutil

    monkeypatch.setenv("GEMINI_API_CONTEXT_FILE_BYTES", "120")
    tools_bridge = http_api._format_tools_instructions(
        [
            {
                "name": "Read",
                "description": "Read a file",
                "parameters": {"properties": {"file_path": {"type": "string"}}, "required": ["file_path"]},
            }
        ],
        None,
    )
    large_prompt = "[System Instructions]\n" + tools_bridge + "\n" + ("context line\n" * 40)
    latest_tr = "[tool_result:toolu_1] " + ("file content line\n" * 20)
    wrapper, ctx_path, ctx_tmp = http_api._spill_large_prompt_to_file(
        large_prompt,
        latest_tr,
        latest_user_goal="请更新所有 provider 配置并全程使用中文",
        tools_bridge=tools_bridge,
    )
    try:
        assert ctx_path is not None and ctx_path.is_file()
        assert "Action Routing Protocol:" in wrapper
        assert "Current user request:\n请更新所有 provider 配置并全程使用中文" in wrapper
        assert "[tool_result:...]" in wrapper
        assert "language" not in wrapper.lower()
    finally:
        if ctx_tmp is not None:
            shutil.rmtree(ctx_tmp, ignore_errors=True)

    reminder = http_api._format_sticky_tool_reminder({"Read", "Edit", "Bash"})
    assert "Bash, Edit, Read" in reminder
    assert "<tool_call>" in reminder
    assert "language" not in reminder.lower()


def test_default_queue_is_unbounded_and_explicit_limit_still_enforces(monkeypatch):
    monkeypatch.delenv("GEMINI_API_MAX_QUEUE", raising=False)
    assert http_api._max_queue() is None
    limiter = http_api._ConcurrencyLimiter(max_concurrent=1, max_queued=http_api._max_queue())
    for _ in range(25):
        limiter.reserve()
    assert limiter.snapshot()["queued"] == 25
    assert limiter.snapshot()["max_queue"] is None
    assert limiter.snapshot()["rejected"] == 0
    for _ in range(25):
        limiter.cancel_reservation()

    monkeypatch.setenv("GEMINI_API_MAX_QUEUE", "0")
    assert http_api._max_queue() == 0
    monkeypatch.setenv("GEMINI_API_MAX_QUEUE", "unlimited")
    assert http_api._max_queue() is None


def test_tool_signature_preserves_multiline_and_param_descriptions(monkeypatch):
    tools, _choice = http_api._extract_tools(
        {
            "tools": [
                {
                    "name": "Edit",
                    "description": "Perform exact string replacements.\nMust read the file before editing.",
                    "input_schema": {
                        "type": "object",
                        "properties": {
                            "file_path": {"type": "string", "description": "Absolute path to the file to edit"},
                            "old_string": {"type": "string", "description": "Exact existing text to replace"},
                        },
                        "required": ["file_path", "old_string"],
                    },
                }
            ]
        }
    )
    assert len(tools) == 1
    rendered = http_api._format_tool_signature(tools[0])
    assert "Must read the file before editing." in rendered
    assert "- file_path: Absolute path to the file to edit" in rendered
    assert "- old_string: Exact existing text to replace" in rendered

    monkeypatch.delenv("GEMINI_API_PS_HEAVY_PACE_SECONDS", raising=False)
    assert http_api._ps_heavy_pace_seconds() == 2.0
    monkeypatch.setenv("GEMINI_API_PS_HEAVY_PACE_SECONDS", "3.5")
    assert http_api._ps_heavy_pace_seconds() == 3.5


def test_sticky_hit_survives_billing_header_churn_and_interleaved_tool_blocks(monkeypatch, tmp_path):
    assert (
        http_api._extract_system_text(
            [
                {"type": "text", "text": "x-anthropic-billing-header: cc_version=2.1; cch=abc12;"},
                {"type": "text", "text": "You are a coding assistant."},
            ]
        )
        == "You are a coding assistant."
    )

    class InterleavedClient:
        _running = True

        def __init__(self) -> None:
            self.turn = 0

        def start_chat(self, metadata=None, model=None):
            return SimpleNamespace(metadata=list(metadata) if metadata else None, model=model)

        async def generate_content_stream(self, *, prompt, model, thinking_level, files=None, chat=None, **kwargs):
            self.turn += 1
            cid = chat.metadata[0] if (chat and chat.metadata) else f"c_interleaved_{self.turn}"
            if self.turn == 1:
                text = (
                    'Step 1.\n<tool_call>\n{"name": "Read", "arguments": {"file_path": "/a.py"}}\n</tool_call>\n'
                    'Step 2.\n<tool_call>\n{"name": "Read", "arguments": {"file_path": "/b.py"}}\n</tool_call>'
                )
            else:
                text = "All done."
            yield SimpleNamespace(
                text=text,
                text_delta=text,
                thoughts="",
                thoughts_delta="",
                metadata=[cid, f"r_{self.turn}", f"rc_{self.turn}"],
                images=[],
            )

    fake_client = InterleavedClient()
    monkeypatch.setenv("GEMINI_API_SKIP_WARMUP", "1")
    monkeypatch.setenv("GEMINI_API_MEDIA_DIR", str(tmp_path / "media"))
    monkeypatch.setattr(http_api, "initialize_client", AsyncMock(return_value=fake_client))
    monkeypatch.setattr(http_api, "get_gemini_client", lambda: fake_client)
    monkeypatch.setattr(http_api, "delete_remote_chat", AsyncMock(return_value=True))

    tools = [
        {
            "name": "Read",
            "description": "Read a file",
            "input_schema": {
                "type": "object",
                "properties": {"file_path": {"type": "string"}},
                "required": ["file_path"],
            },
        }
    ]
    with TestClient(http_api.create_app()) as tc:
        r1 = tc.post(
            "/v1/messages",
            json={
                "model": "gemini-4-neon",
                "system": [
                    {"type": "text", "text": "x-anthropic-billing-header: cc_version=2.1; cch=11111;"},
                    {"type": "text", "text": "You are a coding assistant."},
                ],
                "tools": tools,
                "messages": [{"role": "user", "content": "Read both files"}],
            },
        )
        assert r1.status_code == 200
        assert r1.headers["x-gemini-sticky-session"] == "miss"
        b1 = r1.json()
        assert [blk["type"] for blk in b1["content"]] == ["text", "tool_use", "text", "tool_use"]
        tu_ids = [blk["id"] for blk in b1["content"] if blk["type"] == "tool_use"]

        # Turn 2 echoes exact interleaved content blocks and changes billing header cch=
        r2 = tc.post(
            "/v1/messages",
            json={
                "model": "gemini-4-neon",
                "system": [
                    {"type": "text", "text": "x-anthropic-billing-header: cc_version=2.1; cch=99999;"},
                    {"type": "text", "text": "You are a coding assistant."},
                ],
                "tools": tools,
                "messages": [
                    {"role": "user", "content": "Read both files"},
                    {"role": "assistant", "content": b1["content"]},
                    {
                        "role": "user",
                        "content": [
                            {"type": "tool_result", "tool_use_id": tu_ids[0], "content": "a"},
                            {"type": "tool_result", "tool_use_id": tu_ids[1], "content": "b"},
                        ],
                    },
                ],
            },
        )
        assert r2.status_code == 200
        assert r2.headers["x-gemini-sticky-session"] == "hit"


def test_continuation_rejected_retries_fresh_with_full_history(monkeypatch, tmp_path):
    from gemini_web_core.services.process_session_transport import ProcessSessionContinuationRejectedError

    calls: list[dict[str, object]] = []

    async def fake_stream_ps(*, client, prompt, model, thinking_level, temporary=False, continuation=None, **kwargs):
        calls.append({"prompt": prompt, "continuation": continuation})
        if len(calls) == 1:
            yield SimpleNamespace(
                text="OK",
                thoughts="",
                metadata=["c_orig1234567890ab", "r_1", "rc_1", "ps:tok_1"],
                images=[],
                is_final=True,
            )
            return
        if len(calls) == 2:
            assert continuation == ("c_orig1234567890ab", "tok_1")
            raise ProcessSessionContinuationRejectedError(
                "rejected",
                expected_cid="c_orig1234567890ab",
                actual_cid="c_amnesia000000001",
            )
        assert continuation is None
        assert "SECRET-9911" in prompt
        yield SimpleNamespace(
            text="SECRET-9911",
            thoughts="",
            metadata=["c_rebuilt123456789", "r_3", "rc_3", "ps:tok_3"],
            images=[],
            is_final=True,
        )

    fake_client = SimpleNamespace(_running=True, build_label="boq_test")
    monkeypatch.setenv("GEMINI_API_SKIP_WARMUP", "1")
    monkeypatch.setenv("GEMINI_API_MEDIA_DIR", str(tmp_path / "media"))
    monkeypatch.setattr(http_api, "initialize_client", AsyncMock(return_value=fake_client))
    monkeypatch.setattr(http_api, "get_gemini_client", lambda: fake_client)
    monkeypatch.setattr(http_api, "_stream_process_session", fake_stream_ps)
    monkeypatch.setattr(http_api, "try_auto_refresh_auth", AsyncMock(return_value=False))
    monkeypatch.setattr(http_api, "delete_remote_chat", AsyncMock(return_value=True))

    with TestClient(http_api.create_app()) as tc:
        r1 = tc.post(
            "/v1/messages",
            json={
                "model": "gemini-4-neon",
                "messages": [{"role": "user", "content": "Remember SECRET-9911"}],
            },
        )
        assert r1.status_code == 200
        assert r1.json()["content"][0]["text"] == "OK"

        r2 = tc.post(
            "/v1/messages",
            json={
                "model": "gemini-4-neon",
                "messages": [
                    {"role": "user", "content": "Remember SECRET-9911"},
                    {"role": "assistant", "content": [{"type": "text", "text": "OK"}]},
                    {"role": "user", "content": "What was the secret?"},
                ],
            },
        )
        assert r2.status_code == 200
        assert r2.json()["content"][0]["text"] == "SECRET-9911"
        assert len(calls) == 3
        assert calls[1]["continuation"] == ("c_orig1234567890ab", "tok_1")
        assert calls[2]["continuation"] is None


def test_process_session_midstream_replacement_retries_transient_error_and_avoids_splicing(monkeypatch, tmp_path):
    assert http_api._is_transient_generation_failure(
        "I'm having a hard time fulfilling your request. Can I help you with something else instead?"
    )

    attempts = [0]

    async def fake_stream_ps(*, client, prompt, model, thinking_level, temporary=False, continuation=None, **kwargs):
        attempts[0] += 1
        if attempts[0] == 1:
            # Partial unclosed <tool_call> followed by 3x repeated upstream error replacement
            yield SimpleNamespace(
                text='<tool_call>\n{"name": "Read", "arguments": {"file_path": "/tmp/a',
                thoughts="",
                metadata=["c_err0000000000001", "r_1", "rc_1"],
                images=[],
                is_final=False,
            )
            for idx in range(3):
                yield SimpleNamespace(
                    text="I seem to be encountering an error. Can I try something else for you?",
                    thoughts="",
                    metadata=["c_err0000000000001", "r_1", "rc_1", "ps:tok_err"]
                    if idx == 2
                    else ["c_err0000000000001", "r_1", "rc_1"],
                    images=[],
                    is_final=(idx == 2),
                )
            return
        if attempts[0] == 2:
            # Clean retry succeeds with valid tool call
            yield SimpleNamespace(
                text='<tool_call>\n{"name": "Read", "arguments": {"file_path": "/tmp/a.py"}}\n</tool_call>',
                thoughts="",
                metadata=["c_ok00000000000002", "r_2", "rc_2", "ps:tok_ok"],
                images=[],
                is_final=True,
            )
            return
        # Attempt 3 (separate request): partial <tool_call> replaced by full clean rewrite
        yield SimpleNamespace(
            text='<tool_call>\n{"name": "Bash", "arguments": {"command": "echo partial',
            thoughts="",
            metadata=["c_rw00000000000003", "r_3", "rc_3"],
            images=[],
            is_final=False,
        )
        yield SimpleNamespace(
            text="### Summary\nClean revised answer without partial tool call.",
            thoughts="",
            metadata=["c_rw00000000000003", "r_3", "rc_3", "ps:tok_rw"],
            images=[],
            is_final=True,
        )

    fake_client = SimpleNamespace(_running=True, build_label="boq_test")
    monkeypatch.setenv("GEMINI_API_SKIP_WARMUP", "1")
    monkeypatch.setenv("GEMINI_API_MEDIA_DIR", str(tmp_path / "media"))
    monkeypatch.setattr(http_api, "_COMPLETED_FAILURE_BACKOFF_SECONDS", (0.0,))
    monkeypatch.setattr(http_api, "initialize_client", AsyncMock(return_value=fake_client))
    monkeypatch.setattr(http_api, "get_gemini_client", lambda: fake_client)
    monkeypatch.setattr(http_api, "_stream_process_session", fake_stream_ps)
    monkeypatch.setattr(http_api, "delete_remote_chat", AsyncMock(return_value=True))

    tools = [
        {
            "name": "Read",
            "description": "Read file",
            "input_schema": {
                "type": "object",
                "properties": {"file_path": {"type": "string"}},
                "required": ["file_path"],
            },
        },
        {
            "name": "Bash",
            "description": "Run cmd",
            "input_schema": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]},
        },
    ]
    with TestClient(http_api.create_app()) as tc:
        r1 = tc.post(
            "/v1/messages",
            json={
                "model": "gemini-4-neon",
                "tools": tools,
                "messages": [{"role": "user", "content": "Read /tmp/a.py"}],
            },
        )
        assert r1.status_code == 200
        assert attempts[0] == 2
        assert r1.json()["stop_reason"] == "tool_use"
        assert r1.json()["content"][0]["name"] == "Read"
        assert r1.json()["content"][0]["input"] == {"file_path": "/tmp/a.py"}

        r2 = tc.post(
            "/v1/messages",
            json={
                "model": "gemini-4-neon",
                "tools": tools,
                "messages": [{"role": "user", "content": "Summarize"}],
            },
        )
        assert r2.status_code == 200
        assert attempts[0] == 3
        text_out = r2.json()["content"][0]["text"]
        assert text_out == "### Summary\nClean revised answer without partial tool call."
        assert "<tool_call>" not in text_out


def test_tool_bridge_instructions_avoid_prompt_injection_triggers():
    reminder = http_api._format_sticky_tool_reminder({"Bash", "Read", "Edit"})
    assert "Bash, Edit, Read" in reminder
    assert "<tool_call>" in reminder
    assert "ignore " not in reminder.lower()
    assert "bridge" not in reminder.lower()
    assert "unmounted" not in reminder.lower()

    tools_inst = http_api._format_tools_instructions(
        [{"name": "Bash", "description": "Run shell", "input_schema": {"type": "object"}}],
        None,
    )
    assert "<tool_call>" in tools_inst
    assert "ignore " not in tools_inst.lower()
    assert "bridge" not in tools_inst.lower()
    assert "sandbox" not in tools_inst.lower()
    assert "unmounted" not in tools_inst.lower()

    fresh = http_api._serialize_fresh_prompt(
        f"You are Claude Code.\n\n{tools_inst}",
        [
            http_api._PreparedMessage(
                role="user", fingerprint="fp1", text="check ffmpeg", attachments=(), user_text="check ffmpeg"
            )
        ],
    )
    assert "[System Instructions]" not in fresh
    assert fresh.startswith("Action Routing Protocol:")
    assert fresh.index("Action Routing Protocol:") < fresh.index("Session Context:\nYou are Claude Code.")
    assert "Latest user request:\ncheck ffmpeg" in fresh


def test_stream_tag_filter_unwraps_self_linkified_urls_inside_tool_args():
    flt = http_api._StreamTagFilter({"Edit", "Bash"})
    raw = (
        "<tool_call>\n"
        '{"name": "Edit", "arguments": {"file_path": "/tmp/deck.js", '
        '"old_string": "const u = \'[https://example.com/a](https://example.com/a)\';", '
        '"new_string": "const u = \'[http://127.0.0.1:8080/status](http://127.0.0.1:8080/status)\'; // [Docs](https://example.com/docs)"}}\n'
        "</tool_call>"
    )
    events = flt.feed(raw) + flt.finalize()
    tool_events = [payload for kind, payload in events if kind == "tool_use"]
    assert len(tool_events) == 1
    args = tool_events[0]["input"]
    assert args["old_string"] == "const u = 'https://example.com/a';"
    assert args["new_string"] == "const u = 'http://127.0.0.1:8080/status'; // [Docs](https://example.com/docs)"


def test_repeated_transient_failure_and_truncated_unclosed_tool_call_trigger_retry(monkeypatch, tmp_path):
    assert (
        http_api._is_transient_generation_failure(
            "I seem to be encountering an error. Can I try something else for you?" * 3
        )
        is True
    )
    assert (
        http_api._is_transient_generation_failure(
            '<tool_call>{"name": "Read", "arguments": {"file_path": "/UsersI seem to be encountering an error. Can I try something else for you?'
        )
        is True
    )
    assert (
        http_api._is_truncated_unclosed_tool_call('<tool_call>\n{"name": "Bash", "arguments": {"command": "echo hi')
        is True
    )
    assert (
        http_api._is_transient_failure_prefix(
            "I seem to be encountering an error. Can I try something else for you?" * 4
        )
        is True
    )
    assert http_api._is_transient_failure_prefix("Here is the normal answer for your request.") is False
    assert http_api._is_truncated_unclosed_tool_call("Normal long answer without tool call.") is False

    attempts = [0]

    async def fake_stream_ps(**kwargs):
        attempts[0] += 1
        if attempts[0] == 1:
            # Truncated unclosed <tool_call> with no closing tag and no error suffix.
            yield SimpleNamespace(
                text='<tool_call>\n{"name": "Bash", "arguments": {"command": "python3 - <<\'PY\'\\nprint(1',
                thoughts="",
                metadata=["c_trunc000000001", "r_1", "rc_1", "ps:tok_1"],
                images=[],
                is_final=True,
            )
            return
        yield SimpleNamespace(
            text='<tool_call>\n{"name": "Bash", "arguments": {"command": "echo recovered"}}\n</tool_call>',
            thoughts="",
            metadata=["c_trunc000000002", "r_2", "rc_2", "ps:tok_2"],
            images=[],
            is_final=True,
        )

    fake_client = SimpleNamespace(_running=True, build_label="boq_test")
    monkeypatch.setenv("GEMINI_API_SKIP_WARMUP", "1")
    monkeypatch.setenv("GEMINI_API_MEDIA_DIR", str(tmp_path / "media"))
    monkeypatch.setattr(http_api, "_COMPLETED_FAILURE_BACKOFF_SECONDS", (0.0,))
    monkeypatch.setattr(http_api, "initialize_client", AsyncMock(return_value=fake_client))
    monkeypatch.setattr(http_api, "get_gemini_client", lambda: fake_client)
    monkeypatch.setattr(http_api, "_stream_process_session", fake_stream_ps)
    monkeypatch.setattr(http_api, "delete_remote_chat", AsyncMock(return_value=True))

    tools = [
        {
            "name": "Bash",
            "description": "Run shell",
            "input_schema": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]},
        },
    ]
    with TestClient(http_api.create_app()) as tc:
        resp = tc.post(
            "/v1/messages",
            json={
                "model": "gemini-4-neon",
                "tools": tools,
                "messages": [{"role": "user", "content": "Run echo recovered"}],
            },
        )
        assert resp.status_code == 200
        assert attempts[0] == 2
        assert resp.json()["stop_reason"] == "tool_use"
        assert resp.json()["content"][0]["name"] == "Bash"
        assert resp.json()["content"][0]["input"] == {"command": "echo recovered"}
