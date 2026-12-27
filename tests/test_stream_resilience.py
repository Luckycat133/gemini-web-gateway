"""Regression tests for Sprint 5 P0/P1 production bugs (3x error leak, orphan </tool_call>, /health, log rotation)."""

from __future__ import annotations

import logging
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from starlette.testclient import TestClient

from gemini_web_core.services.process_session_transport import ProcessSessionChunk
from gemini_web_gateway import cli, http_api
from gemini_web_gateway.stream_filter import (
    _StreamTagFilter,
    _is_transient_generation_failure,
    _strip_transient_generation_failure_suffix,
)


def _setup_fake_ps_client(monkeypatch: Any) -> Any:
    fake_client = SimpleNamespace(
        _running=True,
        build_label="boq_test",
        _model_registry={},
    )

    async def fake_init() -> Any:
        return fake_client

    monkeypatch.setattr(http_api, "initialize_client", fake_init)
    monkeypatch.setattr(http_api, "get_gemini_client", lambda: fake_client)
    monkeypatch.setattr(http_api, "process_session_enabled", lambda: True)
    monkeypatch.setattr(http_api, "process_session_models", lambda: frozenset({"neon", "helium", "carbon", "auto"}))
    monkeypatch.setattr(http_api, "delete_remote_chat", lambda *_a, **_kw: None)
    monkeypatch.setattr(http_api, "schedule_remote_chat_cleanup", lambda *_a, **_kw: None)
    monkeypatch.setattr(http_api, "cleanup_due_remote_chats", lambda *_a, **_kw: None)
    monkeypatch.setattr(http_api, "list_pending_remote_chat_cleanup", lambda: {})
    monkeypatch.setenv("GEMINI_API_SKIP_WARMUP", "1")
    return fake_client


def test_p0_post_tool_use_repeated_error_frames_suppressed_and_sticky_evicted(monkeypatch: Any, caplog: Any) -> None:
    """Reproduce 163d0cce/b81459f5: valid tool_use followed by 3x identical upstream error frames."""
    _setup_fake_ps_client(monkeypatch)
    err = "I seem to be encountering an error. Can I try something else for you?"
    tool_markup = '<tool_call>\n{"name": "Bash", "arguments": {"command": "ls"}}\n</tool_call>'
    calls = 0

    async def fake_stream_ps(**_kwargs: Any):
        nonlocal calls
        calls += 1
        if calls == 1:
            yield ProcessSessionChunk(text=tool_markup, cid="c_1111222233334444", rid="r_1", rcid="rc_1")
            # Simulate 3 identical replacement error frames (plus final continuation_token)
            yield ProcessSessionChunk(text=err, cid="c_1111222233334444", rid="r_1", rcid="rc_1")
            yield ProcessSessionChunk(text=err, cid="c_1111222233334444", rid="r_1", rcid="rc_1")
            yield ProcessSessionChunk(
                text=err,
                cid="c_1111222233334444",
                rid="r_1",
                rcid="rc_1",
                continuation_token="tok_poisoned",
                is_final=True,
            )
            return
        yield ProcessSessionChunk(
            text="Fresh follow-up answer",
            cid="c_9999888877776666",
            rid="r_2",
            rcid="rc_2",
            continuation_token="tok_clean",
            is_final=True,
        )

    monkeypatch.setattr(http_api, "_stream_process_session", fake_stream_ps)

    with caplog.at_level(logging.WARNING), TestClient(http_api.create_app()) as tc:
        resp = tc.post(
            "/v1/messages",
            json={
                "model": "gemini-4-neon",
                "max_tokens": 256,
                "tools": [
                    {"name": "Bash", "input_schema": {"type": "object", "properties": {"command": {"type": "string"}}}}
                ],
                "messages": [{"role": "user", "content": "Run ls"}],
            },
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["stop_reason"] == "tool_use"
        tool_blocks = [b for b in body["content"] if b.get("type") == "tool_use"]
        text_blocks = [b for b in body["content"] if b.get("type") == "text"]
        assert len(tool_blocks) == 1
        assert tool_blocks[0]["name"] == "Bash"
        # Critical: ZERO error phrase leaked to Claude Code!
        assert text_blocks == []
        assert any("Suppressed post-emission upstream generation failure" in rec.message for rec in caplog.records)

        # Follow-up turn must NOT get a sticky hit on the poisoned chat!
        resp2 = tc.post(
            "/v1/messages",
            json={
                "model": "gemini-4-neon",
                "max_tokens": 256,
                "tools": [
                    {"name": "Bash", "input_schema": {"type": "object", "properties": {"command": {"type": "string"}}}}
                ],
                "messages": [
                    {"role": "user", "content": "Run ls"},
                    {"role": "assistant", "content": body["content"]},
                    {
                        "role": "user",
                        "content": [
                            {"type": "tool_result", "tool_use_id": tool_blocks[0]["id"], "content": "file.txt"}
                        ],
                    },
                ],
            },
        )
        assert resp2.status_code == 200
        assert resp2.headers["X-Gemini-Sticky-Session"] == "miss"


def test_p0_post_tool_use_concatenated_orphan_close_and_3x_error_suppressed(monkeypatch: Any) -> None:
    """Reproduce 28de8a7c: tool_use followed by appended `\\n</tool_call>` + 3x error phrase."""
    _setup_fake_ps_client(monkeypatch)
    err = "I'm having a hard time fulfilling your request. Can I help you with something else instead?"
    tool_markup = '<tool_call>\n{"name": "Bash", "arguments": {"command": "node --check bus.js"}}\n</tool_call>'

    async def fake_stream_ps(**_kwargs: Any):
        yield ProcessSessionChunk(text=tool_markup, cid="c_2222333344445555", rid="r_1", rcid="rc_1")
        yield ProcessSessionChunk(
            text=f"{tool_markup}\n</tool_call>{err}{err}{err}",
            cid="c_2222333344445555",
            rid="r_1",
            rcid="rc_1",
            continuation_token="tok_bad",
            is_final=True,
        )

    monkeypatch.setattr(http_api, "_stream_process_session", fake_stream_ps)

    with TestClient(http_api.create_app()) as tc:
        resp = tc.post(
            "/v1/messages",
            json={
                "model": "gemini-4-neon",
                "max_tokens": 256,
                "tools": [{"name": "Bash", "input_schema": {"type": "object"}}],
                "messages": [{"role": "user", "content": "Check syntax"}],
            },
        )
        assert resp.status_code == 200
        body = resp.json()
        assert [b["name"] for b in body["content"] if b["type"] == "tool_use"] == ["Bash"]
        assert [b for b in body["content"] if b["type"] == "text"] == []


def test_p0_malformed_tool_call_plus_3x_error_triggers_confirmed_retry_and_telemetry(monkeypatch: Any) -> None:
    """Reproduce 19277d9c before any tool_use emitted: broken <tool_call>...</tool_call> + 3x error retries fresh."""
    _setup_fake_ps_client(monkeypatch)
    err = "I'm having a hard time fulfilling your request. Can I help you with something else instead?"
    broken = '<tool_call>\n{"name": "Write", "arguments": {"content": "broken "quote""}}\n</tool_call>' + err * 3
    attempts = 0

    async def fake_stream_ps(**_kwargs: Any):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            yield ProcessSessionChunk(
                text=broken,
                cid="c_aaaa1111bbbb2222",
                rid="r_1",
                rcid="rc_1",
                continuation_token="tok_fail",
                is_final=True,
            )
            return
        yield ProcessSessionChunk(
            text='<tool_call>\n{"name": "Write", "arguments": {"content": "ok"}}\n</tool_call>',
            cid="c_cccc3333dddd4444",
            rid="r_2",
            rcid="rc_2",
            continuation_token="tok_ok",
            is_final=True,
        )

    monkeypatch.setattr(http_api, "_stream_process_session", fake_stream_ps)
    monkeypatch.setattr(http_api, "_COMPLETED_FAILURE_BACKOFF_SECONDS", (0.0, 0.0))

    with TestClient(http_api.create_app()) as tc:
        resp = tc.post(
            "/v1/messages",
            json={
                "model": "gemini-4-neon",
                "max_tokens": 256,
                "tools": [{"name": "Write", "input_schema": {"type": "object"}}],
                "messages": [{"role": "user", "content": "Write file"}],
            },
        )
        assert resp.status_code == 200
        assert attempts == 2
        body = resp.json()
        assert [b["name"] for b in body["content"] if b["type"] == "tool_use"] == ["Write"]
        assert [b for b in body["content"] if b["type"] == "text"] == []

        reqs = tc.get("/v1/gateway/requests?limit=5").json()["requests"]
        assert reqs[0]["retry_count"] == 1
        assert reqs[0]["retry_reason"] == "transient_failure"


def test_p1_orphan_missing_open_tool_call_recovered_without_prose_or_code_false_positives() -> None:
    """Reproduce 398a8163: missing `<tool_call>` recovered cleanly; prose & code fences stay untouched."""
    allowed = {"Bash", "Read", "Write"}

    # 1. Exact 398a8163 shape (single chunk)
    f1 = _StreamTagFilter(allowed)
    raw = '{"name": "Bash", "arguments": {"command": "ls -la /tmp", "description": "List files"}}\n</tool_call>'
    events = f1.feed(raw) + f1.finalize()
    assert len(events) == 1
    assert events[0][0] == "tool_use"
    assert events[0][1]["name"] == "Bash"
    assert events[0][1]["input"] == {"command": "ls -la /tmp", "description": "List files"}

    # 2. Streamed across arbitrary small chunks
    f2 = _StreamTagFilter(allowed)
    chunked_events = []
    for i in range(0, len(raw), 5):
        chunked_events.extend(f2.feed(raw[i : i + 5]))
    chunked_events.extend(f2.finalize())
    assert len(chunked_events) == 1
    assert chunked_events[0][0] == "tool_use"
    assert chunked_events[0][1]["name"] == "Bash"

    # 3. Normal JSON prose WITHOUT </tool_call> must NOT become tool_use
    f3 = _StreamTagFilter(allowed)
    prose = 'Example payload: {"name": "Bash", "arguments": {"command": "ls"}} is valid JSON.'
    ev3 = f3.feed(prose) + f3.finalize()
    assert all(k == "text" for k, _ in ev3)
    assert "".join(v for _, v in ev3) == prose

    # 4. Unknown tool name WITH </tool_call> must NOT become tool_use
    f4 = _StreamTagFilter(allowed)
    unknown = '{"name": "NotATool", "arguments": {}}\n</tool_call>'
    ev4 = f4.feed(unknown) + f4.finalize()
    assert all(k == "text" for k, _ in ev4)
    assert "".join(v for _, v in ev4) == unknown

    # 5. Inside markdown fenced code block (both bare ``` and ```json) must NOT become tool_use
    for fence in ("```", "```json"):
        f5 = _StreamTagFilter(allowed)
        md = f"Here is the format:\n{fence}\n{raw}\n```\nDone."
        ev5 = f5.feed(md) + f5.finalize()
        assert all(k == "text" for k, _ in ev5)
        assert "".join(v for _, v in ev5) == md


def test_transient_failure_helpers_handle_orphan_close_and_suffixes() -> None:
    err = "I'm having a hard time fulfilling your request. Can I help you with something else instead?"
    assert _is_transient_generation_failure(f"\n</tool_call>{err}{err}{err}")
    cleaned, matched = _strip_transient_generation_failure_suffix(f"\n</tool_call>{err}{err}{err}")
    assert cleaned == ""
    assert matched is not None

    cleaned2, matched2 = _strip_transient_generation_failure_suffix(f"Partial answer.\n{err}{err}")
    assert cleaned2 == "Partial answer."
    assert matched2 is not None


def test_p1_health_reports_mac_app_ax_backend_disabled_when_approvals_off(monkeypatch: Any) -> None:
    _setup_fake_ps_client(monkeypatch)
    monkeypatch.setenv("GEMINI_TASK_MAC_APP_APPROVALS", "false")
    with TestClient(http_api.create_app()) as tc:
        h = tc.get("/health").json()
        assert h["mac_app_approvals_enabled"] is False
        assert h["mac_app_ax_backend"] == "disabled"


def test_p1_log_rotation_copy_truncate_preserves_inode_and_caps_backups(tmp_path: Path) -> None:
    log_file = tmp_path / "gemini-web-api.log"
    log_file.write_bytes(b"A" * 2048)
    orig_ino = log_file.stat().st_ino

    # Under limit -> no rotation
    assert cli.rotate_gateway_log_if_needed(log_file, max_bytes=4096, backups=2) is False
    assert log_file.stat().st_size == 2048

    # Over limit -> copy-truncate to .1, preserve inode
    assert cli.rotate_gateway_log_if_needed(log_file, max_bytes=1024, backups=2) is True
    assert log_file.stat().st_ino == orig_ino
    assert log_file.stat().st_size == 0
    assert (tmp_path / "gemini-web-api.log.1").read_bytes() == b"A" * 2048
    assert not (tmp_path / "gemini-web-api.log.2").exists()

    # Second rotation shifts .1 -> .2 and writes new .1
    log_file.write_bytes(b"B" * 2048)
    assert cli.rotate_gateway_log_if_needed(log_file, max_bytes=1024, backups=2) is True
    assert log_file.stat().st_ino == orig_ino
    assert log_file.stat().st_size == 0
    assert (tmp_path / "gemini-web-api.log.1").read_bytes() == b"B" * 2048
    assert (tmp_path / "gemini-web-api.log.2").read_bytes() == b"A" * 2048

    # max_bytes=0 disables rotation
    log_file.write_bytes(b"C" * 2048)
    assert cli.rotate_gateway_log_if_needed(log_file, max_bytes=0, backups=2) is False
    assert os.stat(log_file).st_size == 2048


def test_p0_post_emission_transient_error_followed_by_recovery_passes(monkeypatch: Any) -> None:
    """Scoped suppression: transient post-emission error frame does not permanently latch."""
    _setup_fake_ps_client(monkeypatch)
    err = "I seem to be encountering an error. Can I try something else for you?"
    tool_markup = '<tool_call>\n{"name": "Bash", "arguments": {"command": "pwd"}}\n</tool_call>'
    recovery = f"{tool_markup}\nDone checking directory."

    async def fake_stream_ps(**_kwargs: Any):
        yield ProcessSessionChunk(text=tool_markup, cid="c_5555666677778888", rid="r_1", rcid="rc_1")
        yield ProcessSessionChunk(text=err, cid="c_5555666677778888", rid="r_1", rcid="rc_1")
        yield ProcessSessionChunk(
            text=recovery,
            cid="c_5555666677778888",
            rid="r_1",
            rcid="rc_1",
            continuation_token="tok_recovered",
            is_final=True,
        )

    monkeypatch.setattr(http_api, "_stream_process_session", fake_stream_ps)

    with TestClient(http_api.create_app()) as tc:
        resp = tc.post(
            "/v1/messages",
            json={
                "model": "gemini-4-neon",
                "max_tokens": 256,
                "tools": [{"name": "Bash", "input_schema": {"type": "object"}}],
                "messages": [{"role": "user", "content": "Check pwd"}],
            },
        )
        assert resp.status_code == 200
        body = resp.json()
        assert [b["name"] for b in body["content"] if b["type"] == "tool_use"] == ["Bash"]
        texts = [b["text"] for b in body["content"] if b["type"] == "text"]
        assert any("Done checking directory." in t for t in texts)
        assert all("encountering an error" not in t for t in texts)


def test_log_rotation_oserror_logs_throttled_warning(tmp_path: Path, monkeypatch: Any, caplog: Any) -> None:
    log_file = tmp_path / "gemini-web-api.log"
    log_file.write_bytes(b"X" * 2048)

    def boom(*_a: Any, **_kw: Any) -> None:
        raise OSError("permission denied")

    monkeypatch.setattr(cli.shutil, "copy2", boom)
    monkeypatch.setattr(cli, "_last_log_rotation_warn_at", 0.0)
    monkeypatch.setattr(cli.time, "monotonic", lambda: 1000.0)

    with caplog.at_level(logging.WARNING):
        assert cli.rotate_gateway_log_if_needed(log_file, max_bytes=512, backups=1) is False
        assert cli.rotate_gateway_log_if_needed(log_file, max_bytes=512, backups=1) is False

    warnings = [r for r in caplog.records if "Failed to rotate gateway log" in r.message]
    assert len(warnings) == 1


def test_tool_amnesia_client_side_execution_phrases() -> None:
    from gemini_web_gateway.stream_filter import (
        _is_tool_amnesia_refusal,
        _should_hold_provisional_buffer,
    )

    phrases = (
        "I do not have direct shell or filesystem execution in this environment. "
        + "Please inspect the repo manually. " * 4,
        "Note that shell execution is client-side here, so I cannot run commands directly. "
        + "Please inspect the repo manually. " * 4,
        "Once you run the client-side edits and report back, I can review the diff. "
        + "Please inspect the repo manually. " * 4,
    )
    for text in phrases:
        assert _is_tool_amnesia_refusal(text) is True
        assert _should_hold_provisional_buffer(text, has_tools=True) is True
        assert _should_hold_provisional_buffer(text, has_tools=False) is False


def test_stream_tag_filter_repairs_hex_escape_while_preserving_double_escaped_literal() -> None:
    tag_filter = _StreamTagFilter({"Bash"})
    raw = r'<tool_call>{"name": "Bash", "arguments": {"command": "echo \x27hi\x27 && printf \\x27"}}</tool_call>'
    events = tag_filter.feed(raw) + tag_filter.finalize()
    assert len(events) == 1
    assert events[0][0] == "tool_use"
    assert events[0][1]["name"] == "Bash"
    assert events[0][1]["input"]["command"] == r"echo 'hi' && printf \x27"


def test_tool_amnesia_runtime_interface_refusal_82000644_retried_when_tools_enabled(monkeypatch: Any) -> None:
    """Reproduce 82000644-e5d L77 (1691 chars): detected & retried fresh with tools, untouched without tools."""
    from gemini_web_gateway.stream_filter import (
        _is_tool_amnesia_refusal,
        _should_hold_provisional_buffer,
    )

    lead = (
        "I am unable to complete the Blender 5.2.2 GUI edits, renders, and FBX export from this turn "
        "because the runtime's tool-calling interface no longer exposes Bash or Read (calling Bash "
        "returned INVALID_ARGUMENT: function does not exist), and no direct GUI/shell tool is available here."
    )
    refusal_1691 = lead + "\n\n" + ("Next manual steps for Blender GUI inspection and FBX export. " * 23) + "Done."
    assert 1650 <= len(refusal_1691) <= 1750

    assert _is_tool_amnesia_refusal(refusal_1691) is True
    assert _should_hold_provisional_buffer(refusal_1691, has_tools=True) is True
    assert _should_hold_provisional_buffer(refusal_1691, has_tools=False) is False

    # Ordinary coding prose mentioning a missing function must NOT trigger false positive.
    prose = "The helper function does not exist in utils.py yet, so let me create it and add tests."
    assert _is_tool_amnesia_refusal(prose) is False

    _setup_fake_ps_client(monkeypatch)
    attempts = 0

    async def fake_stream_ps(**_kwargs: Any):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            yield ProcessSessionChunk(
                text=refusal_1691,
                cid="c_8200064400000001",
                rid="r_1",
                rcid="rc_1",
                continuation_token="tok_amnesia",
                is_final=True,
            )
            return
        yield ProcessSessionChunk(
            text='<tool_call>\n{"name": "Bash", "arguments": {"command": "ls"}}\n</tool_call>',
            cid="c_8200064400000002",
            rid="r_2",
            rcid="rc_2",
            continuation_token="tok_ok",
            is_final=True,
        )

    monkeypatch.setattr(http_api, "_stream_process_session", fake_stream_ps)

    with TestClient(http_api.create_app()) as tc:
        # With tools -> retried fresh and succeeds with tool_use
        r_tools = tc.post(
            "/v1/messages",
            json={
                "model": "gemini-4-neon",
                "max_tokens": 512,
                "tools": [{"name": "Bash", "input_schema": {"type": "object"}}],
                "messages": [{"role": "user", "content": "Run Blender export"}],
            },
        )
        assert r_tools.status_code == 200
        assert attempts == 2
        assert [b["name"] for b in r_tools.json()["content"] if b["type"] == "tool_use"] == ["Bash"]

        # Without tools -> NOT falsely treated as tool amnesia (passes through on attempt 1)
        attempts = 0
        r_no_tools = tc.post(
            "/v1/messages",
            json={
                "model": "gemini-4-neon",
                "max_tokens": 512,
                "messages": [{"role": "user", "content": "Run Blender export"}],
            },
        )
        assert r_no_tools.status_code == 200
        assert attempts == 1
        assert "tool-calling interface no longer exposes Bash or Read" in r_no_tools.json()["content"][0]["text"]


def test_post_tool_use_upstream_exception_finishes_cleanly_and_evicts_sticky_chat(
    monkeypatch: Any, caplog: Any
) -> None:
    """Reproduce 1f6863b2-d0f: upstream error AFTER valid tool_use emits clean stop_reason=tool_use, no event: error."""
    _setup_fake_ps_client(monkeypatch)
    tool_markup = '<tool_call>\n{"name": "Bash", "arguments": {"command": "pwd"}}\n</tool_call>'
    calls = 0

    async def fake_stream_ps(**_kwargs: Any):
        nonlocal calls
        calls += 1
        if calls == 1:
            yield ProcessSessionChunk(text=tool_markup, cid="c_1f6863b200000001", rid="r_1", rcid="rc_1")
            raise RuntimeError("processSession upstream error: stream dropped mid-response")
        yield ProcessSessionChunk(
            text="Recovered fresh turn.",
            cid="c_1f6863b200000002",
            rid="r_2",
            rcid="rc_2",
            continuation_token="tok_fresh",
            is_final=True,
        )

    monkeypatch.setattr(http_api, "_stream_process_session", fake_stream_ps)

    with caplog.at_level(logging.WARNING), TestClient(http_api.create_app()) as tc:
        # 1. Anthropic SSE: clean message_delta(stop_reason=tool_use) + message_stop, ZERO event: error
        sse_resp = tc.post(
            "/v1/messages",
            json={
                "model": "gemini-4-neon",
                "max_tokens": 256,
                "stream": True,
                "tools": [{"name": "Bash", "input_schema": {"type": "object"}}],
                "messages": [{"role": "user", "content": "Check pwd"}],
            },
        )
        assert sse_resp.status_code == 200
        assert calls == 1
        assert "event: error" not in sse_resp.text
        assert '"stop_reason": "tool_use"' in sse_resp.text
        assert "event: message_stop" in sse_resp.text
        assert any("Suppressing post-tool_use upstream error" in rec.message for rec in caplog.records)

        # 2. Sticky chat was evicted (next turn must be a sticky miss)
        follow = tc.post(
            "/v1/messages",
            json={
                "model": "gemini-4-neon",
                "max_tokens": 256,
                "tools": [{"name": "Bash", "input_schema": {"type": "object"}}],
                "messages": [
                    {"role": "user", "content": "Check pwd"},
                    {
                        "role": "assistant",
                        "content": [{"type": "tool_use", "id": "toolu_1", "name": "Bash", "input": {"command": "pwd"}}],
                    },
                    {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_1", "content": "/tmp"}]},
                ],
            },
        )
        assert follow.status_code == 200
        assert calls == 2
        assert follow.headers["X-Gemini-Sticky-Session"] == "miss"


def test_pre_tool_use_upstream_exception_still_returns_error(monkeypatch: Any) -> None:
    """Upstream error BEFORE any tool_use emitted must still surface an error as expected."""
    _setup_fake_ps_client(monkeypatch)

    async def fake_stream_ps(**_kwargs: Any):
        raise RuntimeError("processSession upstream error before any tool_use")
        yield  # pragma: no cover

    monkeypatch.setattr(http_api, "_stream_process_session", fake_stream_ps)

    with TestClient(http_api.create_app()) as tc:
        resp = tc.post(
            "/v1/messages",
            json={
                "model": "gemini-4-neon",
                "max_tokens": 256,
                "tools": [{"name": "Bash", "input_schema": {"type": "object"}}],
                "messages": [{"role": "user", "content": "Check pwd"}],
            },
        )
        assert resp.status_code == 502


def test_cli_validate_port_bounds() -> None:
    """Verify CLI _validate_port accepts valid ports and rejects out-of-range values."""
    import argparse
    import pytest

    assert cli._validate_port(1) == 1
    assert cli._validate_port(18090) == 18090
    assert cli._validate_port(65535) == 65535
    for bad in (0, -1, 65536, 70000):
        with pytest.raises((ValueError, SystemExit, argparse.ArgumentTypeError)):
            cli._validate_port(bad)
