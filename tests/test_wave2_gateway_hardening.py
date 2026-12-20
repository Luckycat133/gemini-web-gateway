"""Wave 2 hardening tests: empty-output 502 retry, dogfooded tool-amnesia gaps, and Gemini UI widget tag stripping."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock

from starlette.testclient import TestClient

from gemini_web_core.services.process_session_transport import ProcessSessionChunk
from gemini_web_gateway import http_api
from gemini_web_gateway.stream_filter import _StreamTagFilter, _is_tool_amnesia_refusal


def test_dogfooded_tool_amnesia_phrasings_detected_with_read_only_safety() -> None:
    full_tools = {"Bash", "Read", "Edit", "Write", "Grep", "Glob"}
    read_only_tools = {"Read", "Grep", "Glob"}

    # Real dogfooded failures from Wave 1/2 claude-subagent runs:
    assert _is_tool_amnesia_refusal(
        "Note: claude-mem has paused saving memories.\n\n"
        "I did not apply edits, run ruff/pytest, or create a git commit in this turn "
        "(no client [tool_result] edits were executed in this environment), so no commit SHA was produced.",
        allowed_tools=full_tools,
    )
    assert _is_tool_amnesia_refusal(
        "### Wave 2 Execution Status: Client-Side Tools Not Executed in This Runtime\n\n"
        "I cannot execute `Write`, `Edit`, or `Bash` directly on /repo from this environment.",
        allowed_tools=full_tools,
    )
    assert _is_tool_amnesia_refusal(
        "Because this session runs through the client-side tool protocol without direct "
        "filesystem/shell execution on your machine, I cannot locally mutate /repo in this turn.",
        allowed_tools=full_tools,
    )
    assert _is_tool_amnesia_refusal(
        "Because this session does not have direct file-write execution wired up here beyond baseline checks, "
        "here is the planned split.",
        allowed_tools=full_tools,
    )
    assert _is_tool_amnesia_refusal(
        "I don't have access to a `Bash` or shell execution tool in this environment, so I can't run `pwd` for you.",
        allowed_tools=full_tools,
    )
    assert _is_tool_amnesia_refusal(
        "`claude-mem` observer outage note: `npx claude-mem doctor` exited `1`.\n\n"
        "I cannot execute local filesystem edits, file splits, or the required `.venv/bin/python` "
        "verification commands directly in this environment because `default_api:Bash` / `default_api:Read` "
        "are not callable here, and no edits or verification runs were completed in this turn.",
        allowed_tools=full_tools,
    )

    # Read-only subagent genuinely without Write/Edit/Bash must NOT false-trigger on file-write wording:
    assert not _is_tool_amnesia_refusal(
        "This session does not have direct file-write execution wired up here; only read-only checks ran.",
        allowed_tools=read_only_tools,
    )


def test_stream_tag_filter_strips_gemini_ui_widgets_outside_code_fences() -> None:
    flt = _StreamTagFilter({"Read"})
    raw = (
        "Summary complete.\n\n"
        '<Image alt="arch" caption="overview" src="image_agent_tag_7016638218407496787"/>\n\n'
        '<ElicitationsGroup message="Choose:">\n'
        '  <Elicitation label="A" query="B"/>\n'
        "</ElicitationsGroup>\n"
        '<FollowUp label="Next?" query="Do next"/>\n'
        "```xml\n"
        '<ElicitationsGroup message="literal example"><Elicitation label="x"/></ElicitationsGroup>\n'
        '<Image src="image_agent_tag_literal"/>\n'
        "```\n"
        '<Image src="https://example.com/diagram.png"/>\n'
    )
    events: list[tuple[str, object]] = []
    # Stream in small chunks to verify prefix buffering across chunk boundaries.
    for i in range(0, len(raw), 7):
        events.extend(flt.feed(raw[i : i + 7]))
    events.extend(flt.finalize())
    visible = "".join(str(p) for k, p in events if k == "text")

    assert "Summary complete." in visible
    assert "image_agent_tag_7016638218407496787" not in visible
    assert 'message="Choose:"' not in visible
    assert "<FollowUp" not in visible
    # Code fence contents and normal non-agent <Image> tags must be preserved:
    assert 'message="literal example"' in visible
    assert "image_agent_tag_literal" in visible
    assert 'src="https://example.com/diagram.png"' in visible


def test_process_session_empty_output_retries_once_fresh_and_recovers(monkeypatch, tmp_path) -> None:
    calls: list[dict] = []

    async def fake_process_session(**kwargs):
        calls.append(kwargs)
        if len(calls) == 1:
            raise RuntimeError("processSession stream completed without output")
        yield ProcessSessionChunk(
            text="Recovered cleanly.",
            cid="c_empty_retry_ok",
            rid="r_ok",
            rcid="rc_ok",
            continuation_token="tok_ok",
            is_final=True,
        )

    monkeypatch.setenv("GEMINI_API_SKIP_WARMUP", "1")
    monkeypatch.setenv("GEMINI_API_MEDIA_DIR", str(tmp_path / "media"))
    monkeypatch.setenv("GEMINI_API_PROCESS_SESSION", "1")
    monkeypatch.setenv("GEMINI_API_PROCESS_SESSION_MODELS", "neon")
    stub_client = SimpleNamespace(_running=True, build_label="boq_test", start_chat=lambda **_kw: SimpleNamespace(metadata=[]))
    monkeypatch.setattr(http_api, "initialize_client", AsyncMock(return_value=stub_client))
    monkeypatch.setattr(http_api, "get_gemini_client", lambda: stub_client)
    monkeypatch.setattr(http_api, "_materialize_attachments", AsyncMock(return_value=[]))
    monkeypatch.setattr(http_api, "_stream_process_session", fake_process_session)
    monkeypatch.setattr(http_api, "delete_remote_chat", AsyncMock(return_value=True))

    with TestClient(http_api.create_app()) as tc:
        resp = tc.post(
            "/v1/messages",
            json={
                "model": "gemini-4-neon",
                "max_tokens": 128,
                "messages": [{"role": "user", "content": "Say ok"}],
            },
        )
    assert resp.status_code == 200
    assert "Recovered cleanly." in resp.json()["content"][0]["text"]
    assert len(calls) == 2


def test_process_session_empty_output_does_not_loop_infinitely(monkeypatch, tmp_path) -> None:
    calls: list[dict] = []

    async def fake_process_session(**kwargs):
        calls.append(kwargs)
        raise RuntimeError("processSession stream completed without output")
        yield  # pragma: no cover

    monkeypatch.setenv("GEMINI_API_SKIP_WARMUP", "1")
    monkeypatch.setenv("GEMINI_API_MEDIA_DIR", str(tmp_path / "media"))
    monkeypatch.setenv("GEMINI_API_PROCESS_SESSION", "1")
    monkeypatch.setenv("GEMINI_API_PROCESS_SESSION_MODELS", "neon")
    stub_client = SimpleNamespace(_running=True, build_label="boq_test", start_chat=lambda **_kw: SimpleNamespace(metadata=[]))
    monkeypatch.setattr(http_api, "initialize_client", AsyncMock(return_value=stub_client))
    monkeypatch.setattr(http_api, "get_gemini_client", lambda: stub_client)
    monkeypatch.setattr(http_api, "_materialize_attachments", AsyncMock(return_value=[]))
    monkeypatch.setattr(http_api, "_stream_process_session", fake_process_session)
    monkeypatch.setattr(http_api, "delete_remote_chat", AsyncMock(return_value=True))

    with TestClient(http_api.create_app()) as tc:
        resp = tc.post(
            "/v1/messages",
            json={
                "model": "gemini-4-neon",
                "max_tokens": 128,
                "messages": [{"role": "user", "content": "Say ok"}],
            },
        )
    assert resp.status_code == 502
    assert len(calls) == 2
