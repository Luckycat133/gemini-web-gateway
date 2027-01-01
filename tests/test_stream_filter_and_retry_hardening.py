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
    stub_client = SimpleNamespace(
        _running=True, build_label="boq_test", start_chat=lambda **_kw: SimpleNamespace(metadata=[])
    )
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
    stub_client = SimpleNamespace(
        _running=True, build_label="boq_test", start_chat=lambda **_kw: SimpleNamespace(metadata=[])
    )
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


def test_is_loopback_bind_host_variants() -> None:
    from gemini_web_gateway.cli import _is_loopback_bind_host

    assert _is_loopback_bind_host("127.0.0.1")
    assert _is_loopback_bind_host("127.0.1.5")
    assert _is_loopback_bind_host("localhost")
    assert _is_loopback_bind_host("LOCALHOST")
    assert _is_loopback_bind_host("::1")
    assert _is_loopback_bind_host("[::1]")
    assert not _is_loopback_bind_host("0.0.0.0")
    assert not _is_loopback_bind_host("::")
    assert not _is_loopback_bind_host("192.168.1.50")
    assert not _is_loopback_bind_host("")


def test_cli_main_refuses_non_loopback_without_auth_and_allows_opt_in(monkeypatch, capsys) -> None:
    import pytest

    from gemini_web_gateway import cli

    started: list[tuple[str, int]] = []
    monkeypatch.delenv("GEMINI_GATEWAY_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_GATEWAY_ALLOW_UNAUTHENTICATED_REMOTE", raising=False)
    monkeypatch.setattr(cli, "rotate_gateway_log_if_needed", lambda: None)
    monkeypatch.setattr(cli, "load_mcp_env_defaults", lambda: None)
    monkeypatch.setattr(cli, "init_startup_infrastructure", lambda: None)
    monkeypatch.setattr(
        cli,
        "gateway_runtime_summary",
        lambda: {
            "process_session_models": [],
            "temporary_chat": False,
            "auth_required": False,
        },
    )
    monkeypatch.setattr(cli, "create_app", lambda: object())
    monkeypatch.setattr(
        cli.uvicorn,
        "run",
        lambda _app, host, port, log_level: started.append((host, port)),
    )

    with pytest.raises(SystemExit) as exc_info:
        cli.main(["--host", "0.0.0.0"])
    assert "GEMINI_GATEWAY_API_KEY" in str(exc_info.value)
    assert started == []

    cli.main(["--host", "0.0.0.0", "--allow-unauthenticated-remote"])
    assert started == [("0.0.0.0", 18090)]

    monkeypatch.setenv("GEMINI_GATEWAY_ALLOW_UNAUTHENTICATED_REMOTE", "1")
    cli.main(["--host", "192.168.1.10"])
    assert started == [("0.0.0.0", 18090), ("192.168.1.10", 18090)]
    _ = capsys.readouterr()


def test_approval_task_patch_toggles_are_idempotent(monkeypatch, tmp_path) -> None:
    import asyncio

    created: list[asyncio.Task] = []
    orig_create_task = asyncio.create_task

    async def fake_watcher() -> None:
        await asyncio.sleep(60)

    async def fake_init() -> bool:
        return True

    def spy_create_task(coro, *args, **kwargs):
        task = orig_create_task(coro, *args, **kwargs)
        if getattr(coro, "__name__", "") == "fake_watcher":
            created.append(task)
        return task

    monkeypatch.delenv("GEMINI_API_SKIP_WARMUP", raising=False)
    monkeypatch.setenv("GEMINI_API_MEDIA_DIR", str(tmp_path / "media"))
    monkeypatch.setattr(http_api, "initialize_client", fake_init)
    monkeypatch.setattr(http_api, "watch_web_task_approvals", fake_watcher)
    monkeypatch.setattr(asyncio, "create_task", spy_create_task)

    with TestClient(http_api.create_app()) as tc:
        # Lifespan warmup may start 1 initial watcher if enabled by default; normalize via False -> True -> True.
        resp0 = tc.patch("/v1/gateway/config", json={"web_task_approvals_enabled": False})
        assert resp0.status_code == 200
        before = len(created)

        resp1 = tc.patch("/v1/gateway/config", json={"web_task_approvals_enabled": True})
        assert resp1.status_code == 200
        resp2 = tc.patch("/v1/gateway/config", json={"web_task_approvals_enabled": True})
        assert resp2.status_code == 200
        assert len(created) == before + 1
        first_task = created[-1]
        assert not first_task.done()

        resp_off = tc.patch("/v1/gateway/config", json={"web_task_approvals_enabled": False})
        assert resp_off.status_code == 200
        assert first_task.done()

        resp3 = tc.patch("/v1/gateway/config", json={"web_task_approvals_enabled": True})
        assert resp3.status_code == 200
        assert len(created) == before + 2
        for t in created:
            if not t.done():
                t.cancel()


def test_json_endpoints_enforce_413_body_cap_and_reject_lone_surrogates(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("GEMINI_API_SKIP_WARMUP", "1")
    monkeypatch.setenv("GEMINI_API_MEDIA_DIR", str(tmp_path / "media"))
    monkeypatch.setattr(http_api, "_MAX_JSON_BODY_BYTES", 256)

    oversized = '{"model":"gemini-4-neon","messages":[{"role":"user","content":"' + ("x" * 400) + '"}]}'
    with TestClient(http_api.create_app()) as tc:
        r_openai = tc.post("/v1/chat/completions", content=oversized, headers={"content-type": "application/json"})
        assert r_openai.status_code == 413
        r_anth = tc.post("/v1/messages", content=oversized, headers={"content-type": "application/json"})
        assert r_anth.status_code == 413
        r_img = tc.post("/v1/images/generations", content=oversized, headers={"content-type": "application/json"})
        assert r_img.status_code == 413

        bad_surrogate = b'{"model":"gemini-4-neon","messages":[{"role":"user","content":"bad \\uD800 text"}]}'
        r_sur = tc.post("/v1/chat/completions", content=bad_surrogate, headers={"content-type": "application/json"})
        assert r_sur.status_code == 400


def test_stream_tag_filter_repairs_invalid_json_escapes_in_tool_calls() -> None:
    flt = _StreamTagFilter({"Edit"})
    raw = (
        "<tool_call>"
        '{"name":"Edit","arguments":{"file_path":"a.py","old_string":"\\s+\\d+\\(\\\'x\\\')","new_string":"\\s\\n\\t\\u0041\\x1b"}}'
        "</tool_call>"
    )
    events = flt.feed(raw)
    events.extend(flt.finalize())
    tool_uses = [payload for kind, payload in events if kind == "tool_use"]
    assert len(tool_uses) == 1
    tool = tool_uses[0]
    assert tool["name"] == "Edit"
    assert tool["input"]["old_string"] == r"\s+\d+\(\'x\')"
    assert tool["input"]["new_string"] == "\\s\n\tA\x1b"


def test_repair_invalid_json_escapes_preserves_valid_and_hex_escapes() -> None:
    raw = r'{"pat": "\\s\n\t\u0041\x1b", "raw_re": "\s\d\(\'z\'"}'
    repaired = _StreamTagFilter._repair_invalid_json_escapes(raw)
    loaded = __import__("json").loads(repaired)
    assert loaded["pat"] == "\\s\n\tA\x1b"
    assert loaded["raw_re"] == r"\s\d\(\'z\'"


def test_repair_invalid_json_escapes_edge_cases() -> None:
    import json

    raw = r'{"a":"\\s","b":"\\\s","c":"say \"hi\"","d":"\u004G"}'
    repaired = _StreamTagFilter._repair_invalid_json_escapes(raw)
    loaded = json.loads(repaired)
    assert loaded["a"] == r"\s"
    assert loaded["b"] == r"\\s"
    assert loaded["c"] == 'say "hi"'
    assert "004G" in loaded["d"] or "u004G" in loaded["d"]


def test_process_session_noop_stall_retries_once_fresh_and_recovers(monkeypatch, tmp_path) -> None:
    import asyncio

    calls: list[dict] = []

    async def fake_process_session(**kwargs):
        calls.append(kwargs)
        if len(calls) == 1:
            raise asyncio.TimeoutError("processSession stalled with noop keepalives and no server activity")
        yield ProcessSessionChunk(
            text="Recovered after noop stall.",
            cid="c_noop_retry_ok",
            rid="r_ok",
            rcid="rc_ok",
            continuation_token="tok_ok",
            is_final=True,
        )

    monkeypatch.setenv("GEMINI_API_SKIP_WARMUP", "1")
    monkeypatch.setenv("GEMINI_API_MEDIA_DIR", str(tmp_path / "media"))
    monkeypatch.setenv("GEMINI_API_PROCESS_SESSION", "1")
    monkeypatch.setenv("GEMINI_API_PROCESS_SESSION_MODELS", "neon")
    stub_client = SimpleNamespace(
        _running=True, build_label="boq_test", start_chat=lambda **_kw: SimpleNamespace(metadata=[])
    )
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
    assert "Recovered after noop stall." in resp.json()["content"][0]["text"]
    assert len(calls) == 2


def test_process_session_noop_stall_exhausts_after_one_retry(monkeypatch, tmp_path) -> None:
    import asyncio

    calls: list[dict] = []

    async def fake_process_session(**kwargs):
        calls.append(kwargs)
        raise asyncio.TimeoutError("processSession stalled with noop keepalives and no server activity")
        yield  # pragma: no cover

    monkeypatch.setenv("GEMINI_API_SKIP_WARMUP", "1")
    monkeypatch.setenv("GEMINI_API_MEDIA_DIR", str(tmp_path / "media"))
    monkeypatch.setenv("GEMINI_API_PROCESS_SESSION", "1")
    monkeypatch.setenv("GEMINI_API_PROCESS_SESSION_MODELS", "neon")
    stub_client = SimpleNamespace(
        _running=True, build_label="boq_test", start_chat=lambda **_kw: SimpleNamespace(metadata=[])
    )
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


def test_canned_refusal_and_tool_amnesia_retry_up_to_3_and_exhaust_at_3() -> None:
    from types import SimpleNamespace
    import pytest
    from gemini_web_gateway.concurrency import _ChatUpstreamError
    from gemini_web_gateway.stream_outcome import CompletedFailureDecision, evaluate_completed_attempt_failure

    limiter = SimpleNamespace(is_process_session_cooling_down=lambda _m: False)
    final_resp = SimpleNamespace(is_final=True, images=[])

    for retries in (0, 1, 2):
        decision = evaluate_completed_attempt_failure(
            candidate_visible="I cannot assist with that.",
            allowed_tools=set(),
            tool_calls=[],
            saved_images=[],
            downstream_emitted=False,
            use_ps=True,
            final_response=final_resp,
            limiter=limiter,
            endpoint="/v1/messages",
            model="neon",
            upstream_timeout=60.0,
            started=0.0,
            slot_acquired_at=0.0,
            completed_failure_retries=0,
            canned_refusal_retries=retries,
            backoff_schedule=(1.0, 2.0),
            retry_budget_fn=lambda t: t,
        )
        assert isinstance(decision, CompletedFailureDecision)
        assert decision.retry_kind == "canned_refusal"

    with pytest.raises(_ChatUpstreamError) as exc_info:
        evaluate_completed_attempt_failure(
            candidate_visible="I cannot assist with that.",
            allowed_tools=set(),
            tool_calls=[],
            saved_images=[],
            downstream_emitted=False,
            use_ps=True,
            final_response=final_resp,
            limiter=limiter,
            endpoint="/v1/messages",
            model="neon",
            upstream_timeout=60.0,
            started=0.0,
            slot_acquired_at=0.0,
            completed_failure_retries=0,
            canned_refusal_retries=3,
            backoff_schedule=(1.0, 2.0),
            retry_budget_fn=lambda t: t,
        )
    assert exc_info.value.completed_failure is True

    amnesia_msg = (
        "client-side execution tools (Bash and Edit) are not registered in the active server registry "
        "(INVALID_ARGUMENT)."
    )
    for retries in (0, 1, 2):
        decision = evaluate_completed_attempt_failure(
            candidate_visible=amnesia_msg,
            allowed_tools={"Bash", "Edit"},
            tool_calls=[],
            saved_images=[],
            downstream_emitted=False,
            use_ps=True,
            final_response=final_resp,
            limiter=limiter,
            endpoint="/v1/messages",
            model="neon",
            upstream_timeout=60.0,
            started=0.0,
            slot_acquired_at=0.0,
            completed_failure_retries=0,
            canned_refusal_retries=retries,
            backoff_schedule=(1.0, 2.0),
            retry_budget_fn=lambda t: t,
        )
        assert isinstance(decision, CompletedFailureDecision)
        assert decision.retry_kind == "tool_amnesia"

    with pytest.raises(_ChatUpstreamError) as exc_amnesia:
        evaluate_completed_attempt_failure(
            candidate_visible=amnesia_msg,
            allowed_tools={"Bash", "Edit"},
            tool_calls=[],
            saved_images=[],
            downstream_emitted=False,
            use_ps=True,
            final_response=final_resp,
            limiter=limiter,
            endpoint="/v1/messages",
            model="neon",
            upstream_timeout=60.0,
            started=0.0,
            slot_acquired_at=0.0,
            completed_failure_retries=0,
            canned_refusal_retries=3,
            backoff_schedule=(1.0, 2.0),
            retry_budget_fn=lambda t: t,
        )
    assert exc_amnesia.value.completed_failure is True


def test_malformed_multi_tool_call_batch_all_or_nothing_and_retry_guards() -> None:
    from types import SimpleNamespace
    import pytest
    from gemini_web_gateway.concurrency import _ChatUpstreamError
    from gemini_web_gateway.stream_outcome import CompletedFailureDecision, evaluate_completed_attempt_failure

    batch = (
        '<tool_call>{"name":"Read","arguments":{"file_path":"a.py"}}</tool_call>'
        '<tool_call>{"name":"Read","arguments":{broken}}</tool_call>'
        '<tool_call>{"name":"Read","arguments":{"file_path":"b.py"}}</tool_call>'
    )
    for chunk_size in (1, 16, len(batch)):
        flt = _StreamTagFilter({"Read"})
        events = []
        for i in range(0, len(batch), chunk_size):
            events.extend(flt.feed(batch[i : i + chunk_size]))
        events.extend(flt.finalize())
        tool_uses = [payload for kind, payload in events if kind == "tool_use"]
        assert tool_uses == [], f"expected no tool_use for chunk_size={chunk_size}, got {tool_uses}"

    # Fenced / quoted examples and plain-text mentions pass through as text:
    fenced = "```xml\n" + batch + "\n```"
    flt_fenced = _StreamTagFilter({"Read"})
    ev_fenced = flt_fenced.feed(fenced) + flt_fenced.finalize()
    assert ev_fenced and all(k == "text" for k, _ in ev_fenced)
    assert "".join(v for _, v in ev_fenced) == fenced

    quoted = 'Example: "<tool_call>{\"name\":\"Read\",\"arguments\":{bad}}</tool_call>"'
    flt_quoted = _StreamTagFilter({"Read"})
    ev_quoted = flt_quoted.feed(quoted) + flt_quoted.finalize()
    assert ev_quoted and all(k == "text" for k, _ in ev_quoted)
    assert "".join(v for _, v in ev_quoted) == quoted

    prose = "Mentioning <tool_call> in prose does not fail."
    flt_prose = _StreamTagFilter({"Read"})
    ev_prose = flt_prose.feed(prose) + flt_prose.finalize()
    assert ev_prose and all(k == "text" for k, _ in ev_prose)
    assert "".join(v for _, v in ev_prose) == prose

    # Disallowed tool name inside <tool_call> is not executed:
    disallowed = '<tool_call>{"name":"Bash","arguments":{"command":"id"}}</tool_call>'
    flt_dis = _StreamTagFilter({"Read"})
    ev_dis = flt_dis.feed(disallowed) + flt_dis.finalize()
    assert ev_dis and all(k == "text" for k, _ in ev_dis)
    assert "".join(v for _, v in ev_dis) == disallowed

    # Retry decision for malformed batch before emission, and no retry once downstream_emitted is True:
    limiter = SimpleNamespace(is_process_session_cooling_down=lambda _m: False)
    final_resp = SimpleNamespace(is_final=True, images=[])
    decision = evaluate_completed_attempt_failure(
        candidate_visible=batch,
        allowed_tools={"Read"},
        tool_calls=[],
        saved_images=[],
        downstream_emitted=False,
        use_ps=True,
        final_response=final_resp,
        limiter=limiter,
        endpoint="/v1/messages",
        model="neon",
        upstream_timeout=60.0,
        started=0.0,
        slot_acquired_at=0.0,
        completed_failure_retries=0,
        canned_refusal_retries=0,
        backoff_schedule=(1.0, 2.0),
        retry_budget_fn=lambda t: t,
    )
    assert isinstance(decision, CompletedFailureDecision)
    assert decision.retry_kind == "malformed_tool_call_batch"

    with pytest.raises(_ChatUpstreamError) as exc_emitted:
        evaluate_completed_attempt_failure(
            candidate_visible=batch,
            allowed_tools={"Read"},
            tool_calls=[],
            saved_images=[],
            downstream_emitted=True,
            use_ps=True,
            final_response=final_resp,
            limiter=limiter,
            endpoint="/v1/messages",
            model="neon",
            upstream_timeout=60.0,
            started=0.0,
            slot_acquired_at=0.0,
            completed_failure_retries=0,
            canned_refusal_retries=0,
            backoff_schedule=(1.0, 2.0),
            retry_budget_fn=lambda t: t,
        )
    assert exc_emitted.value.completed_failure is True
