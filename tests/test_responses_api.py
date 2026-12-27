"""Offline unit tests for OpenAI Responses API and root-path route aliases."""

from __future__ import annotations

import json
from typing import Any

from starlette.testclient import TestClient

import gemini_web_gateway.http_api as http_api


def _parse_sse_events(raw_text: str) -> list[tuple[str, Any]]:
    events: list[tuple[str, Any]] = []
    current_event = "message"
    data_lines: list[str] = []
    for line in raw_text.splitlines():
        if line.startswith("event: "):
            current_event = line[len("event: ") :].strip()
        elif line.startswith("data: "):
            data_lines.append(line[len("data: ") :])
        elif line == "":
            if data_lines:
                joined = "\n".join(data_lines)
                try:
                    parsed = json.loads(joined)
                except json.JSONDecodeError:
                    parsed = joined
                events.append((current_event, parsed))
                current_event = "message"
                data_lines = []
    if data_lines:
        joined = "\n".join(data_lines)
        try:
            parsed = json.loads(joined)
        except json.JSONDecodeError:
            parsed = joined
        events.append((current_event, parsed))
    return events


def _fake_exec_factory(captured: list[dict[str, Any]], scripted_events: list[tuple[str, Any]]):
    async def _fake_execute_gemini_stream(**kwargs: Any):
        captured.append(kwargs)

        async def _gen():
            for kind, payload in scripted_events:
                yield kind, payload
            yield (
                "done",
                {
                    "chat_id": "chat_resp_test_1",
                    "text": "".join(p for k, p in scripted_events if k == "text"),
                    "thinking": "".join(p for k, p in scripted_events if k == "thinking"),
                    "tool_calls": [p for k, p in scripted_events if k == "tool_use"],
                },
            )

        return True, "chat_resp_test_1", 12, _gen()

    return _fake_execute_gemini_stream


def test_responses_non_streaming_and_root_alias(monkeypatch) -> None:
    captured: list[dict[str, Any]] = []
    scripted = [
        ("thinking", "Checking requirements."),
        ("text", "Hello from Responses API."),
    ]
    monkeypatch.setattr(http_api, "_execute_gemini_stream", _fake_exec_factory(captured, scripted))

    app = http_api.create_app()
    client = TestClient(app)

    payload = {
        "model": "gemini-4-helium",
        "instructions": "Be concise.",
        "input": "Say hi",
        "reasoning": {"effort": "high"},
        "max_output_tokens": 256,
        "store": False,
        "metadata": {"source": "codex"},
    }

    res_v1 = client.post("/v1/responses", json=payload)
    assert res_v1.status_code == 200
    data_v1 = res_v1.json()
    assert data_v1["object"] == "response"
    assert data_v1["id"].startswith("resp_")
    assert data_v1["status"] == "completed"
    assert data_v1["output_text"] == "Hello from Responses API."
    assert data_v1["usage"]["input_tokens"] > 0
    assert data_v1["usage"]["output_tokens"] > 0
    assert data_v1["usage"]["input_tokens_details"]["cached_tokens"] == min(12, data_v1["usage"]["input_tokens"])
    assert data_v1["usage"]["output_tokens_details"]["reasoning_tokens"] > 0
    output_types = [item["type"] for item in data_v1["output"]]
    assert "reasoning" in output_types
    assert "message" in output_types
    assert captured[-1]["effective_system"] == "Be concise."
    assert captured[-1]["thinking_level"] == "high"

    res_root = client.post("/responses", json={"model": "gemini-4-helium", "input": "Alias check"})
    assert res_root.status_code == 200
    assert res_root.json()["output_text"] == "Hello from Responses API."


def test_telemetry_ttft_record_and_stats_snapshot() -> None:
    from gemini_web_gateway.telemetry import GatewayTelemetry, RequestRecord

    tel = GatewayTelemetry()
    snap_empty = tel.stats_snapshot()
    assert snap_empty["totals"]["avg_ttft_ms"] is None

    rec_none = RequestRecord(
        id="r1",
        timestamp=1.0,
        endpoint="/v1/responses",
        model="gemini-4-helium",
        thinking_level="low",
        transport="stream_generate",
        temporary=False,
        sticky_hit=False,
        tools_count=0,
        tool_calls_count=0,
        input_tokens_est=10,
        output_tokens_est=5,
        cached_tokens_est=0,
        wait_ms=1,
        elapsed_ms=20,
        status="error",
        ttft_ms=None,
    )
    assert rec_none.to_dict()["ttft_ms"] is None
    tel.record(rec_none)
    assert tel.stats_snapshot()["totals"]["avg_ttft_ms"] is None

    rec_ok = RequestRecord(
        id="r2",
        timestamp=2.0,
        endpoint="/v1/responses",
        model="gemini-4-helium",
        thinking_level="low",
        transport="stream_generate",
        temporary=False,
        sticky_hit=True,
        tools_count=0,
        tool_calls_count=0,
        input_tokens_est=10,
        output_tokens_est=5,
        cached_tokens_est=5,
        wait_ms=1,
        elapsed_ms=50,
        status="ok",
        ttft_ms=12,
    )
    assert rec_ok.to_dict()["ttft_ms"] == 12
    tel.record(rec_ok)
    snap = tel.stats_snapshot()
    assert snap["totals"]["total_ttft_ms"] == 12
    assert snap["totals"]["ttft_samples"] == 1
    assert snap["totals"]["avg_ttft_ms"] == 12


def test_responses_streaming_sse_with_text_and_tool_call(monkeypatch) -> None:
    captured: list[dict[str, Any]] = []
    scripted = [
        ("thinking", "Planning call."),
        ("text", "Running tool."),
        ("tool_use", {"id": "call_abc123", "name": "shell", "input": {"cmd": "pwd"}}),
    ]
    monkeypatch.setattr(http_api, "_execute_gemini_stream", _fake_exec_factory(captured, scripted))

    app = http_api.create_app()
    client = TestClient(app)

    with client.stream(
        "POST",
        "/v1/responses",
        json={
            "model": "gemini-4-helium",
            "stream": True,
            "input": "Run pwd",
            "tools": [
                {
                    "type": "function",
                    "name": "shell",
                    "description": "Run shell command",
                    "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}}},
                }
            ],
            "tool_choice": {"type": "function", "name": "shell"},
        },
    ) as resp:
        assert resp.status_code == 200
        raw = resp.read().decode("utf-8")

    events = _parse_sse_events(raw)
    event_names = [name for name, _ in events]
    assert event_names[0] == "response.created"
    assert event_names[1] == "response.in_progress"
    assert "response.reasoning_summary_text.delta" in event_names
    assert "response.output_text.delta" in event_names
    assert "response.function_call_arguments.delta" in event_names
    assert "response.function_call_arguments.done" in event_names
    assert event_names[-1] == "response.completed"

    seqs = [
        payload["sequence_number"]
        for _, payload in events
        if isinstance(payload, dict) and "sequence_number" in payload
    ]
    assert seqs == list(range(len(seqs)))

    completed_resp = events[-1][1]["response"]
    assert completed_resp["status"] == "completed"
    fc_items = [item for item in completed_resp["output"] if item["type"] == "function_call"]
    assert len(fc_items) == 1
    assert fc_items[0]["call_id"] == "call_abc123"
    assert fc_items[0]["name"] == "shell"
    assert json.loads(fc_items[0]["arguments"]) == {"cmd": "pwd"}


def test_responses_function_call_roundtrip_and_nested_tools(monkeypatch) -> None:
    captured: list[dict[str, Any]] = []
    scripted = [("text", "/workspace/repo")]
    monkeypatch.setattr(http_api, "_execute_gemini_stream", _fake_exec_factory(captured, scripted))

    app = http_api.create_app()
    client = TestClient(app)

    res = client.post(
        "/v1/responses",
        json={
            "model": "gemini-4-helium",
            "input": [
                {"type": "message", "role": "developer", "content": [{"type": "input_text", "text": "Dev rule"}]},
                {"type": "message", "role": "user", "content": "Where am I?"},
                {
                    "type": "function_call",
                    "call_id": "call_1",
                    "name": "shell",
                    "arguments": '{"cmd": "pwd"}',
                },
                {
                    "type": "function_call_output",
                    "call_id": "call_1",
                    "output": [{"type": "output_text", "text": "/workspace/repo"}],
                },
            ],
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "shell",
                        "description": "Nested tool schema",
                        "parameters": {"type": "object"},
                    },
                }
            ],
        },
    )
    assert res.status_code == 200
    assert res.json()["output_text"] == "/workspace/repo"

    call_kwargs = captured[-1]
    assert "Dev rule" in call_kwargs["effective_system"]
    assert "shell" in call_kwargs["effective_system"]
    joined_msgs = "\n".join(m.text for m in call_kwargs["messages"])
    assert "[tool_use:shell]" in joined_msgs
    assert "[tool_result:call_1] /workspace/repo" in joined_msgs


def test_responses_validation_and_stream_failure(monkeypatch) -> None:
    app = http_api.create_app()
    client = TestClient(app)

    bad = client.post("/v1/responses", json={"model": "gemini-4-helium", "input": ""})
    assert bad.status_code == 400

    async def _failing_stream(**kwargs: Any):
        async def _gen():
            yield "text", "partial"
            raise RuntimeError("upstream boom")

        return False, None, 0, _gen()

    monkeypatch.setattr(http_api, "_execute_gemini_stream", _failing_stream)
    with client.stream(
        "POST", "/v1/responses", json={"model": "gemini-4-helium", "stream": True, "input": "hi"}
    ) as resp:
        assert resp.status_code == 200
        events = _parse_sse_events(resp.read().decode("utf-8"))

    assert events[-1][0] == "response.failed"
    assert events[-1][1]["response"]["status"] == "failed"
    stats_res = client.get("/v1/gateway/stats")
    assert stats_res.status_code == 200
    assert stats_res.json()["totals"]["requests_failed"] >= 1


def test_root_path_aliases_for_chat_messages_and_models(monkeypatch) -> None:
    captured: list[dict[str, Any]] = []
    scripted = [("text", "ok")]
    monkeypatch.setattr(http_api, "_execute_gemini_stream", _fake_exec_factory(captured, scripted))

    app = http_api.create_app()
    client = TestClient(app)

    chat_res = client.post(
        "/chat/completions",
        json={"model": "gemini-4-helium", "messages": [{"role": "user", "content": "hi"}]},
    )
    assert chat_res.status_code == 200
    assert chat_res.json()["object"] == "chat.completion"

    count_res = client.post(
        "/messages/count_tokens",
        json={"model": "gemini-4-helium", "messages": [{"role": "user", "content": "hi"}]},
    )
    assert count_res.status_code == 200
    assert count_res.json()["input_tokens"] >= 1

    msg_res = client.post(
        "/messages",
        json={"model": "gemini-4-helium", "max_tokens": 64, "messages": [{"role": "user", "content": "hi"}]},
    )
    assert msg_res.status_code == 200
    assert msg_res.json()["type"] == "message"

    models_res = client.get("/models")
    assert models_res.status_code == 200
    assert models_res.json()["object"] == "list"

    model_res = client.get("/models/gemini-4-helium")
    assert model_res.status_code == 200
    assert model_res.json()["id"] == "gemini-4-helium"

    codex_models_res = client.get("/v1/models?client_version=0.180.0")
    assert codex_models_res.status_code == 200
    codex_payload = codex_models_res.json()
    assert "models" in codex_payload
    slugs = [m["slug"] for m in codex_payload["models"]]
    assert "gemini-4-neon" in slugs
    assert "gemini-4-helium" in slugs
    assert all(m["visibility"] == "list" and m["supported_in_api"] is True for m in codex_payload["models"])

    codex_root_res = client.get("/models?client_version=0.180.0")
    assert codex_root_res.status_code == 200
    assert "models" in codex_root_res.json()
    assert all(m["apply_patch_tool_type"] == "function" for m in codex_root_res.json()["models"])


def test_responses_tool_choice_none_required_and_forced_function(monkeypatch) -> None:
    captured: list[dict[str, Any]] = []
    monkeypatch.setattr(http_api, "_execute_gemini_stream", _fake_exec_factory(captured, [("text", "ok")]))
    app = http_api.create_app()
    client = TestClient(app)

    tools = [
        {"type": "function", "name": "alpha", "description": "A", "parameters": {"type": "object"}},
        {"type": "function", "name": "beta", "description": "B", "parameters": {"type": "object"}},
        {"type": "custom", "name": "apply_patch", "description": "Patch files"},
    ]

    # tool_choice="none" strips tools from effective_system and allowed_tools
    res_none = client.post(
        "/v1/responses", json={"model": "gemini-4-helium", "input": "hi", "tools": tools, "tool_choice": "none"}
    )
    assert res_none.status_code == 200
    assert captured[-1]["allowed_tools"] == set()
    assert "Output Protocol" not in captured[-1]["effective_system"]

    # tool_choice="required" emits "at least one `<tool_call>`" requirement and keeps custom tools
    res_req = client.post(
        "/v1/responses", json={"model": "gemini-4-helium", "input": "hi", "tools": tools, "tool_choice": "required"}
    )
    assert res_req.status_code == 200
    assert "apply_patch" in captured[-1]["allowed_tools"]
    assert "Output at least one `<tool_call>`" in captured[-1]["effective_system"]

    # Forced function emits `tool:<name>` requirement and filters allowed_tools
    res_forced = client.post(
        "/v1/responses",
        json={
            "model": "gemini-4-helium",
            "input": "hi",
            "tools": tools,
            "tool_choice": {"type": "function", "name": "beta"},
        },
    )
    assert res_forced.status_code == 200
    assert captured[-1]["allowed_tools"] == {"beta"}
    assert "Output a `<tool_call>` block for `beta`" in captured[-1]["effective_system"]


def test_responses_sticky_fingerprint_matches_parse_message_and_base64_image(monkeypatch) -> None:
    import base64
    from gemini_web_gateway.protocol import _parse_message
    from gemini_web_gateway.routes_responses import _parse_responses_input

    tiny_png = base64.b64encode(b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR").decode("ascii")
    body = {
        "instructions": "Sys",
        "input": [
            {
                "type": "message",
                "role": "user",
                "content": [
                    {"type": "input_text", "text": "See img"},
                    {"type": "input_image", "image_url": f"data:image/png;base64,{tiny_png}"},
                ],
            },
            {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "Checking."}]},
            {"type": "function_call", "call_id": "call_1", "name": "shell", "arguments": '{"cmd":"ls"}'},
            {"type": "function_call_output", "call_id": "call_1", "output": {"exit_code": 0}},
            {"type": "message", "role": "developer", "content": "Mid-turn reminder"},
        ],
    }
    sys_text, msgs = _parse_responses_input(body)
    # Leading instructions only — mid-conversation developer stays in turn list
    assert sys_text == "Sys"
    assert len(msgs) == 4
    # Image decoded as binary attachment, NOT dumped as base64 text
    assert len(msgs[0].attachments) == 1
    assert "data:image/png" not in msgs[0].text
    assert msgs[0].user_text == "See img"
    # Assistant text + function_call coalesced and matches _parse_message fingerprint identically
    expected_assistant = _parse_message(
        {
            "role": "assistant",
            "content": [
                {"type": "text", "text": "Checking."},
                {"type": "tool_use", "name": "shell", "input": {"cmd": "ls"}},
            ],
        }
    )
    assert msgs[1].fingerprint == expected_assistant.fingerprint
    # Mapping function_call_output serialized as JSON (and multi-key dicts with "text" preserve sibling fields)
    assert '{"exit_code": 0}' in msgs[2].text
    assert msgs[3].role == "system"

    _, msgs_multi = _parse_responses_input(
        {"input": [{"type": "function_call_output", "call_id": "call_2", "output": {"text": "ok", "exit_code": 1}}]}
    )
    assert '"exit_code": 1' in msgs_multi[0].text and '"text": "ok"' in msgs_multi[0].text


def test_responses_streaming_item_ids_match_completed_and_interleaved_events(monkeypatch) -> None:
    captured: list[dict[str, Any]] = []
    scripted = [
        ("thinking", "Step 1."),
        ("text", "First part."),
        ("tool_use", {"id": "", "name": "shell", "input": {"cmd": "pwd"}}),
        ("text", "Second part."),
    ]
    monkeypatch.setattr(http_api, "_execute_gemini_stream", _fake_exec_factory(captured, scripted))
    app = http_api.create_app()
    client = TestClient(app)

    with client.stream(
        "POST", "/v1/responses", json={"model": "gemini-4-helium", "stream": True, "input": "hi"}
    ) as resp:
        assert resp.status_code == 200
        events = _parse_sse_events(resp.read().decode("utf-8"))

    names = [n for n, _ in events]
    assert "response.reasoning_summary_part.added" in names
    assert "response.reasoning_summary_part.done" in names

    done_items = [p["item"] for n, p in events if n == "response.output_item.done"]
    completed_items = events[-1][1]["response"]["output"]
    # Exact 1:1 ID, call_id, and content parity between streamed items and response.completed
    assert completed_items == done_items
    msg_items = [i for i in completed_items if i["type"] == "message"]
    assert len(msg_items) == 2
    assert msg_items[0]["id"] != msg_items[1]["id"]
    assert msg_items[0]["content"][0]["text"] == "First part."
    assert msg_items[1]["content"][0]["text"] == "Second part."

    # Empty stream should not fabricate an un-emitted message item
    monkeypatch.setattr(http_api, "_execute_gemini_stream", _fake_exec_factory(captured, []))
    with client.stream(
        "POST", "/v1/responses", json={"model": "gemini-4-helium", "stream": True, "input": "hi"}
    ) as resp2:
        events2 = _parse_sse_events(resp2.read().decode("utf-8"))
    assert events2[-1][1]["response"]["output"] == []


def test_tool_amnesia_detects_declared_tool_and_local_tool_execution_refusals() -> None:
    from gemini_web_gateway.refusal_detector import _is_tool_amnesia_refusal

    reply_declared = (
        "I don't have access to a `get_magic_code` tool, so I can't emit a call for it "
        "or retrieve the code for room `alpha`."
    )
    assert _is_tool_amnesia_refusal(reply_declared, allowed_tools={"get_magic_code"}) is True
    assert _is_tool_amnesia_refusal(reply_declared, allowed_tools={"other_tool"}) is False

    reply_local_exec = (
        "No files were modified on disk in this session because local tool execution "
        "(`Edit`/`Write`/`Bash`) was unavailable in the response loop."
    )
    assert _is_tool_amnesia_refusal(reply_local_exec, allowed_tools={"Edit", "Write", "Bash"}) is True

    reply_schema_not_exposed = (
        "I cannot directly inspect or edit the files in `/workspace/gemini-web-gateway` "
        "here because the client-side tool declarations (`Read`, `Edit`, `Write`, `Bash`) are not exposed "
        "in this environment's callable tool schema."
    )
    assert _is_tool_amnesia_refusal(reply_schema_not_exposed, allowed_tools={"Read", "Edit", "Write", "Bash"}) is True


def test_forced_tool_choice_deterministically_retries_on_zero_tool_calls() -> None:
    from types import SimpleNamespace
    from gemini_web_gateway.concurrency import _ConcurrencyLimiter
    from gemini_web_gateway.stream_outcome import evaluate_completed_attempt_failure

    limiter = _ConcurrencyLimiter(max_concurrent=2)
    decision = evaluate_completed_attempt_failure(
        candidate_visible="Here is a plain text plan instead of calling any tool.",
        allowed_tools={"shell"},
        tool_calls=[],
        saved_images=[],
        downstream_emitted=False,
        use_ps=True,
        final_response=SimpleNamespace(is_final=True, images=[]),
        limiter=limiter,
        endpoint="/v1/responses",
        model="neon",
        upstream_timeout=60.0,
        started=0.0,
        slot_acquired_at=0.0,
        completed_failure_retries=0,
        canned_refusal_retries=0,
        backoff_schedule=(1.0,),
        retry_budget_fn=lambda _t: 60.0,
        require_tool_call=True,
    )
    assert decision is not None
    assert decision.retry_kind == "tool_amnesia"


def test_build_live_advertised_models_filters_by_account_tier() -> None:
    from types import SimpleNamespace
    from gemini_webapi.constants import AccountStatus
    from gemini_web_gateway.models_catalog import build_live_advertised_models

    def _client(tier_id: int, label: str):
        return SimpleNamespace(
            account_status=AccountStatus.AVAILABLE,
            usage_info={"tier": {"id": tier_id, "label": label}},
            _running=False,
        )

    free_ids = [m["id"] for m in build_live_advertised_models(_client(1, "FREE"))]
    assert free_ids == ["gemini-4-auto"]

    pro_ids = [m["id"] for m in build_live_advertised_models(_client(2, "PRO"))]
    assert "gemini-4-neon" in pro_ids
    assert "gemini-4-carbon" not in pro_ids

    ultra_ids = [m["id"] for m in build_live_advertised_models(_client(3, "ULTRA"))]
    assert set(ultra_ids) >= {"gemini-4-auto", "gemini-4-helium", "gemini-4-neon", "gemini-4-carbon"}


def test_stream_filter_recovers_fenced_json_and_native_dsl_for_allowed_tools_only() -> None:
    from gemini_web_gateway.stream_filter import _StreamTagFilter

    # 1. Fenced JSON matching an allowed tool is recovered as tool_use
    f1 = _StreamTagFilter(allowed_tools={"Read"})
    events1 = f1.feed('```json\n{"name": "Read", "arguments": {"path": "README.md"}}\n```') + f1.finalize()
    tool_events1 = [p for k, p in events1 if k == "tool_use"]
    assert len(tool_events1) == 1
    assert tool_events1[0]["name"] == "Read"
    assert tool_events1[0]["input"] == {"path": "README.md"}

    # 2. Normal JSON code block (not an allowed tool) remains untouched as text
    f2 = _StreamTagFilter(allowed_tools={"Read"})
    events2 = f2.feed('```json\n{"name": "demo-app", "version": "1.0.0"}\n```') + f2.finalize()
    assert not any(k == "tool_use" for k, _ in events2)

    # 3. Leaked native `call:default_api:<allowed_tool>{...}` with trailing text is recovered cleanly
    f3 = _StreamTagFilter(allowed_tools={"Bash"})
    events3 = f3.feed('call:default_api:Bash{"command": "pwd"} done') + f3.finalize()
    tool_events3 = [p for k, p in events3 if k == "tool_use"]
    assert len(tool_events3) == 1
    assert tool_events3[0]["name"] == "Bash"
    assert tool_events3[0]["input"] == {"command": "pwd"}


def test_stream_filter_parses_multi_object_ndjson_and_array_inside_single_tool_call_and_strips_stop_tag() -> None:
    from gemini_web_gateway.stream_filter import _StreamTagFilter

    # 1. NDJSON multiple tool objects inside one <tool_call>...</tool_call> followed by <STOP_AFTER_TOOL_USE>
    ndjson_payload = (
        "<tool_call>\n"
        '{"name": "Edit", "arguments": {"file_path": "a.py", "old_string": "x", "new_string": "y"}}\n'
        '{"name": "Edit", "arguments": {"file_path": "b.py", "old_string": "1", "new_string": "2"}}\n'
        "</tool_call><STOP_AFTER_TOOL_USE>"
    )
    f1 = _StreamTagFilter(allowed_tools={"Edit", "Read"})
    events1 = f1.feed(ndjson_payload) + f1.finalize()
    tool_events1 = [p for k, p in events1 if k == "tool_use"]
    assert [t["input"]["file_path"] for t in tool_events1] == ["a.py", "b.py"]
    assert not any(k == "text" for k, _ in events1)

    # 2. JSON array of tool calls inside one <tool_call>...</tool_call>
    arr_payload = (
        "<tool_call>\n"
        '[{"name": "Read", "arguments": {"file_path": "a.py"}}, {"name": "Read", "arguments": {"file_path": "b.py"}}]\n'
        "</tool_call>"
    )
    f2 = _StreamTagFilter(allowed_tools={"Read"})
    events2 = f2.feed(arr_payload) + f2.finalize()
    tool_events2 = [p for k, p in events2 if k == "tool_use"]
    assert [t["input"]["file_path"] for t in tool_events2] == ["a.py", "b.py"]

    # 3. Unknown tool name inside multi-object block is rejected cleanly
    f3 = _StreamTagFilter(allowed_tools={"Read"})
    events3 = (
        f3.feed('<tool_call>\n{"name": "Read", "arguments": {}}\n{"name": "NotAllowed", "arguments": {}}\n</tool_call>')
        + f3.finalize()
    )
    assert not any(k == "tool_use" for k, _ in events3)


def test_tool_amnesia_detects_native_invalid_argument_zh_leaks_and_late_scan_full() -> None:
    from gemini_web_gateway.refusal_detector import _is_tool_amnesia_refusal

    allowed = {"Bash", "Read", "Edit", "Write"}
    assert _is_tool_amnesia_refusal(
        "本轮未能执行任何操作：The following function call(s) are invalid and do not exist: Bash, Read. (INVALID_ARGUMENT)",
        allowed_tools=allowed,
    )
    assert _is_tool_amnesia_refusal(
        "当前工具运行时仅返回 Bash / Read 的 INVALID_ARGUMENT 错误（未注册或不可调用）。",
        allowed_tools=allowed,
    )
    assert _is_tool_amnesia_refusal(
        "当前会话仅提供 NotebookLM 管理工具与 retriever 工具，未加载本地文件系统读写或终端执行工具。",
        allowed_tools=allowed,
    )
    late_reply = (
        "Summary of findings. " * 70
    ) + "\nIn this environment, file-editing tools (Edit/Write/Bash) were not available to apply the patch directly."
    assert not _is_tool_amnesia_refusal(late_reply, allowed_tools=allowed, scan_full=False)
    assert _is_tool_amnesia_refusal(late_reply, allowed_tools=allowed, scan_full=True)
    # Normal prose with no refusal stays False
    assert not _is_tool_amnesia_refusal(
        "All 281 unit tests passed cleanly in 40 seconds.", allowed_tools=allowed, scan_full=True
    )


def test_responses_custom_tool_call_and_namespace_expansion(monkeypatch) -> None:
    from starlette.testclient import TestClient
    from gemini_web_gateway import http_api
    from gemini_web_gateway.responses_protocol import (
        _build_responses_output,
        _extract_custom_tool_names,
        _extract_responses_tools,
        _format_custom_tool_input_str,
    )

    body = {
        "model": "gemini-4-neon",
        "input": "patch a file",
        "tools": [
            {
                "type": "namespace",
                "name": "workspace",
                "tools": [
                    {
                        "type": "function",
                        "name": "exec_command",
                        "description": "Run shell command",
                        "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}}},
                    },
                    {
                        "type": "custom",
                        "name": "apply_patch",
                        "description": "Apply a unified patch",
                    },
                ],
            },
            {
                "type": "custom",
                "name": "top_level_patch",
                "description": "Top-level custom tool",
            },
        ],
    }

    tools, _choice = _extract_responses_tools(body)
    assert [t["name"] for t in tools] == ["exec_command", "apply_patch", "top_level_patch"]
    custom_names = _extract_custom_tool_names(body)
    assert custom_names == {"apply_patch", "top_level_patch"}

    assert _format_custom_tool_input_str({"input": "x"}) == "x"
    assert json.loads(_format_custom_tool_input_str({"input": "x", "mode": "strict"})) == {
        "input": "x",
        "mode": "strict",
    }

    non_stream_out = _build_responses_output(
        text="",
        thinking="",
        tool_calls=[
            {"id": "call_1", "name": "exec_command", "input": {"cmd": "ls"}},
            {"id": "call_2", "name": "apply_patch", "input": {"input": "*** Begin Patch"}},
        ],
        custom_tool_names=custom_names,
    )
    assert non_stream_out[0]["type"] == "function_call"
    assert non_stream_out[1]["type"] == "custom_tool_call"
    assert non_stream_out[1]["input"] == "*** Begin Patch"

    async def fake_execute_stream(**kwargs):
        async def gen():
            yield ("tool_use", {"id": "call_1", "name": "exec_command", "input": {"cmd": "ls"}})
            yield ("tool_use", {"id": "call_2", "name": "apply_patch", "input": {"input": "*** Begin Patch"}})
            yield ("done", {"text": "", "tool_calls": [], "thinking": "", "chat_id": "chat_test"})

        return (False, "chat_test", 0, gen())

    monkeypatch.setattr(http_api, "_execute_gemini_stream", fake_execute_stream)
    monkeypatch.delenv("GEMINI_GATEWAY_API_KEY", raising=False)
    client = TestClient(http_api.create_app())
    sresp = client.post("/v1/responses", json={**body, "stream": True})
    assert sresp.status_code == 200
    events = _parse_sse_events(sresp.text)
    added_items = [
        payload["item"]
        for event_name, payload in events
        if event_name == "response.output_item.added"
        and isinstance(payload, dict)
        and isinstance(payload.get("item"), dict)
    ]
    fn_added = next(item for item in added_items if item.get("type") == "function_call")
    custom_added = next(item for item in added_items if item.get("type") == "custom_tool_call")
    assert fn_added["status"] == "in_progress"
    assert fn_added["arguments"] == ""
    assert custom_added["status"] == "in_progress"
    assert custom_added["input"] == ""
    assert "event: response.function_call_arguments.done" in sresp.text
    assert "event: response.custom_tool_call_input.delta" in sresp.text
    assert "event: response.custom_tool_call_input.done" in sresp.text
    assert '"type": "custom_tool_call"' in sresp.text
    assert "*** Begin Patch" in sresp.text
