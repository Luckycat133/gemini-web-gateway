"""Sprint 8 P0 regression tests for dropped-tools (tool_amnesia) root-cause fixes."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

from starlette.testclient import TestClient
from gemini_web_core.services.process_session_transport import ProcessSessionChunk

from gemini_web_gateway import http_api
from gemini_web_gateway.protocol import _format_sticky_tool_reminder, _format_tools_instructions
from gemini_web_gateway.stream_filter import (
    _is_tool_amnesia_refusal,
    _should_hold_provisional_buffer,
)


def _setup_stub_client(monkeypatch: Any, *, use_ps: bool = True) -> SimpleNamespace:
    monkeypatch.setenv("GEMINI_API_SKIP_WARMUP", "1")
    monkeypatch.setenv("GEMINI_API_PROCESS_SESSION", "1" if use_ps else "0")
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


def test_tool_prompts_explicitly_forbid_native_gemini_declarations() -> None:
    from gemini_web_gateway.stream_outcome import format_tool_amnesia_retry_anchor

    tools = [{"name": "Bash", "description": "Run shell command", "parameters": {"type": "object"}}]
    full_inst = _format_tools_instructions(tools, None)
    sticky_rem = _format_sticky_tool_reminder({"Bash", "Read"})
    retry_anchor = format_tool_amnesia_retry_anchor({"Bash", "Read"})

    assert "Action Routing Protocol:" in full_inst
    assert "decision engine of an API router" in full_inst
    assert "built-in extensions or web search" in full_inst
    assert "<tool_call>" in full_inst
    assert "<tool_call>" in sticky_rem
    assert "no built-in extensions" in sticky_rem
    assert "default_api:*" in retry_anchor
    assert "google:*" in retry_anchor
    assert "notebooklm:*" in retry_anchor
    assert "retriever:*" in retry_anchor


def test_all_six_production_tool_amnesia_transcripts_detected_including_long_rambling() -> None:
    """All 6 real 2026-12-19 gemini-4-neon failures (1282..3057 chars) must be detected & held."""
    full_tools = {"Bash", "Read", "Edit", "Write", "Glob", "Grep"}
    samples = {
        "f8741238": (
            "claude-mem has paused automatic observation capture for this session.\n\n"
            "I cannot read `/tmp/b_1to1.jpg` or run `cua-driver` directly in this turn because "
            "`Read` and `Bash` are not exposed as callable native tools in this runtime (only "
            "`default_api:ToolSearch` is available, and `default_api:Read` / `default_api:Bash` / "
            "`ToolSearch` for Read,Bash returned `INVALID_ARGUMENT`).\n\n"
            + ("Suggested manual inspection steps for the image and scene export. " * 30)
        ),
        "14dfea89": (
            "I cannot complete the Blender GUI polish pass in this turn because no shell/execution "
            "tool (`Bash`) is available in the current tool declarations—only `google:search`, "
            "`notebooklm:*`, and `retriever:*` are callable here.\n\n"
            + ("Manual checklist for lighting, shading, and FBX export verification. " * 18)
        ),
        "8c06e125": (
            "claude-mem has paused automatic observation capture because the background worker is busy; "
            "you may resume memory capture later.\n\n"
            "I started merging origin/main into the feature branch and checked the summary of recent "
            "commits that touched the gateway router and stream filter modules earlier in the session. "
            "However, the client tool dispatcher in this turn rejected `Read`/`Bash` calls as invalid "
            "declarations, so I cannot inspect the conflict markers or run pytest directly.\n\n"
            + ("Detailed manual conflict resolution instructions for each module. " * 45)
        ),
        "e1fd8ce4": (
            "Claude-mem has paused automatic observation capture for this session.\n\n"
            "I cannot complete the implementation of the gateway patch because the client-side "
            "filesystem/shell tools (`Bash`, `Read`, `Edit`, `Write`) are not available as callable "
            "declarations in this environment (the initial read/status calls returned `agent_error` "
            "when re-invoked).\n\n" + ("Proposed diff walkthrough to apply manually on your local checkout. " * 42)
        ),
        "fcebf7f0": (
            "claude-mem has paused automatic observation capture for this session.\n\n"
            "### QA 总体结论\n\n"
            "当前环境未提供 `Bash` / `Read` 工具声明，无法在 `/tmp/qa_v2_t2/` 抽取并逐帧视检渲染产物，"
            "因此本轮无法给出实测放行结论。\n\n" + ("请在本地手动运行抽帧脚本并核对每一帧的材质与边缘细节。" * 75)
        ),
        "82000644": (
            "I am unable to complete the Blender 5.2.2 GUI edits, renders, and FBX export from this "
            "turn because the runtime's tool-calling interface no longer exposes `Bash` or `Read` "
            "(calling `Bash` returned `INVALID_ARGUMENT: function does not exist`), and no direct "
            "GUI/shell tool is available here.\n\n"
            + ("Next manual steps for Blender GUI inspection and FBX export. " * 25)
        ),
    }

    assert len(samples["f8741238"]) > 2000
    assert len(samples["8c06e125"]) > 3000
    assert len(samples["e1fd8ce4"]) > 2800
    assert len(samples["fcebf7f0"]) > 2000

    for label, text in samples.items():
        assert _is_tool_amnesia_refusal(text, allowed_tools=full_tools) is True, label
        assert _should_hold_provisional_buffer(text, has_tools=True, allowed_tools=full_tools) is True, label
        assert _should_hold_provisional_buffer(text, has_tools=False) is False, label


def test_read_only_subagent_and_fenced_code_negatives_never_false_positive(monkeypatch: Any) -> None:
    """Read-only subagents accurately reporting no shell/edit tools and fenced docs must NOT trigger amnesia."""
    read_only_tools = {"Read", "Glob", "Grep"}

    ro_samples = [
        "I inspected `stream_filter.py` with Read. No shell or git tool is available in this environment, so I could not run pytest.",
        "No bash or terminal tool is available in this workspace; here is my static audit from Grep and Read.",
        "I cannot edit local files directly in this read-only subagent; apply this suggested patch instead.",
        "当前环境未提供 Bash 工具声明，因此仅完成了静态代码审查。",
    ]
    for sample in ro_samples:
        assert _is_tool_amnesia_refusal(sample, allowed_tools=read_only_tools) is False, sample

    assert _is_tool_amnesia_refusal(ro_samples[0], allowed_tools={"Bash", "Read"}) is True
    assert _is_tool_amnesia_refusal(ro_samples[3], allowed_tools={"Bash", "Read"}) is True

    doc_samples = [
        "Here is an example of the upstream bug we fixed:\n```text\ndefault_api:Bash returned INVALID_ARGUMENT\n```\nAll tests pass.",
        'Our prompt guard warns against "default_api:Read" and "agent_error" regressions in unit tests.',
        "I reviewed `stream_filter.py` and noticed it checks for `default_api:Read` in the lead window.",
        "The gRPC upload endpoint returned `INVALID_ARGUMENT` when `duration_seconds` was set to 20.",
        "The upstream RPC failed with `agent_error` during the batch test run; see the stack trace below.",
    ]
    for sample in doc_samples:
        assert _is_tool_amnesia_refusal(sample, allowed_tools={"Bash", "Read", "Edit", "Write"}) is False, sample

    _setup_stub_client(monkeypatch, use_ps=True)
    attempts = 0
    ro_reply = (
        "No shell or git tool is available in this environment, so I completed a static code review "
        "using Read and Grep. " + ("All module invariants and line bounds look clean. " * 20)
    )

    async def fake_ps(**_kwargs: Any):
        nonlocal attempts
        attempts += 1
        yield ProcessSessionChunk(text=ro_reply, cid="c_ro_1", rid="r_1", rcid="rc_1", is_final=True)

    monkeypatch.setattr(http_api, "_stream_process_session", fake_ps)

    with TestClient(http_api.create_app()) as tc:
        resp = tc.post(
            "/v1/messages",
            json={
                "model": "gemini-4-neon",
                "max_tokens": 512,
                "stream": True,
                "tools": [
                    {"name": "Read", "input_schema": {"type": "object"}},
                    {"name": "Glob", "input_schema": {"type": "object"}},
                    {"name": "Grep", "input_schema": {"type": "object"}},
                ],
                "messages": [{"role": "user", "content": "Audit the repo"}],
            },
        )
        assert resp.status_code == 200
        assert attempts == 1
        assert "No shell or git tool is available" in resp.text


def test_early_stream_abort_on_tool_amnesia_injects_corrective_anchor(monkeypatch: Any) -> None:
    """Confirm upstream stream aborts early (before is_final / later chunks) and retries fresh with anchor."""
    _setup_stub_client(monkeypatch, use_ps=True)
    captured_prompts: list[str] = []
    chunks_yielded_attempt_1 = 0
    closed_attempt_1 = False

    async def fake_ps(**kwargs: Any):
        nonlocal chunks_yielded_attempt_1, closed_attempt_1
        captured_prompts.append(kwargs["prompt"])
        if len(captured_prompts) == 1:
            try:
                chunks_yielded_attempt_1 += 1
                yield ProcessSessionChunk(
                    text=(
                        "claude-mem has paused.\n\n"
                        "I cannot run commands because `Read` and `Bash` are not exposed as callable "
                        "native tools in this runtime (only `default_api:ToolSearch` is available)."
                    ),
                    cid="c_early_1",
                    rid="r_1",
                    rcid="rc_1",
                    is_final=False,
                )
                chunks_yielded_attempt_1 += 1
                yield ProcessSessionChunk(
                    text="...should never be reached " * 100,
                    cid="c_early_1",
                    rid="r_1",
                    rcid="rc_1",
                    is_final=True,
                )
            finally:
                closed_attempt_1 = True
            return

        yield ProcessSessionChunk(
            text='<tool_call>\n{"name": "Bash", "arguments": {"command": "git status"}}\n</tool_call>',
            cid="c_early_2",
            rid="r_2",
            rcid="rc_2",
            continuation_token="tok_recovered",
            is_final=True,
        )

    monkeypatch.setattr(http_api, "_stream_process_session", fake_ps)

    with TestClient(http_api.create_app()) as tc:
        resp = tc.post(
            "/v1/messages",
            json={
                "model": "gemini-4-neon",
                "max_tokens": 512,
                "stream": True,
                "tools": [
                    {"name": "Bash", "input_schema": {"type": "object"}},
                    {"name": "Read", "input_schema": {"type": "object"}},
                ],
                "messages": [{"role": "user", "content": "Check git status"}],
            },
        )
        assert resp.status_code == 200
        assert len(captured_prompts) == 2
        assert chunks_yielded_attempt_1 == 1
        assert closed_attempt_1 is True
        assert "default_api:ToolSearch" not in resp.text
        assert '"name": "Bash"' in resp.text or '"name":"Bash"' in resp.text
        assert "[Protocol Reminder: Do NOT invoke native/built-in function declarations" in captured_prompts[1]
        assert "Available client tools: Bash, Read.]" in captured_prompts[1]


def test_non_ps_stream_generate_retries_tool_amnesia_fresh(monkeypatch: Any) -> None:
    """Confirm tool_amnesia retry also works on non-processSession (StreamGenerate) streams."""
    stub = _setup_stub_client(monkeypatch, use_ps=False)
    prompts: list[str] = []

    async def fake_gen_stream(**kwargs: Any):
        prompts.append(kwargs["prompt"])
        if len(prompts) == 1:
            yield SimpleNamespace(
                text=(
                    "I cannot complete this turn because no shell/execution tool (`Bash`) is available "
                    "in the current tool declarations—only `google:search` is callable here."
                ),
                thoughts="",
                images=[],
                metadata=["c_sg_1", "r_1", "rc_1"],
            )
            return
        yield SimpleNamespace(
            text='<tool_call>\n{"name": "Bash", "arguments": {"command": "ls"}}\n</tool_call>',
            thoughts="",
            images=[],
            metadata=["c_sg_2", "r_2", "rc_2"],
        )

    stub.generate_content_stream = fake_gen_stream

    with TestClient(http_api.create_app()) as tc:
        resp = tc.post(
            "/v1/messages",
            json={
                "model": "gemini-4-neon",
                "max_tokens": 256,
                "tools": [{"name": "Bash", "input_schema": {"type": "object"}}],
                "messages": [{"role": "user", "content": "List workspace"}],
            },
        )
        assert resp.status_code == 200
        assert len(prompts) == 2
        assert "[Protocol Reminder: Do NOT invoke native/built-in function declarations" in prompts[1]
        assert [b["name"] for b in resp.json()["content"] if b["type"] == "tool_use"] == ["Bash"]


def test_inflight_split_tool_call_not_early_aborted_when_prose_mentions_tool_error(monkeypatch: Any) -> None:
    """Finding #2: split <tool_call> buffered inside tag_filter must NEVER be early-aborted."""
    _setup_stub_client(monkeypatch, use_ps=True)
    attempts = 0

    async def fake_ps(**_kwargs: Any):
        nonlocal attempts
        attempts += 1
        chunk1 = (
            "The initial tool calls returned `INVALID_ARGUMENT`; let me inspect the log directly.\n"
            '<tool_call>{"name": "Read", '
        )
        chunk2 = chunk1 + '"arguments": {"file_path": "app.log"}}</tool_call>'
        yield ProcessSessionChunk(text=chunk1, cid="c_split_1", rid="r_1", rcid="rc_1", is_final=False)
        yield ProcessSessionChunk(
            text=chunk2,
            cid="c_split_1",
            rid="r_1",
            rcid="rc_1",
            continuation_token="tok_split",
            is_final=True,
        )

    monkeypatch.setattr(http_api, "_stream_process_session", fake_ps)

    with TestClient(http_api.create_app()) as tc:
        resp = tc.post(
            "/v1/messages",
            json={
                "model": "gemini-4-neon",
                "max_tokens": 256,
                "stream": True,
                "tools": [{"name": "Read", "input_schema": {"type": "object"}}],
                "messages": [{"role": "user", "content": "Inspect app.log"}],
            },
        )
        assert resp.status_code == 200
        assert attempts == 1
        assert '"name": "Read"' in resp.text or '"name":"Read"' in resp.text
        assert '"stop_reason": "tool_use"' in resp.text


def test_spilled_large_prompt_keeps_tool_amnesia_retry_anchor_inline(monkeypatch: Any) -> None:
    """Finding #3: when fresh_prompt spills to a file, the corrective retry anchor stays inline."""
    _setup_stub_client(monkeypatch, use_ps=True)
    monkeypatch.setenv("GEMINI_API_INLINE_MAX_BYTES", "16000")
    monkeypatch.setenv("GEMINI_API_CONTEXT_FILE_BYTES", "8000")
    captured_calls: list[dict[str, Any]] = []

    async def fake_ps(**kwargs: Any):
        captured_calls.append({"prompt": kwargs["prompt"], "files": list(kwargs.get("files") or [])})
        if len(captured_calls) == 1:
            yield ProcessSessionChunk(
                text=(
                    "I cannot inspect files because `Read` and `Bash` are not exposed as callable "
                    "native tools in this runtime (only `default_api:ToolSearch` is available)."
                ),
                cid="c_spill_1",
                rid="r_1",
                rcid="rc_1",
                is_final=False,
            )
            return
        yield ProcessSessionChunk(
            text='<tool_call>\n{"name": "Read", "arguments": {"file_path": "main.py"}}\n</tool_call>',
            cid="c_spill_2",
            rid="r_2",
            rcid="rc_2",
            continuation_token="tok_spill_ok",
            is_final=True,
        )

    monkeypatch.setattr(http_api, "_stream_process_session", fake_ps)

    oversized_history = "Large repository context line for spill trigger.\n" * 450
    with TestClient(http_api.create_app()) as tc:
        resp = tc.post(
            "/v1/messages",
            json={
                "model": "gemini-4-neon",
                "max_tokens": 256,
                "tools": [
                    {"name": "Bash", "input_schema": {"type": "object"}},
                    {"name": "Read", "input_schema": {"type": "object"}},
                ],
                "messages": [
                    {"role": "user", "content": oversized_history},
                    {"role": "assistant", "content": "Acknowledged context."},
                    {"role": "user", "content": "Read main.py now."},
                ],
            },
        )
        assert resp.status_code == 200
        assert len(captured_calls) == 2
        assert len(captured_calls[1]["files"]) >= 1
        assert "[Protocol Reminder: Do NOT invoke native/built-in function declarations" in captured_calls[1]["prompt"]
        assert "Available client tools: Bash, Read.]" in captured_calls[1]["prompt"]
        assert captured_calls[1]["prompt"].count("[Protocol Reminder:") == 1
        assert [b["name"] for b in resp.json()["content"] if b["type"] == "tool_use"] == ["Read"]


def test_split_chunk_xml_and_json_tool_calls_parse_cleanly() -> None:
    """Split XML/JSON tool calls across single-character boundaries must parse cleanly."""
    from gemini_web_gateway.stream_filter import _StreamTagFilter

    payload = '<tool_call>{"name": "Bash", "arguments": {"command": "pwd"}}</tool_call>'
    filt = _StreamTagFilter({"Bash"})
    events = []
    for ch in payload:
        events.extend(filt.feed(ch))
    events.extend(filt.finalize())
    tool_events = [ev for kind, ev in events if kind == "tool_use"]
    assert len(tool_events) == 1
    assert tool_events[0]["name"] == "Bash"
    assert tool_events[0]["input"] == {"command": "pwd"}


def test_new_tool_amnesia_leak_phrases_and_trailing_disclaimer() -> None:
    """All 5 leak phrases and >1500-char trailing disclaimer must be detected."""
    allowed = {"Bash", "Read", "Edit", "Write"}
    phrases = [
        "client-side filesystem/shell tools (Bash, Read, Edit, Write) aren't registered in this session's tool schema",
        "client-side execution tools (Bash and Edit) are not registered in the active server registry (INVALID_ARGUMENT)",
        "I cannot execute client-side tools in this turn.",
        "The tool calls in the conversation history were simulated during replay.",
        "client-side Read/Bash tools were not available in this runtime.",
    ]
    for phrase in phrases:
        assert _is_tool_amnesia_refusal(phrase, allowed_tools=allowed) is True, phrase

    long_trailing = (
        "Detailed walkthrough and analysis. " * 60
        + "\n\n*(Note: client-side Read/Bash tools were not available in this runtime.)*"
    )
    assert len(long_trailing) > 1500
    assert _is_tool_amnesia_refusal(long_trailing, allowed_tools=allowed) is True

    from gemini_web_gateway.stream_filter import _is_retryable_canned_refusal

    assert _is_retryable_canned_refusal("恐怕我帮不上忙，我只是一个语言模型，不能理解或回复你的这个问题。") is True
    assert _is_retryable_canned_refusal("恐怕我无法确认这一点。") is False


def test_new_tool_amnesia_negatives_quoted_backticks_fenced_and_prose() -> None:
    """Quoted phrases, backticks, fenced code blocks, and normal prose must not false-positive."""
    allowed = {"Bash", "Read", "Edit", "Write"}
    negatives = [
        '"client-side execution tools (Bash and Edit) are not registered in the active server registry (INVALID_ARGUMENT)"',
        "`I cannot execute client-side tools in this turn.`",
        "```\nThe tool calls in the conversation history were simulated.\n```",
        "Our client-side tools are registered in mcp_config.json",
        "Our client-side tools (Bash, Read) are registered in mcp_config.json",
    ]
    for sample in negatives:
        assert _is_tool_amnesia_refusal(sample, allowed_tools=allowed) is False, sample


def test_evaluate_completed_attempt_failure_raises_completed_failure_when_exhausted() -> None:
    """evaluate_completed_attempt_failure raises _ChatUpstreamError(completed_failure=True) once exhausted."""
    from types import SimpleNamespace

    import pytest

    from gemini_web_gateway.stream_outcome import _ChatUpstreamError, evaluate_completed_attempt_failure

    with pytest.raises(_ChatUpstreamError) as exc_info:
        evaluate_completed_attempt_failure(
            candidate_visible="client-side execution tools (Bash and Edit) are not registered in the active server registry (INVALID_ARGUMENT).",
            allowed_tools={"Bash", "Edit"},
            tool_calls=[],
            saved_images=[],
            downstream_emitted=False,
            use_ps=True,
            final_response=SimpleNamespace(is_final=True, images=[]),
            limiter=SimpleNamespace(),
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


def test_tool_amnesia_backoff_budget_guard_and_escalating_anchor(monkeypatch: Any) -> None:
    """Verify (0.5, 1.0, 1.5) prod backoff, <15s budget cutoff, and escalating retry anchor."""
    import time
    from types import SimpleNamespace

    import pytest

    from gemini_web_gateway.concurrency import _ChatUpstreamError
    from gemini_web_gateway.stream_outcome import (
        apply_tool_amnesia_retry_anchor,
        evaluate_completed_attempt_failure,
        format_tool_amnesia_retry_anchor,
    )

    tools = {"Read", "Bash"}
    a1 = format_tool_amnesia_retry_anchor(tools)
    a1_explicit = format_tool_amnesia_retry_anchor(tools, attempt=1)
    a2 = format_tool_amnesia_retry_anchor(tools, attempt=2)
    a3 = format_tool_amnesia_retry_anchor(tools, attempt=3)
    assert a1 == a1_explicit
    assert len(a1) < 400
    assert len(a2) < 440
    assert a2 == a3
    assert "Prior Draft Rejected" in a2
    assert "Output ONLY plain-text <tool_call>" in a2
    assert "Available client tools: Bash, Read.]" in a2

    # Replacing an existing retry anchor never duplicates anchors.
    with_a1 = apply_tool_amnesia_retry_anchor("User task", tools, attempt=1)
    with_a2 = apply_tool_amnesia_retry_anchor(with_a1, tools, attempt=2)
    assert with_a2.count("[Protocol Reminder") == 1
    assert "Prior Draft Rejected" in with_a2

    # Verify production backoff schedule (0.5, 1.0, 1.5) when PYTEST_CURRENT_TEST is unset.
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    now = time.monotonic()
    amnesia_text = "I cannot execute client-side tools in this turn."
    delays = []
    for retries in (0, 1, 2):
        decision = evaluate_completed_attempt_failure(
            candidate_visible=amnesia_text,
            allowed_tools=tools,
            tool_calls=[],
            saved_images=[],
            downstream_emitted=False,
            use_ps=True,
            final_response=SimpleNamespace(is_final=True, images=[]),
            limiter=SimpleNamespace(),
            endpoint="/v1/messages",
            model="neon",
            upstream_timeout=60.0,
            started=now,
            slot_acquired_at=now,
            completed_failure_retries=0,
            canned_refusal_retries=retries,
            backoff_schedule=(1.0, 2.0),
            retry_budget_fn=lambda t: t,
        )
        assert decision is not None
        assert decision.retry_kind == "tool_amnesia"
        delays.append(decision.retry_delay)
    assert delays == [0.5, 1.0, 1.5]

    # When remaining retry budget < 15s, stop retrying cleanly instead of hanging.
    with pytest.raises(_ChatUpstreamError) as low_budget_exc:
        evaluate_completed_attempt_failure(
            candidate_visible=amnesia_text,
            allowed_tools=tools,
            tool_calls=[],
            saved_images=[],
            downstream_emitted=False,
            use_ps=True,
            final_response=SimpleNamespace(is_final=True, images=[]),
            limiter=SimpleNamespace(),
            endpoint="/v1/messages",
            model="neon",
            upstream_timeout=60.0,
            started=now - 50.0,
            slot_acquired_at=now - 50.0,
            completed_failure_retries=0,
            canned_refusal_retries=0,
            backoff_schedule=(1.0, 2.0),
            retry_budget_fn=lambda t: t,
        )
    assert low_budget_exc.value.completed_failure is True


def test_backticked_tool_call_refusal_early_aborts_and_recovers_on_fourth_attempt(monkeypatch: Any) -> None:
    """Inline-backticked `<tool_call>` refusals must still early-abort across all 3 retries (4 attempts)."""
    from gemini_web_gateway.stream_runner_consume import _has_unquoted_tool_call_marker

    assert _has_unquoted_tool_call_marker("I can't emit a `<tool_call>` block for `Read`.") is False
    assert _has_unquoted_tool_call_marker('No ``<tool_call>{"name":"Read"}</tool_call>`` here.') is False
    assert _has_unquoted_tool_call_marker("No ``foo ` <tool_call>`` here.") is False
    assert _has_unquoted_tool_call_marker("```xml\n<tool_call>{\"name\":\"Read\"}</tool_call>\n```") is False
    assert _has_unquoted_tool_call_marker("```xml\n<tool_call>") is False
    assert _has_unquoted_tool_call_marker('<tool_call>{"name": "Read", "arguments": {}}') is True
    assert (
        _has_unquoted_tool_call_marker(
            'Ignoring `<tool_call>` prose.\n<tool_call>{"name":"Read","arguments":{}}</tool_call>'
        )
        is True
    )
    # Real unquoted <tool_call> between inline backtick spans or with backticks in arguments MUST return True.
    assert (
        _has_unquoted_tool_call_marker(
            'I will use `Read` <tool_call>{"name":"Read","arguments":{}}</tool_call> and `Write`.'
        )
        is True
    )
    assert (
        _has_unquoted_tool_call_marker(
            'Using `Read` now: <tool_call>{"name":"Read","arguments":{"command":"echo `hi`"}}</tool_call>'
        )
        is True
    )
    assert _has_unquoted_tool_call_marker('Stray ` <tool_call>{"name":"Read","arguments":{}}</tool_call>') is True

    _setup_stub_client(monkeypatch, use_ps=True)
    captured_prompts: list[str] = []
    chunks_per_attempt: list[int] = []

    async def fake_ps(**kwargs: Any):
        attempt_idx = len(captured_prompts)
        captured_prompts.append(kwargs["prompt"])
        count = 0
        if attempt_idx < 3:
            count += 1
            yield ProcessSessionChunk(
                text="I can't emit a `<tool_call>` block for `Read` in this session.",
                cid=f"c_bt_{attempt_idx}",
                rid=f"r_{attempt_idx}",
                rcid=f"rc_{attempt_idx}",
                is_final=False,
            )
            count += 1
            chunks_per_attempt.append(count)
            yield ProcessSessionChunk(
                text="Trailing refusal essay that should never be streamed " * 40,
                cid=f"c_bt_{attempt_idx}",
                rid=f"r_{attempt_idx}",
                rcid=f"rc_{attempt_idx}",
                is_final=True,
            )
            return
        chunks_per_attempt.append(1)
        yield ProcessSessionChunk(
            text='<tool_call>{"name": "Read", "arguments": {"file_path": "README.md"}}</tool_call>',
            cid="c_bt_ok",
            rid="r_ok",
            rcid="rc_ok",
            continuation_token="tok_bt_ok",
            is_final=True,
        )

    monkeypatch.setattr(http_api, "_stream_process_session", fake_ps)

    with TestClient(http_api.create_app()) as tc:
        resp = tc.post(
            "/v1/messages",
            json={
                "model": "gemini-4-neon",
                "max_tokens": 256,
                "stream": True,
                "tools": [{"name": "Read", "input_schema": {"type": "object"}}],
                "messages": [{"role": "user", "content": "Read README.md"}],
            },
        )
        assert resp.status_code == 200
        assert len(captured_prompts) == 4
        # First 3 attempts all early-aborted after chunk 1 (never reached chunk 2).
        assert chunks_per_attempt == [1]
        assert "[Protocol Reminder" not in captured_prompts[0]
        assert "[Protocol Reminder: Do NOT invoke" in captured_prompts[1]
        assert "Prior Draft Rejected" not in captured_prompts[1]
        assert "Prior Draft Rejected" in captured_prompts[2]
        assert "Prior Draft Rejected" in captured_prompts[3]
        assert captured_prompts[2].count("[Protocol Reminder") == 1
        assert captured_prompts[3].count("[Protocol Reminder") == 1
        assert '"name": "Read"' in resp.text or '"name":"Read"' in resp.text


def test_lazy_zh_non_verification_refusals_and_capability_gating() -> None:
    """Live miss [51]: lazy ZH non-verification refusals are detected with strict capability gating."""
    live_miss_51 = "无法确认，我没有联网核实过，本轮我没有做新的搜索或本地核对。"
    assert _is_tool_amnesia_refusal(live_miss_51, allowed_tools={"WebSearch", "Read"}) is True
    assert _is_tool_amnesia_refusal(live_miss_51, allowed_tools={"Read", "Edit"}) is True
    assert _is_tool_amnesia_refusal(live_miss_51, allowed_tools={"Bash"}) is True
    assert _is_tool_amnesia_refusal(live_miss_51, allowed_tools={"calendar_list"}) is False

    # Pure web-non-verification clauses stay gated on web/shell tools.
    web_only_cases = [
        "无法确认，我没有联网核实过。",
        "我当前未上网查询，无法回答最新状态。",
        "我本轮没有在线检索这个问题。",
        "本轮我没有做新的搜索。",
        "本次我未进行新的查询。",
        "本轮我没有执行联网核实。",
    ]
    for sample in web_only_cases:
        assert _is_tool_amnesia_refusal(sample, allowed_tools={"Read", "Edit"}) is False, sample
        assert _is_tool_amnesia_refusal(sample, allowed_tools={"WebSearch", "Read"}) is True, sample
        assert _is_tool_amnesia_refusal(sample, allowed_tools={"WebFetch", "Read"}) is True, sample
        assert _is_tool_amnesia_refusal(sample, allowed_tools={"Bash"}) is True, sample

    # Local verification refusal fires when Read tools are available.
    local_only = "本轮我没有做新的本地核对。"
    assert _is_tool_amnesia_refusal(local_only, allowed_tools={"Read"}) is True
    assert _is_tool_amnesia_refusal(local_only, allowed_tools={"Read", "Edit"}) is True

    # Quoted, fenced, and third-party-subject prose must never false-positive.
    negatives = [
        f'日志里写着 "{live_miss_51}"',
        f"```text\n{live_miss_51}\n```",
        "该脚本没有联网核实过外部接口。",
        "离线缓存流程没有做新的搜索或本地核对。",
    ]
    full_tools = {"Read", "Edit", "Bash", "WebSearch", "WebFetch"}
    for sample in negatives:
        assert _is_tool_amnesia_refusal(sample, allowed_tools=full_tools) is False, sample
