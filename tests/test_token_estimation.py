"""Offline tests for CJK-aware token estimation, reasoning tokens, and telemetry."""

from __future__ import annotations

import json
from types import SimpleNamespace

from gemini_web_gateway.protocol import _estimate_tokens, _estimate_tool_call_tokens
from gemini_web_gateway.stream_outcome import record_and_log_outcome, record_stream_telemetry


def test_estimate_tokens_empty_ascii_cjk_and_mixed() -> None:
    assert _estimate_tokens("") == 0
    assert _estimate_tokens("abcd") == 1
    assert _estimate_tokens("a" * 8) == 2

    # Pure CJK: 1.25 tokens/char via (ascii + non_ascii * 5 + 3) // 4
    assert _estimate_tokens("你好世界") == (0 + 4 * 5 + 3) // 4

    # Mixed ASCII + CJK
    mixed = "def foo(): return '你好'"
    ascii_chars = len(mixed.encode("ascii", "ignore"))
    non_ascii_chars = len(mixed) - ascii_chars
    expected = max(1, (ascii_chars + non_ascii_chars * 5 + 3) // 4)
    assert _estimate_tokens(mixed) == expected


def test_estimate_tool_call_tokens_includes_name_and_args() -> None:
    args_json = json.dumps({"query": "查询天气"}, ensure_ascii=False)
    expected = _estimate_tokens("search_weather") + _estimate_tokens(args_json)
    assert _estimate_tool_call_tokens("search_weather", args_json) == expected


def test_record_stream_telemetry_includes_thinking_and_tool_name_tokens() -> None:
    recorded: list[SimpleNamespace] = []

    class _Telemetry:
        def record(self, rec: SimpleNamespace, **kwargs: object) -> None:
            recorded.append(rec)

    def _make_record(**kwargs: object) -> SimpleNamespace:
        return SimpleNamespace(**kwargs)

    state = {"recorded": False}
    tool_calls = [{"name": "lookup_doc", "input": {"topic": "估算"}}]
    thinking = "先分析问题并检查参数"
    visible = "结论如下"

    record_stream_telemetry(
        telemetry=_Telemetry(),
        telemetry_state=state,
        request_record_cls=_make_record,
        ticket_id="t1",
        endpoint="/v1/messages",
        model="gemini-test",
        thinking_level="high",
        used_process_session=False,
        used_temporary=True,
        sticky_hit=False,
        tools_count=1,
        tool_calls=tool_calls,
        total_input_tokens_est=10,
        cached_tokens=0,
        estimate_tokens=_estimate_tokens,
        started=1.0,
        slot_acquired_at=1.0,
        retry_count=0,
        last_retry_reason=None,
        tool_amnesia_retries=0,
        canned_refusal_retries=0,
        full_visible=visible,
        full_thinking=thinking,
    )

    assert len(recorded) == 1
    expected_out = (
        _estimate_tokens(visible)
        + _estimate_tokens(thinking)
        + _estimate_tool_call_tokens("lookup_doc", json.dumps({"topic": "估算"}, ensure_ascii=False))
    )
    assert recorded[0].output_tokens_est == expected_out


def test_record_and_log_outcome_backwards_compat_and_thinking() -> None:
    recorded: list[SimpleNamespace] = []

    class _Telemetry:
        def record(self, rec: SimpleNamespace, **kwargs: object) -> None:
            recorded.append(rec)

    def _make_record(**kwargs: object) -> SimpleNamespace:
        return SimpleNamespace(**kwargs)

    state = {"recorded": False}
    record_and_log_outcome(
        telemetry=_Telemetry(),
        telemetry_state=state,
        request_record_cls=_make_record,
        ticket_id="t2",
        endpoint="/v1/chat/completions",
        model="gemini-test",
        thinking_level="medium",
        used_process_session=False,
        used_temporary=True,
        sticky_hit=False,
        tools_count=0,
        tool_calls=[],
        total_input_tokens_est=5,
        cached_tokens=0,
        started=1.0,
        slot_acquired_at=1.0,
        retry_count=0,
        last_retry_reason=None,
        tool_amnesia_retries=0,
        canned_refusal_retries=0,
        slow_wait_ms=999999,
        slow_elapsed_ms=999999,
        full_visible="ok",
        full_thinking="推理过程",
    )

    assert len(recorded) == 1
    assert recorded[0].output_tokens_est == _estimate_tokens("ok") + _estimate_tokens("推理过程")


def test_http_anthropic_and_openai_usage_include_thinking_and_cjk_tools(monkeypatch) -> None:
    from starlette.testclient import TestClient

    from gemini_web_gateway import http_api

    monkeypatch.setenv("GEMINI_API_SKIP_WARMUP", "1")
    thinking = "先深度分析用户的问题与中文上下文"
    visible = "已完成检查"
    tool_call = {"id": "call_1", "name": "read_file", "input": {"path": "说明文档.md"}}
    args_json = json.dumps(tool_call["input"], ensure_ascii=False)
    expected_thinking = _estimate_tokens(thinking)
    expected_out = expected_thinking + _estimate_tokens(visible) + _estimate_tool_call_tokens("read_file", args_json)

    async def fake_execute_stream(**_kwargs):
        async def _gen():
            yield ("thinking", thinking)
            yield ("text", visible)
            yield ("tool_use", tool_call)
            yield (
                "done",
                {
                    "chat_id": "c_tok_1",
                    "text": visible,
                    "thinking": thinking,
                    "tool_calls": [tool_call],
                    "blocks": [
                        {"type": "text", "text": visible},
                        {"type": "tool_use", **tool_call},
                    ],
                },
            )

        return False, "c_tok_1", 0, _gen()

    monkeypatch.setattr(http_api, "_execute_gemini_stream", fake_execute_stream)
    payload_base = {
        "model": "gemini-4-neon",
        "max_tokens": 256,
        "messages": [{"role": "user", "content": "请检查说明文档"}],
    }

    with TestClient(http_api.create_app()) as client:
        # 1. Anthropic non-streaming
        r_anth = client.post("/v1/messages", json={**payload_base, "stream": False})
        assert r_anth.status_code == 200
        assert r_anth.json()["usage"]["output_tokens"] == expected_out

        # 2. Anthropic streaming SSE
        r_anth_sse = client.post("/v1/messages", json={**payload_base, "stream": True})
        assert r_anth_sse.status_code == 200
        delta_events = [
            json.loads(line[6:])
            for line in r_anth_sse.text.splitlines()
            if line.startswith("data: ") and '"message_delta"' in line
        ]
        assert delta_events and delta_events[-1]["usage"]["output_tokens"] == expected_out

        # 3. OpenAI non-streaming
        r_oai = client.post("/v1/chat/completions", json={**payload_base, "stream": False})
        assert r_oai.status_code == 200
        oai_usage = r_oai.json()["usage"]
        assert oai_usage["completion_tokens"] == expected_out
        assert oai_usage["completion_tokens_details"]["reasoning_tokens"] == expected_thinking
        assert oai_usage["total_tokens"] == oai_usage["prompt_tokens"] + expected_out

        # 4. OpenAI streaming SSE with include_usage=True
        r_oai_sse = client.post(
            "/v1/chat/completions",
            json={**payload_base, "stream": True, "stream_options": {"include_usage": True}},
        )
        assert r_oai_sse.status_code == 200
        usage_chunks = [
            json.loads(line[6:])
            for line in r_oai_sse.text.splitlines()
            if line.startswith("data: ") and line != "data: [DONE]" and '"usage"' in line
        ]
        assert usage_chunks
        sse_usage = usage_chunks[-1]["usage"]
        assert sse_usage["completion_tokens"] == expected_out
        assert sse_usage["completion_tokens_details"]["reasoning_tokens"] == expected_thinking
        assert sse_usage["total_tokens"] == sse_usage["prompt_tokens"] + expected_out
