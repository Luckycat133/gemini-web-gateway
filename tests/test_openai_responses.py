"""Unit tests for OpenAI Responses API (/v1/responses) and Codex model catalog (/v1/codex/models)."""

from __future__ import annotations

import json
import pytest
from starlette.testclient import TestClient

from gemini_web_gateway import http_api
from gemini_web_gateway.routes_openai_responses import (
    _build_codex_model_catalog,
    _responses_body_to_chat_body,
)


def test_responses_body_to_chat_body_converts_messages_tools_and_reasoning() -> None:
    body = {
        "model": "gemini-4-neon",
        "instructions": "Be concise.",
        "reasoning": {"effort": "high"},
        "max_output_tokens": 1024,
        "tools": [
            {
                "type": "function",
                "name": "exec_cmd",
                "description": "Run a shell command",
                "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}}},
            },
            {
                "type": "custom",
                "name": "apply_patch",
                "description": "Patch files",
            },
        ],
        "input": [
            {"type": "message", "role": "developer", "content": [{"type": "input_text", "text": "Use tools."}]},
            {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "hi"}]},
            {"type": "reasoning", "summary": [{"type": "summary_text", "text": "thinking"}]},
            {"type": "function_call", "call_id": "call_1", "name": "exec_cmd", "arguments": '{"cmd":"ls"}'},
            {"type": "function_call_output", "call_id": "call_1", "output": "a.py"},
            {"type": "custom_tool_call", "call_id": "call_2", "name": "apply_patch", "input": "*** Begin Patch"},
            {"type": "custom_tool_call_output", "call_id": "call_2", "output": "patched"},
        ],
    }
    chat = _responses_body_to_chat_body(body)
    assert chat["model"] == "gemini-4-neon"
    assert chat["reasoning_effort"] == "high"
    assert chat["max_completion_tokens"] == 1024
    assert len(chat["tools"]) == 2
    assert chat["tools"][0]["function"]["name"] == "exec_cmd"
    assert chat["tools"][1]["function"]["name"] == "apply_patch"
    roles = [m["role"] for m in chat["messages"]]
    assert roles == ["system", "system", "user", "assistant", "tool", "assistant", "tool"]
    assert chat["messages"][3]["tool_calls"][0]["id"] == "call_1"
    assert chat["messages"][5]["tool_calls"][0]["id"] == "call_2"
    assert json.loads(chat["messages"][5]["tool_calls"][0]["function"]["arguments"]) == {"input": "*** Begin Patch"}


def test_build_codex_model_catalog_orders_neon_first() -> None:
    catalog = _build_codex_model_catalog([
        {"id": "gemini-4-auto", "name": "Gemini 4 Auto", "context_length": 1048576, "effort_levels": ["low"]},
        {"id": "gemini-4-helium", "name": "Gemini 4 Helium", "context_length": 1048576, "effort_levels": ["low", "medium", "high"]},
        {"id": "gemini-4-neon", "name": "Gemini 4 Neon", "context_length": 1048576, "effort_levels": ["low", "medium", "high"]},
    ])
    models = catalog["models"]
    assert [m["slug"] for m in models] == ["gemini-4-neon", "gemini-4-helium", "gemini-4-auto"]
    assert models[0]["default_reasoning_level"] == "medium"
    assert models[2]["default_reasoning_level"] == "low"
    assert models[2]["supported_reasoning_levels"] == [{"effort": "low", "description": "Fast responses with lighter reasoning"}]
    assert models[0]["visibility"] == "list"
    assert models[0]["supported_in_api"] is True
    assert models[0]["include_skills_usage_instructions"] is True
    assert models[0]["include_plugin_usage_instructions"] is True
    assert models[0]["include_apps_usage_instructions"] is True
    assert models[0]["multi_agent_version"] == "v2"


def test_responses_endpoint_non_stream_and_stream_and_codex_models(monkeypatch: pytest.MonkeyPatch) -> None:
    async def fake_execute_stream(**kwargs):
        async def gen():
            yield ("text", "CODEX_OK")
            yield (
                "done",
                {
                    "text": "CODEX_OK",
                    "tool_calls": [],
                    "thinking": "",
                    "chat_id": "chat_test",
                },
            )
        return (False, "chat_test", 0, gen())

    monkeypatch.setattr(http_api, "_execute_gemini_stream", fake_execute_stream)
    monkeypatch.delenv("GEMINI_GATEWAY_API_KEY", raising=False)
    app = http_api.create_app()
    client = TestClient(app)

    cat_resp = client.get("/v1/codex/models")
    assert cat_resp.status_code == 200
    slugs = [m["slug"] for m in cat_resp.json()["models"]]
    assert "gemini-4-neon" in slugs

    resp = client.post("/v1/responses", json={"model": "gemini-4-neon", "input": "hi", "stream": False})
    assert resp.status_code == 200
    payload = resp.json()
    assert payload["object"] == "response"
    assert payload["status"] == "completed"
    assert payload["output"][0]["content"][0]["text"] == "CODEX_OK"

    sresp = client.post("/v1/responses", json={"model": "gemini-4-neon", "input": "hi", "stream": True})
    assert sresp.status_code == 200
    body_text = sresp.text
    assert "event: response.created" in body_text
    assert "event: response.output_text.delta" in body_text
    assert "CODEX_OK" in body_text
    assert "event: response.completed" in body_text


def test_responses_endpoint_streams_function_and_custom_tool_calls(monkeypatch: pytest.MonkeyPatch) -> None:
    async def fake_execute_stream(**kwargs):
        async def gen():
            yield ("tool_use", {"id": "call_fn", "name": "shell_command", "input": {"command": "echo hi"}})
            yield ("tool_use", {"id": "call_patch", "name": "apply_patch", "input": {"input": "*** Begin Patch"}})
            yield ("done", {"text": "", "tool_calls": [], "thinking": "", "chat_id": "chat_test"})
        return (False, "chat_test", 0, gen())

    monkeypatch.setattr(http_api, "_execute_gemini_stream", fake_execute_stream)
    monkeypatch.delenv("GEMINI_GATEWAY_API_KEY", raising=False)
    app = http_api.create_app()
    client = TestClient(app)

    sresp = client.post(
        "/v1/responses",
        json={
            "model": "gemini-4-neon",
            "input": "edit",
            "stream": True,
            "tools": [
                {"type": "function", "name": "shell_command", "parameters": {"type": "object"}},
                {"type": "custom", "name": "apply_patch"},
            ],
        },
    )
    assert sresp.status_code == 200
    text = sresp.text
    assert "event: response.function_call_arguments.done" in text
    assert "event: response.custom_tool_call_input.done" in text
    assert "event: response.completed" in text
