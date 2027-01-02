"""Tests for adaptive large-toolset slimming and action-first / no-web-widgets protocol rules."""

from __future__ import annotations

from typing import Any

from gemini_web_gateway.tool_protocol import _extract_sticky_system_parts
from gemini_web_gateway.tool_protocol_schemas import (
    _COMPACT_DESC_MAX_CHARS,
    _COMPACT_TOOLSET_THRESHOLD,
    _extract_tools,
    _format_sticky_tool_reminder,
    _format_tool_signature,
    _format_tools_instructions,
)


def _make_sample_tools(count: int) -> list[dict[str, Any]]:
    raw_tools = []
    for idx in range(count):
        raw_tools.append(
            {
                "name": f"mcp_tool_{idx:02d}",
                "description": (
                    f"Execute structured domain workflow number {idx:02d} across workspace files, "
                    "remote endpoints, and structured state stores with full retry semantics and verbose logging."
                ),
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "target_path": {
                            "type": "string",
                            "description": f"Absolute path to target resource for tool {idx:02d}.",
                        },
                        "mode": {
                            "type": "string",
                            "enum": ["fast", "strict"],
                            "description": "Execution profile controlling validation strictness.",
                        },
                        "dry_run": {
                            "type": "boolean",
                            "description": "When true, report planned changes without mutating state.",
                        },
                    },
                    "required": ["target_path"],
                },
            }
        )
    tools, _ = _extract_tools({"tools": raw_tools})
    return tools


def test_small_toolset_preserves_full_param_descriptions_up_to_threshold() -> None:
    tools = _make_sample_tools(_COMPACT_TOOLSET_THRESHOLD)
    rendered = _format_tools_instructions(tools, None)

    assert "  - target_path: Absolute path to target resource for tool 00." in rendered
    assert "  - mode: Execution profile controlling validation strictness." in rendered
    assert "  - dry_run: When true, report planned changes without mutating state." in rendered
    # Full description (>100 chars) is preserved intact for <= 20 tools.
    assert "full retry semantics and verbose logging." in rendered


def test_large_toolset_switches_to_compact_one_line_signatures_with_capped_desc() -> None:
    tools_65 = _make_sample_tools(65)
    compact_rendered = _format_tools_instructions(tools_65, None)

    # Compare against un-compacted full formatting for the same 65 tools.
    full_lines = "\n".join(_format_tool_signature(t, compact=False) for t in tools_65)
    compact_section = compact_rendered.split("Available tools:\n", 1)[1]
    compact_lines = compact_section.splitlines()

    assert len(compact_lines) == 65
    assert "  - target_path:" not in compact_section
    assert "  - mode:" not in compact_section
    assert "  - dry_run:" not in compact_section
    assert len(compact_section.encode("utf-8")) < len(full_lines.encode("utf-8")) * 0.55

    for idx, line in enumerate(compact_lines):
        expected_prefix = f'* mcp_tool_{idx:02d}(dry_run?: boolean, mode?: "fast"|"strict", target_path: string) — '
        assert line.startswith(expected_prefix)
        desc_part = line[len(expected_prefix) :]
        assert len(desc_part) <= _COMPACT_DESC_MAX_CHARS
        assert desc_part.endswith("...")

    # Boundary check: 21 tools (> 20) already uses compact 1-line mode.
    rendered_21 = _format_tools_instructions(_make_sample_tools(_COMPACT_TOOLSET_THRESHOLD + 1), None)
    assert "  - target_path:" not in rendered_21

    # Sticky additive tool-signature parser remains 100% compatible with compact 1-line toolsets.
    _full_hash, base_hash, tool_sigs = _extract_sticky_system_parts(f"Base system.\n\n{compact_rendered}")
    assert base_hash
    assert len(tool_sigs) == 65
    assert "mcp_tool_00" in tool_sigs and "mcp_tool_64" in tool_sigs


def test_tools_instructions_are_english_domain_neutral_and_tag_agnostic() -> None:
    non_coding_tools, _ = _extract_tools(
        {
            "tools": [
                {
                    "name": "calendar_list",
                    "description": "List upcoming calendar events.",
                    "input_schema": {
                        "type": "object",
                        "properties": {"date": {"type": "string", "description": "ISO date"}},
                        "required": ["date"],
                    },
                },
                {
                    "name": "send_email",
                    "description": "Send an email message to a recipient.",
                    "input_schema": {
                        "type": "object",
                        "properties": {
                            "to": {"type": "string"},
                            "subject": {"type": "string"},
                            "body": {"type": "string"},
                        },
                        "required": ["to", "subject", "body"],
                    },
                },
            ]
        }
    )
    rendered = _format_tools_instructions(non_coding_tools, None)
    header_only = rendered.split("Available tools:", 1)[0]

    assert "Action Routing Protocol:" in header_only
    assert "Act as the decision engine of an API router." in header_only
    assert len(header_only) < 650
    assert "never use built-in extensions or web search instead" in header_only
    assert "calendar_list(date: string)" in rendered
    assert "send_email(" in rendered

    # Zero coding/CLI bias and zero hardcoded widget tag names.
    lower_header = header_only.lower()
    for forbidden in ("shell/code", "user commands", "<questionnaire>", "<steps>", "client-side"):
        assert forbidden not in lower_header

    reminder = _format_sticky_tool_reminder({"calendar_list", "send_email"})
    assert "[API Router Active — Actions: calendar_list, send_email." in reminder
    assert "Emit plain-text `<tool_call>" in reminder
    assert "no built-in extensions" in reminder
    assert "user commands" not in reminder.lower()
    assert "shell" not in reminder.lower()
    assert len(reminder) < 260


def test_router_first_ordering_and_no_duplicate_turn1_sticky_reminder() -> None:
    import asyncio
    import tempfile

    from gemini_web_gateway.stream_prompt_prep import prepare_attempt_prompt_and_attachments
    from gemini_web_gateway.tool_protocol import _PreparedMessage, _serialize_fresh_prompt

    tools_inst = _format_tools_instructions(
        [{"name": "lookup_sku", "description": "Look up SKU stock", "parameters": {"type": "object"}}],
        None,
    )
    msg = _PreparedMessage(role="user", fingerprint="fp1", text="Check SKU-8820")
    fresh = _serialize_fresh_prompt(f"You are a retail assistant.\n\n{tools_inst}", [msg])
    assert fresh.startswith("Action Routing Protocol:")
    assert fresh.index("Action Routing Protocol:") < fresh.index("Session Context:\nYou are a retail assistant.")
    assert fresh.index("Session Context:\nYou are a retail assistant.") < fresh.index(
        "Latest user request:\nCheck SKU-8820"
    )

    async def _no_attach(_td: str, _msgs: list[Any]) -> list[str]:
        return []

    with tempfile.TemporaryDirectory() as td:
        attempt_prompt, _, used_spill, _ = asyncio.run(
            prepare_attempt_prompt_and_attachments(
                prompt_text=fresh,
                latest_user_text="Check SKU-8820",
                latest_user_goal="Check SKU-8820",
                tools_bridge=tools_inst,
                inline_budget=100_000,
                allowed_tools={"lookup_sku"},
                existing_meta=None,
                temp_dir=td,
                attach_msgs=[msg],
                materialize_fn=_no_attach,
            )
        )
    assert used_spill is False
    # Unspilled Turn-1 fresh prompt MUST NOT append redundant sticky reminder at the end.
    assert "[API Router Active" not in attempt_prompt


def test_pure_chat_has_zero_wrapper_and_neutral_context_spill(monkeypatch: Any) -> None:
    import shutil

    from gemini_web_gateway.tool_protocol import _PreparedMessage, _serialize_fresh_prompt
    from gemini_web_gateway.tool_protocol_media import _spill_large_prompt_to_file

    # Pure 1-on-1 chat with no system prompt and no tools injects zero wrapper text.
    msg = _PreparedMessage(role="user", fingerprint="fp1", text="Summarize the Roman Republic in 3 bullets.")
    assert _serialize_fresh_prompt("", [msg]) == "Summarize the Roman Republic in 3 bullets."

    # Pure 1-on-1 chat spilled to message.txt must NOT mention tools or tool definitions.
    monkeypatch.setenv("GEMINI_API_CONTEXT_FILE_BYTES", "120")
    large_chat = ("Earlier conversation turn.\n" * 20) + "\nWhat should I read next?"
    wrapper, ctx_path, ctx_tmp = _spill_large_prompt_to_file(large_chat, "What should I read next?")
    try:
        assert ctx_path is not None and ctx_path.is_file()
        assert "message.txt" in wrapper
        assert "What should I read next?" in wrapper
        assert "tool definitions" not in wrapper.lower()
        assert "active tools" not in wrapper.lower()
        assert "tool" not in wrapper.lower()
    finally:
        if ctx_tmp is not None:
            shutil.rmtree(ctx_tmp, ignore_errors=True)
