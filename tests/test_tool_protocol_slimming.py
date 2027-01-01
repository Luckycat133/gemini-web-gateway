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


def test_tools_instructions_include_action_first_and_no_web_widgets_rule() -> None:
    tools = _make_sample_tools(2)
    rendered = _format_tools_instructions(tools, None)

    expected_rule = (
        "- When an available client tool can perform the task directly, emit `<tool_call>` instead of giving "
        "shell/code instructions for the user to run; never emit proprietary UI XML tags."
    )
    assert expected_rule in rendered
    assert "<Questionnaire>" not in rendered
    assert "<Steps>" not in rendered

    reminder = _format_sticky_tool_reminder({"Bash", "Read"})
    assert "directly instead of user commands" in reminder
    assert "<tool_call>" in reminder
    assert "built-in Gemini tools/extensions" in reminder
