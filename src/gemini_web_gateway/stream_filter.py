"""Stream delta accumulation, tag filtering, keepalive pumping, and failure detection."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import aclosing, suppress
import json
import re
from typing import Any
import uuid

from gemini_web_core.services.streams import StreamTextAccumulator

from .refusal_detector import (
    _CANNED_REFUSAL_RE,
    _CANNED_REFUSAL_REPLIES,
    _CAP_READ_OR_FS_RE,
    _CAP_SHELL_RE,
    _CAP_WRITE_RE,
    _FENCED_CODE_BLOCK_RE,
    _INLINE_CODE_TOKEN_RE,
    _LEADING_BOILERPLATE_RE,
    _NATIVE_ACTION_CARD_URL_RE,
    _NATIVE_NOTEBOOK_URL_RE,
    _ORPHAN_CLOSE_TAG_PREFIX_RE,
    _ORPHAN_CLOSE_TAG_SUFFIX_RE,
    _PROVISIONAL_BUFFER_MAX_CHARS,
    _TOOL_AMNESIA_EN_RE,
    _TOOL_AMNESIA_LEAD_WINDOW_CHARS,
    _TOOL_AMNESIA_NATIVE_LEAK_RE,
    _TOOL_AMNESIA_PROVISIONAL_SCAN_CHARS,
    _TOOL_AMNESIA_ZH_RE,
    _TRANSIENT_FAILURE_PHRASES,
    _TRANSIENT_FAILURE_PREFIX_RE,
    _TRANSIENT_FAILURE_REPEAT_RE,
    _TRANSIENT_FAILURE_SUFFIX_RE,
    _UNCLOSED_FENCE_RE,
    _has_transient_failure_keyword,
    _has_unquoted_native_notebook_url,
    _http_api_attr,
    _is_native_action_card_reply,
    _is_quoted_match,
    _is_retryable_canned_refusal,
    _is_tool_amnesia_refusal,
    _is_transient_failure_prefix,
    _is_transient_generation_failure,
    _is_truncated_unclosed_tool_call,
    _match_permitted_for_allowed_tools,
    _normalize_ws,
    _should_hold_provisional_buffer,
    _strip_amnesia_scan_copy,
    _strip_transient_generation_failure_suffix,
)

_SSE_KEEPALIVE_INTERVAL_SECONDS = 20.0


class _FieldDeltaAccumulator(StreamTextAccumulator):
    """Stream accumulator configurable for either text or thoughts fields."""

    def __init__(self, delta_attr: str = "text_delta", full_attr: str = "text") -> None:
        super().__init__()
        self._delta_attr = delta_attr
        self._full_attr = full_attr

    def consume(self, response: Any) -> str:
        self._chunk_count += 1
        delta = self._text_value(response, self._delta_attr)
        full_text = self._text_value(response, self._full_attr)
        if delta:
            piece = self._consume_explicit_delta(delta, full_text)
        elif full_text:
            piece = self._consume_unlabelled_text(
                full_text,
                is_cumulative=bool(getattr(response, "is_cumulative", False)),
            )
        else:
            piece = ""
        if piece:
            self._text += piece
            self._emitted_piece_count += 1
        else:
            self._duplicate_chunk_count += 1
        return piece


__all__ = [
    "_CANNED_REFUSAL_RE",
    "_CANNED_REFUSAL_REPLIES",
    "_CAP_READ_OR_FS_RE",
    "_CAP_SHELL_RE",
    "_CAP_WRITE_RE",
    "_FENCED_CODE_BLOCK_RE",
    "_FieldDeltaAccumulator",
    "_INLINE_CODE_TOKEN_RE",
    "_LEADING_BOILERPLATE_RE",
    "_NATIVE_ACTION_CARD_URL_RE",
    "_NATIVE_NOTEBOOK_URL_RE",
    "_ORPHAN_CLOSE_TAG_PREFIX_RE",
    "_ORPHAN_CLOSE_TAG_SUFFIX_RE",
    "_PROVISIONAL_BUFFER_MAX_CHARS",
    "_SSE_KEEPALIVE_INTERVAL_SECONDS",
    "_StreamLease",
    "_StreamTagFilter",
    "_TOOL_AMNESIA_EN_RE",
    "_TOOL_AMNESIA_LEAD_WINDOW_CHARS",
    "_TOOL_AMNESIA_NATIVE_LEAK_RE",
    "_TOOL_AMNESIA_PROVISIONAL_SCAN_CHARS",
    "_TOOL_AMNESIA_ZH_RE",
    "_TRANSIENT_FAILURE_PHRASES",
    "_TRANSIENT_FAILURE_PREFIX_RE",
    "_TRANSIENT_FAILURE_REPEAT_RE",
    "_TRANSIENT_FAILURE_SUFFIX_RE",
    "_UNCLOSED_FENCE_RE",
    "_has_transient_failure_keyword",
    "_has_unquoted_native_notebook_url",
    "_http_api_attr",
    "_is_native_action_card_reply",
    "_is_quoted_match",
    "_is_retryable_canned_refusal",
    "_is_tool_amnesia_refusal",
    "_is_transient_failure_prefix",
    "_is_transient_generation_failure",
    "_is_truncated_unclosed_tool_call",
    "_iter_with_keepalive",
    "_match_permitted_for_allowed_tools",
    "_normalize_ws",
    "_should_hold_provisional_buffer",
    "_strip_amnesia_scan_copy",
    "_strip_transient_generation_failure_suffix",
]


class _StreamTagFilter:
    """Incrementally strip <FollowUp .../> UI tags and parse <tool_call>...</tool_call> blocks."""

    _ORPHAN_JSON_MAX_BUFFER_CHARS = 262_144
    _HEX_ESCAPE_RE = re.compile(r"(?<!\\)((?:\\\\)*)\\x([0-9a-fA-F]{2})")
    _INT_TOKEN_RE = re.compile(r"-?(?:0|[1-9][0-9]*)")
    _ORPHAN_NAME_VALUE_RE = re.compile(r'\A\{\s*"name"\s*:\s*"([^"\\]+)"')
    _ORPHAN_NAME_PREFIX_RE = re.compile(
        r'\A\{\s*(?:"(?:n(?:a(?:m(?:e(?:"(?:\s*:\s*(?:"[^"\\]*)?)?)?)?)?)?)?)?\Z'
    )

    def __init__(self, allowed_tools: set[str]) -> None:
        self._allowed_tools = allowed_tools
        self._buf = ""
        self._pending_ws = ""
        self._last_was_stripped_tag = False
        self._in_code_fence = False
        self._fence_marker = ""
        self._line_buf = ""
        self._has_emitted_text = False

    def _update_code_fence_state(self, text: str) -> None:
        """Track markdown fenced code blocks (``` / ~~~) so prose/code examples are never rewritten."""
        if not text:
            return
        combined = self._line_buf + text
        lines = combined.splitlines(keepends=True)
        self._line_buf = ""
        for line in lines:
            if not line.endswith(("\n", "\r")):
                self._line_buf = line
                continue
            stripped = line.rstrip("\r\n").lstrip(" ")
            indent = len(line.rstrip("\r\n")) - len(stripped)
            if indent <= 3 and stripped:
                if not self._in_code_fence and (stripped.startswith("```") or stripped.startswith("~~~")):
                    marker_ch = stripped[0]
                    marker_len = len(stripped) - len(stripped.lstrip(marker_ch))
                    if marker_len >= 3:
                        self._in_code_fence = True
                        self._fence_marker = marker_ch * marker_len
                elif self._in_code_fence and self._fence_marker and stripped.startswith(self._fence_marker):
                    rest = stripped.lstrip(self._fence_marker[0]).strip()
                    if not rest:
                        self._in_code_fence = False
                        self._fence_marker = ""

    def feed(self, chunk: str) -> list[tuple[str, Any]]:
        if not chunk:
            return []
        self._buf += chunk
        return self._drain(final=False)

    def has_pending_tool_call(self) -> bool:
        """Return True when _buf holds an in-flight <tool_call>, [tool_call], or fallback tool-call prefix."""
        if not self._buf or not self._allowed_tools:
            return False
        lower = self._buf.lower()
        if "<tool_call" in lower or "[tool_call" in lower:
            return True
        if not self._in_code_fence:
            stripped = self._buf.lstrip()
            if stripped.startswith("{") or stripped.startswith("```") or stripped.startswith("call:default_api:"):
                return True
        return len(lower) >= 2 and any(tag.startswith(lower) for tag in ("<tool_call", "[tool_call"))

    _NATIVE_CALL_PREFIX_RE = re.compile(r"\Acall:default_api:([A-Za-z0-9_.:-]+)\s*(?=\{)")

    def _consume_native_dsl_tool_call(self, *, final: bool) -> tuple[int | None, list[tuple[str, Any]]]:
        """Recover leaked Gemini native `call:default_api:<allowed_tool>{...}` tool calls."""
        if not self._allowed_tools or self._in_code_fence or not self._buf.startswith("call:default_api:"):
            return 0, []
        match = self._NATIVE_CALL_PREFIX_RE.match(self._buf)
        if match is None:
            if not final and len(self._buf) < 96 and "\n" not in self._buf:
                return None, []
            return 0, []
        tool_name = match.group(1).strip()
        if tool_name not in self._allowed_tools:
            return 0, []
        decoder = json.JSONDecoder()
        try:
            args, end_idx = decoder.raw_decode(self._buf, match.end())
        except json.JSONDecodeError:
            if not final and len(self._buf) <= self._ORPHAN_JSON_MAX_BUFFER_CHARS:
                return None, []
            return 0, []
        if not isinstance(args, dict):
            return 0, []
        return (
            self._skip_surrounding_blank_lines(end_idx),
            [
                (
                    "tool_use",
                    {
                        "id": f"toolu_{uuid.uuid4().hex[:24]}",
                        "name": tool_name,
                        "input": self._unwrap_self_links(args),
                    },
                )
            ],
        )

    def _consume_fenced_json_tool_call(self, *, final: bool) -> tuple[int | None, list[tuple[str, Any]]]:
        """Recover standalone ```json {"name":"<allowed_tool>", ...} ``` calls without hijacking prose code blocks."""
        if not self._allowed_tools or self._in_code_fence or self._has_emitted_text or not self._buf.startswith("```"):
            return 0, []
        nl = self._buf.find("\n")
        if nl < 0:
            return (None, []) if (not final and len(self._buf) < 16) else (0, [])
        header = self._buf[:nl].strip().lower()
        if header not in {"```", "```json"}:
            return 0, []
        body = self._buf[nl + 1 :]
        body_stripped = body.lstrip(" \t\r\n")
        if not body_stripped:
            return (None, []) if (not final and len(self._buf) < 64) else (0, [])
        if not body_stripped.startswith("{"):
            return 0, []
        name_match = self._ORPHAN_NAME_VALUE_RE.match(body_stripped)
        if name_match is None:
            if not final and len(body_stripped) < 96 and self._ORPHAN_NAME_PREFIX_RE.match(body_stripped):
                return None, []
            return 0, []
        if name_match.group(1).strip() not in self._allowed_tools:
            return 0, []
        close_idx = self._buf.find("\n```", nl)
        if close_idx < 0:
            if not final and len(self._buf) <= self._ORPHAN_JSON_MAX_BUFFER_CHARS:
                return None, []
            return 0, []
        after_fence = close_idx + 4
        while after_fence < len(self._buf) and self._buf[after_fence] in {"`", " ", "\t"}:
            after_fence += 1
        inner = self._buf[nl + 1 : close_idx].strip()
        try:
            loaded = json.loads(inner)
        except json.JSONDecodeError:
            return 0, []
        if not isinstance(loaded, dict):
            return 0, []
        parsed = self._parse_tool_call_json(inner)
        if parsed is None:
            return 0, []
        return self._skip_surrounding_blank_lines(after_fence), [("tool_use", parsed)]

    def finalize(self) -> list[tuple[str, Any]]:
        events = self._drain(final=True)
        if self._buf:
            self._emit_text_events(self._buf, events)
            self._buf = ""
        if self._pending_ws and not self._last_was_stripped_tag:
            events.append(("text", self._pending_ws))
        self._pending_ws = ""
        return events

    def _emit_text_events(self, text: str, out: list[tuple[str, Any]]) -> None:
        if not text:
            return
        self._update_code_fence_state(text)
        if not text.strip("\r\n"):
            self._pending_ws += text
            return
        combined = f"{self._pending_ws}{text}"
        stripped = combined.rstrip("\r\n")
        trailing = combined[len(stripped) :]
        if stripped:
            out.append(("text", stripped))
            self._last_was_stripped_tag = False
            if stripped.strip():
                self._has_emitted_text = True
        self._pending_ws = trailing

    def _drain(self, *, final: bool) -> list[tuple[str, Any]]:
        out: list[tuple[str, Any]] = []
        while self._buf:
            lt = self._buf.find("<")
            lb = self._buf.find("[") if self._allowed_tools else -1
            lbrace = self._buf.find("{") if (self._allowed_tools and not self._in_code_fence) else -1
            fence_pos = self._buf.find("```") if (self._allowed_tools and not self._in_code_fence) else -1
            native_pos = (
                self._buf.find("call:default_api:") if (self._allowed_tools and not self._in_code_fence) else -1
            )
            candidates = [pos for pos in (lt, lb, lbrace, fence_pos, native_pos) if pos >= 0]
            if not candidates:
                if not final and self._allowed_tools and not self._in_code_fence:
                    hold = 0
                    if self._buf.endswith("``"):
                        hold = 2
                    elif self._buf.endswith("`"):
                        hold = 1
                    else:
                        for prefix_len in range(min(16, len(self._buf)), 3, -1):
                            if "call:default_api:".startswith(self._buf[-prefix_len:]):
                                hold = prefix_len
                                break
                    if hold > 0:
                        if len(self._buf) > hold:
                            self._emit_text_events(self._buf[:-hold], out)
                            self._buf = self._buf[-hold:]
                        break
                self._emit_text_events(self._buf, out)
                self._buf = ""
                break
            marker_pos = min(candidates)
            if marker_pos > 0:
                self._emit_text_events(self._buf[:marker_pos], out)
                self._buf = self._buf[marker_pos:]
                if self._in_code_fence and (
                    self._buf.startswith("{")
                    or self._buf.startswith("```")
                    or self._buf.startswith("call:default_api:")
                ):
                    self._emit_text_events(self._buf[0], out)
                    self._buf = self._buf[1:]
                    continue

            lower = self._buf.lower()
            if self._allowed_tools and not self._in_code_fence and self._buf.startswith("call:default_api:"):
                consumed, parsed_events = self._consume_native_dsl_tool_call(final=final)
                if consumed is None:
                    break
                if consumed > 0 and parsed_events:
                    self._pending_ws = ""
                    self._last_was_stripped_tag = True
                    out.extend(parsed_events)
                    self._buf = self._buf[consumed:]
                    continue

            if self._allowed_tools and not self._in_code_fence and self._buf.startswith("```"):
                consumed, parsed_events = self._consume_fenced_json_tool_call(final=final)
                if consumed is None:
                    break
                if consumed > 0 and parsed_events:
                    self._pending_ws = ""
                    self._last_was_stripped_tag = True
                    out.extend(parsed_events)
                    self._buf = self._buf[consumed:]
                    continue
            if not self._in_code_fence:
                if lower.startswith("<followup"):
                    after_name = self._buf[9:10]
                    if not after_name:
                        if not final:
                            break
                    elif after_name.isspace() or after_name in {"/", ">"}:
                        consumed = self._consume_ui_widget_tag("followup", final=final)
                        if consumed is None:
                            break
                        self._pending_ws = ""
                        self._last_was_stripped_tag = True
                        self._buf = self._buf[max(1, consumed):]
                        continue
                elif lower.startswith("<elicitationsgroup"):
                    after_name = self._buf[18:19]
                    if not after_name:
                        if not final:
                            break
                    elif after_name.isspace() or after_name in {"/", ">"}:
                        consumed = self._consume_ui_widget_tag("elicitationsgroup", final=final)
                        if consumed is None:
                            break
                        self._pending_ws = ""
                        self._last_was_stripped_tag = True
                        self._buf = self._buf[max(1, consumed):]
                        continue
                elif lower.startswith("<templatewidget"):
                    after_name = self._buf[15:16]
                    if not after_name:
                        if not final:
                            break
                    elif after_name.isspace() or after_name in {"/", ">"}:
                        consumed = self._consume_ui_widget_tag("templatewidget", final=final)
                        if consumed is None:
                            break
                        self._pending_ws = ""
                        self._last_was_stripped_tag = True
                        self._buf = self._buf[max(1, consumed):]
                        continue
                elif lower.startswith("<image"):
                    after_name = self._buf[6:7]
                    if not after_name:
                        if not final:
                            break
                    elif after_name.isspace() or after_name in {"/", ">"}:
                        consumed = self._consume_ui_widget_tag(
                            "image",
                            final=final,
                            require_open_substring="image_agent_tag_",
                        )
                        if consumed is None:
                            break
                        if consumed > 0:
                            self._pending_ws = ""
                            self._last_was_stripped_tag = True
                            self._buf = self._buf[consumed:]
                            continue

            if self._allowed_tools and not self._in_code_fence and (
                lower.startswith("</tool_call>") or lower.startswith("[/tool_call]")
            ):
                if self._last_was_stripped_tag:
                    consumed = self._skip_surrounding_blank_lines(12)
                    self._pending_ws = ""
                    self._buf = self._buf[max(1, consumed):]
                    continue

            if self._allowed_tools and not self._in_code_fence and lower.startswith("<stop_after_tool_use>"):
                if self._last_was_stripped_tag:
                    consumed = self._skip_surrounding_blank_lines(len("<stop_after_tool_use>"))
                    self._pending_ws = ""
                    self._buf = self._buf[max(1, consumed):]
                    continue

            if self._allowed_tools and not self._in_code_fence and self._buf.startswith("{"):
                consumed, parsed_events = self._consume_orphan_tool_call(final=final)
                if consumed is None:
                    break
                if consumed > 0 and parsed_events:
                    self._pending_ws = ""
                    self._last_was_stripped_tag = True
                    out.extend(parsed_events)
                    self._buf = self._buf[consumed:]
                    continue

            if self._allowed_tools and (lower.startswith("<tool_call") or lower.startswith("[tool_call")):
                is_bracket = lower.startswith("[")
                close_delim = "]" if is_bracket else ">"
                after_name = self._buf[10:11]
                if not after_name:
                    if not final:
                        break
                elif after_name.isspace() or after_name == close_delim:
                    consumed, parsed_events = self._consume_tool_call(final=final, is_bracket=is_bracket)
                    if consumed is None:
                        break
                    if parsed_events and all(k == "tool_use" for k, _ in parsed_events):
                        self._pending_ws = ""
                        self._last_was_stripped_tag = True
                        out.extend(parsed_events)
                    else:
                        for ev_kind, ev_payload in parsed_events:
                            if ev_kind == "text":
                                self._emit_text_events(str(ev_payload), out)
                            else:
                                out.append((ev_kind, ev_payload))
                    self._buf = self._buf[max(1, consumed):]
                    continue

            if not final and self._is_possible_tag_prefix(lower):
                break

            self._emit_text_events(self._buf[0], out)
            self._buf = self._buf[1:]
        return out

    def _is_possible_tag_prefix(self, lower: str) -> bool:
        ui_prefixes = (
            [] if self._in_code_fence else ["<followup", "<elicitationsgroup", "<templatewidget", "<image"]
        )
        prefixes = (
            [*ui_prefixes, "<tool_call", "[tool_call", "</tool_call>", "[/tool_call]", "<stop_after_tool_use>"]
            if self._allowed_tools
            else ui_prefixes
        )
        return any(target.startswith(lower) for target in prefixes)

    def _consume_orphan_tool_call(self, *, final: bool) -> tuple[int | None, list[tuple[str, Any]]]:
        """Recover `{"name": "<allowed_tool>", ...}\\n</tool_call>` when opening `<tool_call>` was omitted."""
        if not self._allowed_tools or self._in_code_fence or not self._buf.startswith("{"):
            return 0, []
        name_match = self._ORPHAN_NAME_VALUE_RE.match(self._buf)
        if name_match is None:
            if not final and len(self._buf) < 96 and self._ORPHAN_NAME_PREFIX_RE.match(self._buf):
                return None, []
            return 0, []
        tool_name = name_match.group(1).strip()
        if tool_name not in self._allowed_tools:
            return 0, []

        lower_buf = self._buf.lower()
        close_idx, close_len = self._find_next_tool_call_close(lower_buf, name_match.end())
        next_open = self._find_next_tool_call_open(lower_buf, name_match.end())
        if close_idx < 0:
            if final or next_open >= 0 or len(self._buf) > self._ORPHAN_JSON_MAX_BUFFER_CHARS:
                return 0, []
            if "\n```" in self._buf or "\n~~~" in self._buf:
                return 0, []
            return None, []
        if 0 <= next_open < close_idx:
            return 0, []
        parsed = self._parse_tool_call_json(self._buf[:close_idx])
        if parsed is None:
            return 0, []
        return self._skip_surrounding_blank_lines(close_idx + close_len), [("tool_use", parsed)]

    def _consume_ui_widget_tag(
        self,
        tag_name: str,
        *,
        final: bool,
        require_open_substring: str | None = None,
    ) -> int | None:
        name_len = len(tag_name) + 1  # "<" + tag_name
        after_name = self._buf[name_len : name_len + 1]
        if not after_name:
            return 0 if final else None
        if not (after_name.isspace() or after_name in {"/", ">"}):
            return None if not final else 0

        open_end, self_closing = self._find_open_tag_end(self._buf)
        if open_end is None:
            if require_open_substring is not None and final:
                return 0
            return len(self._buf) if final else None
        if require_open_substring is not None and require_open_substring not in self._buf[:open_end].lower():
            return 0
        if self_closing:
            return self._skip_surrounding_blank_lines(open_end)

        close_tag = f"</{tag_name}>"
        close_idx = self._buf.lower().find(close_tag, open_end)
        if close_idx < 0:
            return len(self._buf) if final else None
        return self._skip_surrounding_blank_lines(close_idx + len(close_tag))

    def _consume_followup(self, *, final: bool) -> int | None:
        return self._consume_ui_widget_tag("followup", final=final)

    @staticmethod
    def _find_next_tool_call_open(lower_buf: str, start: int) -> int:
        best = -1
        for needle, close_ch in (("<tool_call", ">"), ("[tool_call", "]")):
            pos = start
            while True:
                idx = lower_buf.find(needle, pos)
                if idx < 0:
                    break
                after = lower_buf[idx + 10 : idx + 11]
                if not after or after.isspace() or after == close_ch:
                    if best < 0 or idx < best:
                        best = idx
                    break
                pos = idx + 10
        return best

    @staticmethod
    def _find_next_tool_call_close(lower_buf: str, start: int) -> tuple[int, int]:
        best_idx = -1
        best_len = 0
        for tag in ("</tool_call>", "[/tool_call]"):
            idx = lower_buf.find(tag, start)
            if idx >= 0 and (best_idx < 0 or idx < best_idx):
                best_idx = idx
                best_len = len(tag)
        return best_idx, best_len

    def _consume_tool_call(self, *, final: bool, is_bracket: bool = False) -> tuple[int | None, list[tuple[str, Any]]]:
        close_delim = "]" if is_bracket else ">"
        after_name = self._buf[10:11]
        if not after_name:
            return (0, []) if final else (None, [])
        if not (after_name.isspace() or after_name == close_delim):
            open_tok = "[tool_call" if is_bracket else "<tool_call"
            return (0, [("text", open_tok)]) if final else (0, [("text", self._buf[0])])

        open_end, _ = self._find_open_tag_end(self._buf, close_char=close_delim)
        if open_end is None:
            if final:
                raw = self._buf
                return len(raw), [("text", raw)]
            return None, []

        lower_buf = self._buf.lower()
        search_from = open_end
        first_close_idx = -1
        first_close_len = len("</tool_call>")
        while True:
            close_idx, close_len = self._find_next_tool_call_close(lower_buf, search_from)
            if close_idx < 0:
                if final:
                    next_open = self._find_next_tool_call_open(lower_buf, open_end)
                    if next_open >= 0 and (first_close_idx < 0 or next_open < first_close_idx):
                        parsed_before = self._parse_tool_calls(self._buf[open_end:next_open])
                        if parsed_before:
                            return next_open, [("tool_use", c) for c in parsed_before]
                        return next_open, [("text", self._buf[:next_open])]
                    if first_close_idx >= 0:
                        end_idx = first_close_idx + first_close_len
                        return end_idx, [("text", self._buf[:end_idx])]
                    parsed_eof = self._parse_tool_calls(self._buf[open_end:])
                    if parsed_eof:
                        return len(self._buf), [("tool_use", c) for c in parsed_eof]
                    raw = self._buf
                    return len(raw), [("text", raw)]
                return None, []
            if first_close_idx < 0:
                first_close_idx = close_idx
                first_close_len = close_len
            end_idx = close_idx + close_len
            parsed_calls = self._parse_tool_calls(self._buf[open_end:close_idx])
            if parsed_calls:
                return self._skip_surrounding_blank_lines(end_idx), [("tool_use", c) for c in parsed_calls]
            # If the model forgot </tool_call> on the first call and started another <tool_call>/[tool_call]
            # before this closing tag, try parsing up to the next open tag so neither call is lost.
            next_open = self._find_next_tool_call_open(lower_buf, open_end)
            if 0 <= next_open < close_idx:
                parsed_before = self._parse_tool_calls(self._buf[open_end:next_open])
                if parsed_before:
                    return next_open, [("tool_use", c) for c in parsed_before]
            search_from = end_idx

    def _skip_surrounding_blank_lines(self, pos: int) -> int:
        while pos < len(self._buf) and self._buf[pos] in {"\r", "\n"}:
            pos += 1
        return pos

    @staticmethod
    def _find_open_tag_end(text: str, *, close_char: str = ">") -> tuple[int | None, bool]:
        in_quote: str | None = None
        escaped = False
        for i in range(1, len(text)):
            ch = text[i]
            if escaped:
                escaped = False
                continue
            if ch == "\\" and in_quote is not None:
                escaped = True
                continue
            if ch in {'"', "'"}:
                if in_quote is None:
                    in_quote = ch
                elif in_quote == ch:
                    in_quote = None
                continue
            if ch == close_char and in_quote is None:
                self_closing = i > 0 and text[i - 1] == "/"
                return i + 1, self_closing
        return None, False

    _XML_FUNC_RE = re.compile(
        r"<(?:function\s*=\s*|invoke\s+name\s*=\s*)[\"']?([A-Za-z0-9_.:-]+)[\"']?\s*>(.*?)(?:</(?:function|invoke)>|\Z)",
        re.DOTALL | re.IGNORECASE,
    )
    _XML_PARAM_RE = re.compile(
        r"<parameter(?:\s*=\s*|\s+name\s*=\s*)[\"']?([A-Za-z0-9_.:-]+)[\"']?\s*>(.*?)</parameter>",
        re.DOTALL | re.IGNORECASE,
    )
    _CITE_MARKER_RE = re.compile(r"\[cite:\s*[0-9,\s]+\]")
    _SELF_LINK_RE = re.compile(r"\[?((?:https?://)[^\]\s\"']+?)\]\(\1\)")

    @classmethod
    def _unwrap_self_links(cls, value: Any) -> Any:
        """Undo Gemini Web auto-linkification `[url](url)` inside tool-call arguments."""
        if isinstance(value, str):
            prev = value
            while True:
                updated = cls._SELF_LINK_RE.sub(r"\1", prev)
                if updated == prev:
                    return updated
                prev = updated
        if isinstance(value, list):
            return [cls._unwrap_self_links(item) for item in value]
        if isinstance(value, dict):
            return {k: cls._unwrap_self_links(v) for k, v in value.items()}
        return value

    def _build_tool_use_from_dict(self, payload: dict[str, Any]) -> dict[str, Any] | None:
        name = str(payload.get("name") or "").strip()
        if name not in self._allowed_tools:
            return None
        raw_args = payload.get("arguments")
        if raw_args is None:
            raw_args = payload.get("input")
        if raw_args is None:
            raw_args = payload.get("parameters")
        if isinstance(raw_args, str):
            raw_args = self._try_load_json_dict(raw_args)
        elif raw_args is None:
            raw_args = {}
        if not isinstance(raw_args, dict):
            return None
        return {
            "id": f"toolu_{uuid.uuid4().hex[:24]}",
            "name": name,
            "input": self._unwrap_self_links(raw_args),
        }

    def _clean_tool_call_inner(self, inner: str) -> str:
        candidate = inner.strip()
        if candidate.startswith("```"):
            first_nl = candidate.find("\n")
            if first_nl >= 0:
                candidate = candidate[first_nl + 1 :]
            if candidate.rstrip().endswith("```"):
                candidate = candidate.rstrip()[:-3].strip()
        return self._CITE_MARKER_RE.sub("", candidate).strip()

    def _parse_tool_calls(self, inner: str) -> list[dict[str, Any]]:
        """Parse 1..N tool calls from `<tool_call>...</tool_call>` (single object, JSON array, or NDJSON)."""
        single = self._parse_tool_call_json(inner)
        if single is not None:
            return [single]

        cleaned = self._clean_tool_call_inner(inner)
        if not cleaned:
            return []
        candidates = [cleaned]
        unlinked = self._unwrap_self_links(cleaned)
        if unlinked != cleaned:
            candidates.append(unlinked)
        repaired_cleaned = self._repair_invalid_json_escapes(cleaned)
        if repaired_cleaned not in candidates:
            candidates.append(repaired_cleaned)
        if unlinked != cleaned:
            repaired_unlinked = self._repair_invalid_json_escapes(unlinked)
            if repaired_unlinked not in candidates:
                candidates.append(repaired_unlinked)

        for text in candidates:
            # 1. JSON array of tool calls: [{"name": ...}, {"name": ...}]
            if text.startswith("["):
                for strict in (True, False):
                    try:
                        loaded = json.loads(text, strict=strict)
                    except Exception:
                        continue
                    if isinstance(loaded, list):
                        built = [
                            item
                            for entry in loaded
                            if isinstance(entry, dict)
                            and (item := self._build_tool_use_from_dict(entry)) is not None
                        ]
                        if built:
                            return built

            # 2. Multi-object NDJSON / concatenated objects inside one <tool_call>...</tool_call>
            first_brace = text.find("{")
            if first_brace < 0:
                continue
            for strict in (True, False):
                decoder = json.JSONDecoder(strict=strict)
                pos = first_brace
                n = len(text)
                calls: list[Any] = []
                parsed_all = True
                while pos < n:
                    while pos < n and text[pos] in " \t\r\n,;":
                        pos += 1
                    if pos >= n:
                        break
                    if text[pos] != "{":
                        parsed_all = False
                        break
                    try:
                        obj, next_pos = decoder.raw_decode(text, pos)
                    except json.JSONDecodeError:
                        parsed_all = False
                        break
                    if not isinstance(obj, dict):
                        parsed_all = False
                        break
                    built = self._build_tool_use_from_dict(obj)  # type: ignore[assignment,no-redef]
                    if built is None:
                        parsed_all = False
                        break
                    calls.append(built)
                    pos = next_pos
                if calls and parsed_all:
                    return calls
        return []

    def _parse_tool_call_json(self, inner: str) -> dict[str, Any] | None:
        cleaned = self._clean_tool_call_inner(inner)
        payload = self._try_load_json_dict(cleaned)
        if payload is None:
            unlinked = self._unwrap_self_links(cleaned)
            if unlinked != cleaned:
                payload = self._try_load_json_dict(unlinked)
                cleaned = unlinked
        if payload is None:
            first_brace = cleaned.find("{")
            last_brace = cleaned.rfind("}")
            if first_brace >= 0 and last_brace > first_brace:
                payload = self._try_load_json_dict(cleaned[first_brace : last_brace + 1])
        if payload is None:
            return self._parse_tool_call_xml(cleaned)
        return self._build_tool_use_from_dict(payload)

    def _parse_tool_call_xml(self, candidate: str) -> dict[str, Any] | None:
        """Accept fallback <function=Name><parameter=k>v</parameter></function> tool calls."""
        fn_match = self._XML_FUNC_RE.search(candidate)
        if fn_match is None:
            return None
        name = fn_match.group(1).strip()
        if name not in self._allowed_tools:
            return None
        body = fn_match.group(2)
        args: dict[str, Any] = {}
        for param_match in self._XML_PARAM_RE.finditer(body):
            key = param_match.group(1).strip()
            raw_val = param_match.group(2)
            if raw_val.startswith("\r\n"):
                raw_val = raw_val[2:]
            elif raw_val.startswith("\n"):
                raw_val = raw_val[1:]
            if raw_val.endswith("\r\n"):
                raw_val = raw_val[:-2]
            elif raw_val.endswith("\n"):
                raw_val = raw_val[:-1]
            stripped_val = raw_val.strip()
            if stripped_val in {"true", "false", "null"} or (
                stripped_val and stripped_val[0] in {"[", "{"} and stripped_val[-1] in {"]", "}"}
            ):
                try:
                    args[key] = json.loads(stripped_val)
                    continue
                except Exception:
                    pass
            elif self._INT_TOKEN_RE.fullmatch(stripped_val) and raw_val == stripped_val:
                try:
                    args[key] = int(stripped_val)
                    continue
                except ValueError:
                    pass
            args[key] = raw_val
        return {
            "id": f"toolu_{uuid.uuid4().hex[:24]}",
            "name": name,
            "input": args,
        }

    @classmethod
    def _repair_hex_escapes(cls, raw: str) -> str:
        r"""Rewrite invalid JSON \xXX escapes (not double-escaped) to \u00XX."""
        return cls._HEX_ESCAPE_RE.sub(
            lambda m: f"{m.group(1)}\\u00{m.group(2)}",
            raw,
        )

    @classmethod
    def _repair_invalid_json_escapes(cls, raw: str) -> str:
        r"""Repair invalid JSON escapes inside string literals while preserving valid escapes."""
        text = cls._repair_hex_escapes(raw)
        out: list[str] = []
        in_str = False
        i = 0
        n = len(text)
        valid_simple = {'"', '\\', '/', 'b', 'f', 'n', 'r', 't'}
        hex_digits = set("0123456789abcdefABCDEF")
        while i < n:
            ch = text[i]
            if not in_str:
                out.append(ch)
                if ch == '"':
                    in_str = True
                i += 1
                continue
            if ch == '"':
                out.append(ch)
                in_str = False
                i += 1
                continue
            if ch != '\\':
                out.append(ch)
                i += 1
                continue
            if i + 1 >= n:
                out.append('\\\\')
                i += 1
                continue
            nxt = text[i + 1]
            if nxt in valid_simple:
                out.append('\\')
                out.append(nxt)
                i += 2
                continue
            if (
                nxt == 'u'
                and i + 5 < n
                and all(text[k] in hex_digits for k in range(i + 2, i + 6))
            ):
                out.append(text[i : i + 6])
                i += 6
                continue
            out.append('\\\\')
            out.append(nxt)
            i += 2
        return "".join(out)

    @classmethod
    def _try_load_json_dict(cls, raw: str) -> dict[str, Any] | None:
        stripped = raw.strip()
        candidates = [raw]
        if stripped.startswith("{"):
            if stripped != raw:
                candidates.append(stripped)
            candidates.append(stripped + "}")
            candidates.append(stripped + "}}")
        for text in candidates:
            for strict in (True, False):
                try:
                    loaded = json.loads(text, strict=strict)
                except json.JSONDecodeError:
                    repaired = cls._repair_invalid_json_escapes(text)
                    if repaired != text:
                        try:
                            loaded = json.loads(repaired, strict=strict)
                        except Exception:
                            continue
                    else:
                        continue
                except Exception:
                    continue
                if isinstance(loaded, dict):
                    return loaded
        return None


async def _iter_with_keepalive(
    events: AsyncIterator[tuple[str, Any]],
    *,
    interval: float = _SSE_KEEPALIVE_INTERVAL_SECONDS,
) -> AsyncIterator[tuple[str, Any]]:
    """Pump upstream async events via a queue so keepalive timeouts never cancel the generator."""
    queue: asyncio.Queue[tuple[str, Any]] = asyncio.Queue()

    async def _producer() -> None:
        try:
            async with aclosing(events) as stream:  # type: ignore[type-var]
                async for item in stream:
                    await queue.put(("event", item))
            await queue.put(("eof", None))
        except asyncio.CancelledError:
            raise
        except BaseException as exc:  # noqa: BLE001
            await queue.put(("error", exc))

    task = asyncio.create_task(_producer())
    try:
        while True:
            try:
                kind, payload = await asyncio.wait_for(queue.get(), timeout=interval)
            except asyncio.TimeoutError:
                yield ("keepalive", None)
                continue
            if kind == "eof":
                break
            if kind == "error":
                raise payload
            yield payload
    finally:
        if not task.done():
            task.cancel()
        with suppress(asyncio.CancelledError, Exception, asyncio.TimeoutError):
            await asyncio.wait_for(task, timeout=2.0)


class _StreamLease:
    """Async iterable wrapper guaranteeing slot and cleanup release even if never started."""

    def __init__(
        self,
        stream: AsyncIterator[tuple[str, Any]],
        *,
        on_unstarted_close: Callable[[], Awaitable[None]],
        telemetry_state: dict[str, bool],
    ) -> None:
        self._stream = stream
        self._on_unstarted_close = on_unstarted_close
        self._telemetry_state = telemetry_state
        self._started = False
        self._closed = False

    @property
    def telemetry_recorded(self) -> bool:
        return bool(self._telemetry_state.get("recorded"))

    def __aiter__(self) -> AsyncIterator[tuple[str, Any]]:
        return self

    async def __anext__(self) -> tuple[str, Any]:
        self._started = True
        return await self._stream.__anext__()

    async def aclose(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            close_fn = getattr(self._stream, "aclose", None)
            if callable(close_fn):
                await close_fn()
        finally:
            if not self._started:
                await self._on_unstarted_close()
