"""Incremental stream tag filtering, code-fence tracking, and tool-call scanning."""

from __future__ import annotations

import re
from typing import Any

from .stream_filter_blocks import (
    _NATIVE_CALL_PREFIX_RE as _NATIVE_CALL_PREFIX_RE,
    _ORPHAN_NAME_PREFIX_RE as _ORPHAN_NAME_PREFIX_RE,
    _ORPHAN_NAME_VALUE_RE as _ORPHAN_NAME_VALUE_RE,
    _StreamBlockConsumersMixin,
    internal_guc_trailing_hold_len,
)
from .stream_filter_tools import _ToolCallParserMixin
from .stream_filter_widgets import (
    _StreamWidgetConsumerMixin,
    is_possible_pascal_widget_prefix,
)

_DRAIN_TOOLS_RE = re.compile(r"<|\[|\{|```|call:default_api:|https?://googleusercontent\.com/", re.IGNORECASE)
_DRAIN_FENCE_TOOLS_RE = re.compile(r"<|\[")
_DRAIN_PLAIN_RE = re.compile(r"<|https?://googleusercontent\.com/", re.IGNORECASE)
_NON_TICK_RUN_RE = re.compile(r"[^`]+")
_CALL_PREFIX_TAIL_CHARS = frozenset(":_acdefilpt")


def _store_partial_line(line: str) -> str:
    """Compress non-fence partial line to O(1) while preserving non-whitespace and backtick runs."""
    stripped = line.lstrip(" ")
    if stripped and (len(line) - len(stripped) > 3 or stripped[0] not in {"`", "~"}):
        return "X" if "`" not in line else _NON_TICK_RUN_RE.sub("X", line)
    return line


class _StreamTagFilter(_StreamBlockConsumersMixin, _StreamWidgetConsumerMixin, _ToolCallParserMixin):
    """Incrementally strip <FollowUp .../> UI tags and parse <tool_call>...</tool_call> blocks."""

    def __init__(self, allowed_tools: set[str]) -> None:
        self._allowed_tools = allowed_tools
        self._buf = ""
        self._pending_ws = ""
        self._last_was_stripped_tag = False
        self._after_rendered_block = False
        self._in_code_fence = False
        self._fence_marker = ""
        self._line_buf = ""
        self._has_emitted_text = False
        self._pending_batch_events: list[tuple[str, Any]] = []
        self._pending_batch_raw: list[str] = []

    def _update_code_fence_state(self, text: str) -> None:
        """Track markdown fenced code blocks (``` / ~~~) in O(len(text)) without O(N^2) line growth."""
        if not text:
            return
        if "\n" not in text and "\r" not in text:
            if self._line_buf == "X" and "`" not in text:
                return
            self._line_buf = _store_partial_line(self._line_buf + text)
            return

        lines = (self._line_buf + text).splitlines(keepends=True)
        self._line_buf = ""
        for line in lines:
            if not line.endswith(("\n", "\r")):
                self._line_buf = _store_partial_line(line)
                continue
            body = line.rstrip("\r\n")
            stripped = body.lstrip(" ")
            if len(body) - len(stripped) <= 3 and stripped:
                if not self._in_code_fence and (stripped.startswith("```") or stripped.startswith("~~~")):
                    marker_ch = stripped[0]
                    marker_len = len(stripped) - len(stripped.lstrip(marker_ch))
                    if marker_len >= 3:
                        self._in_code_fence = True
                        self._fence_marker = marker_ch * marker_len
                elif self._in_code_fence and self._fence_marker and stripped.startswith(self._fence_marker):
                    if not stripped.lstrip(self._fence_marker[0]).strip():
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

    def has_pending_valid_tool_batch(self) -> bool:
        """Return True when valid tool_use calls are buffered awaiting end-of-batch confirmation."""
        if not self._pending_batch_events:
            return False
        raw = "".join(self._pending_batch_raw)
        return not self._has_closed_malformed_tool_call_batch(raw)

    def flush_pending_valid_tool_batch(self) -> list[tuple[str, Any]]:
        """Flush buffered valid tool_use events when a stream errors or hits trailing failure frames."""
        if not self.has_pending_valid_tool_batch():
            return []
        flushed = list(self._pending_batch_events)
        self._pending_batch_events.clear()
        self._pending_batch_raw.clear()
        return flushed

    def finalize(self) -> list[tuple[str, Any]]:
        events = self._drain(final=True)
        if self._pending_batch_events or self._pending_batch_raw:
            pending_events = list(self._pending_batch_events)
            pending_raw = "".join(self._pending_batch_raw) + self._buf
            self._buf = ""
            self._pending_batch_events.clear()
            self._pending_batch_raw.clear()
            if (
                not self._has_emitted_text
                and not self._in_code_fence
                and self._has_closed_malformed_tool_call_batch(pending_raw)
            ):
                events.append(("text", pending_raw))
            else:
                events.extend(pending_events)
        if self._buf:
            self._emit_text_events(self._buf, events)
            self._buf = ""
        if self._pending_ws and not self._last_was_stripped_tag:
            if events and events[-1][0] == "text":
                events[-1] = ("text", f"{events[-1][1]}{self._pending_ws}")
            else:
                events.append(("text", self._pending_ws))
        self._pending_ws = ""
        return events

    def _emit_text_events(self, text: str, out: list[tuple[str, Any]]) -> None:
        if not text:
            return
        if self._after_rendered_block:
            if not self._pending_ws:
                self._after_rendered_block = False
            elif not text.strip("\r\n"):
                return
            else:
                text = text.lstrip("\r\n")
                self._after_rendered_block = False
        self._update_code_fence_state(text)
        if not text.strip("\r\n"):
            self._pending_ws += text
            return
        combined = f"{self._pending_ws}{text}"
        stripped = combined.rstrip("\r\n")
        trailing = combined[len(stripped) :]
        if stripped:
            if self._pending_batch_events:
                out.extend(self._pending_batch_events)
                self._pending_batch_events.clear()
                self._pending_batch_raw.clear()
            if out and out[-1][0] == "text":
                out[-1] = ("text", f"{out[-1][1]}{stripped}")
            else:
                out.append(("text", stripped))
            self._last_was_stripped_tag = False
            if stripped.strip():
                self._has_emitted_text = True
        self._pending_ws = trailing

    def _drain(self, *, final: bool) -> list[tuple[str, Any]]:
        out: list[tuple[str, Any]] = []
        while self._buf:
            if self._allowed_tools:
                match = (_DRAIN_FENCE_TOOLS_RE if self._in_code_fence else _DRAIN_TOOLS_RE).search(self._buf)
                marker_pos = match.start() if match is not None else -1
            elif self._in_code_fence:
                marker_pos = self._buf.find("<")
            else:
                match = _DRAIN_PLAIN_RE.search(self._buf)
                marker_pos = match.start() if match is not None else -1
            if marker_pos < 0:
                if not final and not self._in_code_fence:
                    hold = 0
                    last_ch = self._buf[-1]
                    if self._allowed_tools:
                        if last_ch == "`":
                            hold = 2 if self._buf.endswith("``") else 1
                        elif last_ch in _CALL_PREFIX_TAIL_CHARS:
                            for plen in range(min(16, len(self._buf)), 3, -1):
                                if "call:default_api:".startswith(self._buf[-plen:]):
                                    hold = plen
                                    break
                    if hold == 0 and ("h" in self._buf or "H" in self._buf):
                        hold = internal_guc_trailing_hold_len(self._buf, at_line_start=self._is_at_line_start())
                    if hold > 0:
                        if len(self._buf) > hold:
                            self._emit_text_events(self._buf[:-hold], out)
                            self._buf = self._buf[-hold:]
                        break
                self._emit_text_events(self._buf, out)
                self._buf = ""
                break
            if marker_pos > 0:
                self._emit_text_events(self._buf[:marker_pos], out)
                self._buf = self._buf[marker_pos:]
                if self._in_code_fence and (
                    self._buf.startswith(("{", "```", "call:default_api:"))
                    or self._buf.lower().startswith(("http://googleusercontent.com/", "https://googleusercontent.com/"))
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
                if self._is_at_line_start() and lower.startswith(
                    ("http://googleusercontent.com/", "https://googleusercontent.com/")
                ):
                    guc_consumed = self._consume_internal_guc_url_line(final=final)
                    if guc_consumed is None:
                        break
                    if guc_consumed > 0:
                        self._line_buf = ""
                        if not self._has_emitted_text:
                            self._pending_ws = ""
                        self._last_was_stripped_tag = True
                        self._buf = self._buf[guc_consumed:]
                        continue
                ui_consumed = self._try_consume_ui_widget(lower, final=final)
                if ui_consumed is None:
                    break
                if ui_consumed > 0:
                    if "\n" in self._buf[:ui_consumed] or "\r" in self._buf[:ui_consumed]:
                        self._line_buf = ""
                    self._pending_ws = ""
                    self._last_was_stripped_tag = True
                    self._after_rendered_block = False
                    self._buf = self._buf[ui_consumed:]
                    continue
                if self._is_at_line_start():
                    w_consumed, w_markdown = self._consume_pascal_widget(final=final)
                    if w_consumed is None:
                        break
                    if w_consumed > 0:
                        if w_markdown:
                            if self._has_emitted_text:
                                sep = self._pending_ws if self._pending_ws.startswith("\n\n") else "\n\n"
                                self._pending_ws = ""
                                self._after_rendered_block = False
                                self._emit_text_events(f"{sep}{w_markdown}", out)
                            else:
                                self._pending_ws = ""
                                self._after_rendered_block = False
                                self._emit_text_events(w_markdown, out)
                            self._line_buf = ""
                            self._pending_ws = "\n\n"
                            self._last_was_stripped_tag = True
                            self._after_rendered_block = True
                        else:
                            if "\n" in self._buf[:w_consumed] or "\r" in self._buf[:w_consumed]:
                                self._line_buf = ""
                            self._pending_ws = ""
                            self._last_was_stripped_tag = True
                            self._after_rendered_block = False
                        self._buf = self._buf[w_consumed:]
                        continue

            if (
                self._allowed_tools
                and not self._in_code_fence
                and not self._is_in_inline_code()
                and (lower.startswith("</tool_call>") or lower.startswith("[/tool_call]"))
            ):
                if self._last_was_stripped_tag:
                    consumed = self._skip_surrounding_blank_lines(12)
                    self._pending_ws = ""
                    self._buf = self._buf[max(1, consumed) :]
                    continue

            if (
                self._allowed_tools
                and not self._in_code_fence
                and not self._is_in_inline_code()
                and lower.startswith("<stop_after_tool_use>")
            ):
                if self._last_was_stripped_tag:
                    consumed = self._skip_surrounding_blank_lines(len("<stop_after_tool_use>"))
                    self._pending_ws = ""
                    self._buf = self._buf[max(1, consumed) :]
                    continue

            if (
                self._allowed_tools
                and not self._in_code_fence
                and not self._is_in_inline_code()
                and self._buf.startswith("{")
            ):
                consumed, parsed_events = self._consume_orphan_tool_call(final=final)
                if consumed is None:
                    break
                if consumed > 0 and parsed_events:
                    self._pending_ws = ""
                    self._last_was_stripped_tag = True
                    out.extend(parsed_events)
                    self._buf = self._buf[consumed:]
                    continue
                if not final and self._is_possible_orphan_json_prefix(self._buf):
                    break

            if (
                self._allowed_tools
                and not self._in_code_fence
                and not self._is_in_inline_code()
                and (lower.startswith("<tool_call") or lower.startswith("[tool_call"))
            ):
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
                        step = max(1, consumed)
                        if not self._has_emitted_text and not self._in_code_fence:
                            self._pending_batch_raw.append(self._buf[:step])
                            self._pending_batch_events.extend(parsed_events)
                        else:
                            out.extend(parsed_events)
                    else:
                        step = max(1, consumed)
                        segment = self._buf[:step]
                        is_malformed_closed_block = (
                            not self._has_emitted_text
                            and not self._in_code_fence
                            and len(parsed_events) == 1
                            and parsed_events[0][0] == "text"
                            and str(parsed_events[0][1]).lstrip().lower().startswith(("<tool_call", "[tool_call"))
                        )
                        if is_malformed_closed_block and self._pending_batch_events:
                            self._pending_batch_raw.append(segment)
                        else:
                            if self._pending_batch_events:
                                out.extend(self._pending_batch_events)
                                self._pending_batch_events.clear()
                                self._pending_batch_raw.clear()
                            for ev_kind, ev_payload in parsed_events:
                                if ev_kind == "text":
                                    self._emit_text_events(str(ev_payload), out)
                                else:
                                    out.append((ev_kind, ev_payload))
                    self._buf = self._buf[max(1, consumed) :]
                    continue

            if not final and self._is_possible_tag_prefix(lower):
                break

            self._emit_text_events(self._buf[0], out)
            self._buf = self._buf[1:]
        return out

    def _try_consume_ui_widget(self, lower: str, *, final: bool) -> int | None:
        """Consume a Gemini UI widget tag at the start of _buf; returns None if incomplete, 0 if none."""
        for prefix, tag_name, require_sub in (
            ("<followup", "followup", None),
            ("<elicitationsgroup", "elicitationsgroup", None),
            ("<templatewidget", "templatewidget", None),
            ("<image", "image", "image_agent_tag_"),
        ):
            if lower.startswith(prefix):
                after_name = self._buf[len(prefix) : len(prefix) + 1]
                if not after_name:
                    return None if not final else 0
                if after_name.isspace() or after_name in {"/", ">"}:
                    consumed = self._consume_ui_widget_tag(
                        tag_name,
                        final=final,
                        require_open_substring=require_sub,
                    )
                    if consumed is None:
                        return None
                    return max(1, consumed) if require_sub is None else consumed
                break
        return 0

    def _is_at_line_start(self) -> bool:
        """Return True when the next character in _buf starts a line (after BOF or newline + spaces/tabs)."""
        return not self._line_buf.strip(" \t")

    def _is_in_inline_code(self) -> bool:
        """Return True when the current line prefix has an unclosed inline backtick code span."""
        if "`" not in self._line_buf:
            return False
        i, n, open_ticks = 0, len(self._line_buf), 0
        while i < n:
            if self._line_buf[i] == "`":
                j = i
                while j < n and self._line_buf[j] == "`":
                    j += 1
                run = j - i
                open_ticks = run if open_ticks == 0 else (0 if run == open_ticks else open_ticks)
                i = j
            else:
                i += 1
        return open_ticks > 0

    def _is_possible_tag_prefix(self, lower: str) -> bool:
        ui_prefixes = [] if self._in_code_fence else ["<followup", "<elicitationsgroup", "<templatewidget", "<image"]
        prefixes = (
            [*ui_prefixes, "<tool_call", "[tool_call", "</tool_call>", "[/tool_call]", "<stop_after_tool_use>"]
            if self._allowed_tools and not self._is_in_inline_code()
            else ui_prefixes
        )
        if any(target.startswith(lower) for target in prefixes):
            return True
        if not self._in_code_fence and self._is_at_line_start():
            return is_possible_pascal_widget_prefix(self._buf)
        return False
