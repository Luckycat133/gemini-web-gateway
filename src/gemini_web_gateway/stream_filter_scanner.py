"""Incremental stream tag filtering, code-fence tracking, and tool-call scanning."""

from __future__ import annotations

import json
import re
from typing import Any
import uuid

from .stream_filter_tools import _ToolCallParserMixin

_ORPHAN_NAME_VALUE_RE = re.compile(r'\A\{\s*"name"\s*:\s*"([^"\\]+)"')
_ORPHAN_NAME_PREFIX_RE = re.compile(r'\A\{\s*(?:"(?:n(?:a(?:m(?:e(?:"(?:\s*:\s*(?:"[^"\\]*")?)?)?)?)?)?)?)?\Z')
_NATIVE_CALL_PREFIX_RE = re.compile(r"\Acall:default_api:([A-Za-z0-9_.:-]+)\s*(?=\{)")


class _StreamTagFilter(_ToolCallParserMixin):
    """Incrementally strip <FollowUp .../> UI tags and parse <tool_call>...</tool_call> blocks."""

    _ORPHAN_JSON_MAX_BUFFER_CHARS = 262_144
    _ORPHAN_NAME_VALUE_RE = _ORPHAN_NAME_VALUE_RE
    _ORPHAN_NAME_PREFIX_RE = _ORPHAN_NAME_PREFIX_RE
    _NATIVE_CALL_PREFIX_RE = _NATIVE_CALL_PREFIX_RE

    def __init__(self, allowed_tools: set[str]) -> None:
        self._allowed_tools = allowed_tools
        self._buf = ""
        self._pending_ws = ""
        self._last_was_stripped_tag = False
        self._in_code_fence = False
        self._fence_marker = ""
        self._line_buf = ""
        self._has_emitted_text = False
        self._pending_batch_events: list[tuple[str, Any]] = []
        self._pending_batch_raw: list[str] = []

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
        if self._pending_batch_events or self._pending_batch_raw:
            pending_events = list(self._pending_batch_events)
            pending_raw = "".join(self._pending_batch_raw) + self._buf
            self._buf = ""
            self._pending_batch_events.clear()
            self._pending_batch_raw.clear()
            if not self._has_emitted_text and not self._in_code_fence and self._has_closed_malformed_tool_call_batch(pending_raw):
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
                        self._buf = self._buf[max(1, consumed) :]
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
                        self._buf = self._buf[max(1, consumed) :]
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
                        self._buf = self._buf[max(1, consumed) :]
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

            if (
                self._allowed_tools
                and not self._in_code_fence
                and (lower.startswith("</tool_call>") or lower.startswith("[/tool_call]"))
            ):
                if self._last_was_stripped_tag:
                    consumed = self._skip_surrounding_blank_lines(12)
                    self._pending_ws = ""
                    self._buf = self._buf[max(1, consumed) :]
                    continue

            if self._allowed_tools and not self._in_code_fence and lower.startswith("<stop_after_tool_use>"):
                if self._last_was_stripped_tag:
                    consumed = self._skip_surrounding_blank_lines(len("<stop_after_tool_use>"))
                    self._pending_ws = ""
                    self._buf = self._buf[max(1, consumed) :]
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
                if not final and self._is_possible_orphan_json_prefix(self._buf):
                    break

            if (
                self._allowed_tools
                and not self._in_code_fence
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

    def _is_possible_tag_prefix(self, lower: str) -> bool:
        ui_prefixes = [] if self._in_code_fence else ["<followup", "<elicitationsgroup", "<templatewidget", "<image"]
        prefixes = (
            [*ui_prefixes, "<tool_call", "[tool_call", "</tool_call>", "[/tool_call]", "<stop_after_tool_use>"]
            if self._allowed_tools
            else ui_prefixes
        )
        return any(target.startswith(lower) for target in prefixes)

    def _is_possible_orphan_json_prefix(self, buf: str) -> bool:
        if len(buf) >= 96:
            return False
        if self._ORPHAN_NAME_PREFIX_RE.match(buf):
            return True
        if self._ORPHAN_NAME_VALUE_RE.match(buf):
            return True
        return False

    def _consume_orphan_tool_call(self, *, final: bool) -> tuple[int | None, list[tuple[str, Any]]]:
        """Recover `{"name": "<allowed_tool>", ...}\n</tool_call>` when opening `<tool_call>` was omitted."""
        if not self._allowed_tools or self._in_code_fence or not self._buf.startswith("{"):
            return 0, []
        name_match = self._ORPHAN_NAME_VALUE_RE.match(self._buf)
        if name_match is None:
            if not final and len(self._buf) < 96 and (
                self._ORPHAN_NAME_PREFIX_RE.match(self._buf)
                or re.match(r'\A\{\s*"name"\s*:\s*"[^"\\]*\Z', self._buf)
            ):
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
