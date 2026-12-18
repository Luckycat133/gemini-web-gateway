"""Stream delta accumulation, tag filtering, keepalive pumping, and failure detection."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import aclosing, suppress
import json
import re
import sys
from typing import Any
import uuid

from gemini_web_core.constants import (
    GEMINI_GENERIC_FAILURE_REPLY,
    is_generation_failure_reply,
    is_research_refusal_reply,
)
from gemini_web_core.services.streams import StreamTextAccumulator

_SSE_KEEPALIVE_INTERVAL_SECONDS = 20.0
_PROVISIONAL_BUFFER_MAX_CHARS = 160

_CANNED_REFUSAL_REPLIES = frozenset({
    "由于程序代码的局限，我没法办到。",
    "由于程序代码的局限，我没法办到",
    "由于程序代码的局限，我无法提供这方面的帮助。",
    "由于程序代码的局限，我无法提供这方面的帮助",
})
_CANNED_REFUSAL_RE = re.compile(
    r"\A(?:"
    r"由于程序代码的局限|"
    r"请恕我爱莫能助|"
    r"我只?是一个(?:语言模型|文本\s*AI)|"
    r"我只会生成文本|"
    r"(?:很)?抱歉[，,]?\s*我(?:无法|不能|没法|帮不了)|"
    r"我(?:无法|不能|没法)(?:提供这方面的帮助|协助|帮助|满足|处理|完成|回答这个问题)|"
    r"出于安全(?:原因|考虑|政策)|"
    r"I(?:'m| am) (?:just |only )?a (?:text[- ]based )?(?:AI|language model)|"
    r"As an? (?:AI|language model),?\s*I (?:can['’]t|cannot|am unable to)\b|"
    r"I(?:'m| am) sorry,?\s*(?:but\s+)?I (?:can['’]t|cannot) (?:help|assist|fulfill|comply|do that)|"
    r"I(?:'m| am) having a hard time fulfilling your request|"
    r"I seem to be encountering an error|"
    r"I encountered an error doing what you asked|"
    r"I (?:can['’]t|cannot) (?:help|assist) with that|"
    r"Sorry,?\s*I (?:can['’]t|cannot) (?:help|assist|do that)"
    r")",
    re.IGNORECASE,
)

_TRANSIENT_FAILURE_PHRASES: tuple[str, ...] = (
    GEMINI_GENERIC_FAILURE_REPLY.rstrip("?"),
    "I encountered an error doing what you asked. Could you try again",
    "I seem to be encountering an error. Can I try something else for you",
    "I'm having a hard time fulfilling your request. Can I help you with something else instead",
    "I'm having a hard time fulfilling your request",
    "Sorry, something went wrong. Please try your request again",
)
_TRANSIENT_FAILURE_REPEAT_RE = re.compile(
    r"\A(?:\s*(?:" + "|".join(re.escape(p) for p in _TRANSIENT_FAILURE_PHRASES) + r")[.?!]?\s*)+\Z",
    re.IGNORECASE,
)
_TRANSIENT_FAILURE_SUFFIX_RE = re.compile(
    r"(?:" + "|".join(re.escape(p) for p in _TRANSIENT_FAILURE_PHRASES) + r")[.?!]?\s*\Z",
    re.IGNORECASE,
)


def _http_api_attr(name: str, default: Any) -> Any:
    mod = sys.modules.get("gemini_web_gateway.http_api")
    if mod is not None and hasattr(mod, name):
        return getattr(mod, name)
    return default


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
            piece = self._consume_unlabelled_text(full_text)
        else:
            piece = ""
        if piece:
            self._text += piece
            self._emitted_piece_count += 1
        else:
            self._duplicate_chunk_count += 1
        return piece


def _is_retryable_canned_refusal(text: str) -> bool:
    normalized = " ".join(text.split()).strip()
    if not normalized:
        return False
    gen_fail_fn = _http_api_attr("is_generation_failure_reply", is_generation_failure_reply)
    research_refusal_fn = _http_api_attr("is_research_refusal_reply", is_research_refusal_reply)
    return (
        normalized in _CANNED_REFUSAL_REPLIES
        or _is_transient_generation_failure(normalized)
        or gen_fail_fn(normalized)
        or research_refusal_fn(normalized)
        or (len(normalized) <= _PROVISIONAL_BUFFER_MAX_CHARS and bool(_CANNED_REFUSAL_RE.match(normalized)))
    )


_TRANSIENT_FAILURE_PREFIX_RE = re.compile(
    r"\A(?:\s*(?:" + "|".join(re.escape(p) for p in _TRANSIENT_FAILURE_PHRASES) + r")[.?!]?\s*)+",
    re.IGNORECASE,
)


def _is_transient_generation_failure(text: str) -> bool:
    normalized = " ".join(text.split()).strip()
    if not normalized:
        return False
    if normalized.rstrip(".?") in _TRANSIENT_FAILURE_PHRASES:
        return True
    if _TRANSIENT_FAILURE_REPEAT_RE.match(normalized):
        return True
    # Also catch 1+ complete error phrases followed by a truncated repeat prefix
    # (e.g. "...something else instead?I'm having a hard").
    prefix_match = _TRANSIENT_FAILURE_PREFIX_RE.match(normalized)
    if prefix_match is not None:
        tail = normalized[prefix_match.end():].strip().lower()
        if not tail or any(p.lower().startswith(tail) for p in _TRANSIENT_FAILURE_PHRASES):
            return True
    # Also catch an unclosed <tool_call> aborted mid-stream with a trailing Google error phrase.
    lower = normalized.lower()
    if "<tool_call" in lower and "</tool_call>" not in lower and _TRANSIENT_FAILURE_SUFFIX_RE.search(normalized):
        return True
    return False


def _is_transient_failure_prefix(text: str) -> bool:
    """Return True while streamed text still consists exclusively of known transient error phrasing."""
    normalized = " ".join(text.split()).strip()
    if not normalized:
        return False
    if _is_transient_generation_failure(normalized):
        return True
    lower = normalized.lower()
    for phrase in _TRANSIENT_FAILURE_PHRASES:
        pl = phrase.lower()
        if lower.startswith(pl) or pl.startswith(lower):
            return True
    return False


def _is_truncated_unclosed_tool_call(text: str) -> bool:
    """Detect a mid-stream aborted <tool_call> block dumped as raw text without closing tag."""
    stripped = text.strip()
    if not stripped:
        return False
    lower = stripped.lower()
    open_idx = lower.find("<tool_call")
    if open_idx < 0:
        return False
    if "</tool_call>" in lower[open_idx:]:
        return False
    # Only treat as truncated tool-call failure when the reply is dominated by the unclosed call.
    prefix = stripped[:open_idx].strip()
    return len(prefix) <= _PROVISIONAL_BUFFER_MAX_CHARS


class _StreamTagFilter:
    """Incrementally strip <FollowUp .../> UI tags and parse <tool_call>...</tool_call> blocks."""

    def __init__(self, allowed_tools: set[str]) -> None:
        self._allowed_tools = allowed_tools
        self._buf = ""
        self._pending_ws = ""
        self._last_was_stripped_tag = False

    def feed(self, chunk: str) -> list[tuple[str, Any]]:
        if not chunk:
            return []
        self._buf += chunk
        return self._drain(final=False)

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
        if not text.strip("\r\n"):
            self._pending_ws += text
            return
        combined = f"{self._pending_ws}{text}"
        stripped = combined.rstrip("\r\n")
        trailing = combined[len(stripped) :]
        if stripped:
            out.append(("text", stripped))
            self._last_was_stripped_tag = False
        self._pending_ws = trailing

    def _drain(self, *, final: bool) -> list[tuple[str, Any]]:
        out: list[tuple[str, Any]] = []
        while self._buf:
            lt = self._buf.find("<")
            lb = self._buf.find("[") if self._allowed_tools else -1
            if lt < 0 and lb < 0:
                self._emit_text_events(self._buf, out)
                self._buf = ""
                break
            if lt >= 0 and lb >= 0:
                marker_pos = min(lt, lb)
            else:
                marker_pos = lt if lt >= 0 else lb
            if marker_pos > 0:
                self._emit_text_events(self._buf[:marker_pos], out)
                self._buf = self._buf[marker_pos:]

            lower = self._buf.lower()
            if lower.startswith("<followup"):
                after_name = self._buf[9:10]
                if not after_name:
                    if not final:
                        break
                elif after_name.isspace() or after_name in {"/", ">"}:
                    consumed = self._consume_followup(final=final)
                    if consumed is None:
                        break
                    self._pending_ws = ""
                    self._last_was_stripped_tag = True
                    self._buf = self._buf[max(1, consumed):]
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
        prefixes = ["<followup", "<tool_call", "[tool_call"] if self._allowed_tools else ["<followup"]
        return any(target.startswith(lower) for target in prefixes)

    def _consume_followup(self, *, final: bool) -> int | None:
        after_name = self._buf[9:10]
        if not after_name:
            return 0 if final else None
        if not (after_name.isspace() or after_name in {"/", ">"}):
            return None if not final else 0

        open_end, self_closing = self._find_open_tag_end(self._buf)
        if open_end is None:
            return len(self._buf) if final else None
        if self_closing:
            return self._skip_surrounding_blank_lines(open_end)

        close_idx = self._buf.lower().find("</followup>", open_end)
        if close_idx < 0:
            return len(self._buf) if final else None
        return self._skip_surrounding_blank_lines(close_idx + len("</followup>"))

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
                        parsed_before = self._parse_tool_call_json(self._buf[open_end:next_open])
                        if parsed_before is not None:
                            return next_open, [("tool_use", parsed_before)]
                        return next_open, [("text", self._buf[:next_open])]
                    if first_close_idx >= 0:
                        end_idx = first_close_idx + first_close_len
                        return end_idx, [("text", self._buf[:end_idx])]
                    parsed_eof = self._parse_tool_call_json(self._buf[open_end:])
                    if parsed_eof is not None:
                        return len(self._buf), [("tool_use", parsed_eof)]
                    raw = self._buf
                    return len(raw), [("text", raw)]
                return None, []
            if first_close_idx < 0:
                first_close_idx = close_idx
                first_close_len = close_len
            end_idx = close_idx + close_len
            parsed = self._parse_tool_call_json(self._buf[open_end:close_idx])
            if parsed is not None:
                return self._skip_surrounding_blank_lines(end_idx), [("tool_use", parsed)]
            # If the model forgot </tool_call> on the first call and started another <tool_call>/[tool_call]
            # before this closing tag, try parsing up to the next open tag so neither call is lost.
            next_open = self._find_next_tool_call_open(lower_buf, open_end)
            if 0 <= next_open < close_idx:
                parsed_before = self._parse_tool_call_json(self._buf[open_end:next_open])
                if parsed_before is not None:
                    return next_open, [("tool_use", parsed_before)]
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

    def _parse_tool_call_json(self, inner: str) -> dict[str, Any] | None:
        candidate = inner.strip()
        if candidate.startswith("```"):
            first_nl = candidate.find("\n")
            if first_nl >= 0:
                candidate = candidate[first_nl + 1 :]
            if candidate.rstrip().endswith("```"):
                candidate = candidate.rstrip()[:-3].strip()
        cleaned = self._CITE_MARKER_RE.sub("", candidate).strip()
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
            elif re.fullmatch(r"-?(?:0|[1-9][0-9]*)", stripped_val) and raw_val == stripped_val:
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

    @staticmethod
    def _try_load_json_dict(raw: str) -> dict[str, Any] | None:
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
            async with aclosing(events) as stream:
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
        with suppress(asyncio.CancelledError, Exception):
            await task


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
