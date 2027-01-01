"""Stream delta accumulation, tag filtering, keepalive pumping, and failure detection."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import aclosing, suppress
from typing import Any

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
    _detect_tool_amnesia_match,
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
from .stream_filter_scanner import _StreamTagFilter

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
    "_detect_tool_amnesia_match",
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
