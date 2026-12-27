"""Prompt assembly, attachment preparation, upstream stream setup, and chunk/event helpers."""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable
import inspect
import logging
from pathlib import Path
from typing import Any

from .protocol import (
    _LATEST_INLINE_MAX_BYTES,
    _PreparedMessage,
    _estimate_tokens,
    _extract_latest_user_goal,
    _extract_latest_user_text,
    _extract_tools_bridge_section,
    _format_sticky_tool_reminder,
    _is_tool_result_text,
    _serialize_delta_prompt,
    _serialize_fresh_prompt,
    _spill_large_prompt_to_file,
)
from .stream_filter import StreamTextAccumulator, _is_transient_failure_prefix

logger = logging.getLogger(__name__)


def prepare_sticky_prompt(
    *,
    store: Any,
    match: tuple[int, tuple[str, ...], str | None] | tuple[int, tuple[str, ...], str | None, tuple[str, ...]] | None,
    effective_system: str,
    messages: list[_PreparedMessage],
    allowed_tools: set[str],
    large_tool_result_anchor_bytes: int,
) -> tuple[str | None, str, str, str, str, list[_PreparedMessage], tuple[str, ...] | None, str | None, int]:
    """Build fresh vs delta sticky prompt, attachment subset, and cached token estimate.

    On a sticky hit, ``fresh_prompt`` is returned as ``None`` to avoid serializing
    full multi-turn history unless a retry actually falls back to a fresh turn.
    """
    latest_user_text = _extract_latest_user_text(messages)
    latest_user_goal = _extract_latest_user_goal(messages)
    tools_bridge = _extract_tools_bridge_section(effective_system) if allowed_tools else ""
    if match is not None:
        fresh_prompt: str | None = None
        if len(match) == 4:
            split_idx, prev_meta, prev_cid, added_tools = match
        else:
            split_idx, prev_meta, prev_cid = match
            added_tools = ()
        delta_msgs = messages[split_idx:]
        prompt_text = _serialize_delta_prompt(delta_msgs)
        attach_msgs = delta_msgs
        existing_meta: tuple[str, ...] | None = prev_meta
        cached_tokens = _estimate_tokens(effective_system) + sum(_estimate_tokens(m.text) for m in messages[:split_idx])
        if added_tools:
            added_block = "Newly available tools for this session:\n" + "\n".join(added_tools)
            prompt_text = f"{added_block}\n\n{prompt_text}" if prompt_text else added_block
        if allowed_tools:
            anchor_parts = [prompt_text, _format_sticky_tool_reminder(allowed_tools)]
            large_tool_batch = len(prompt_text.encode("utf-8")) >= large_tool_result_anchor_bytes
            if (
                _is_tool_result_text(prompt_text)
                and ((prev_cid and store.was_spilled(prev_cid)) or large_tool_batch)
                and latest_user_goal
                and len(latest_user_goal.encode("utf-8")) <= _LATEST_INLINE_MAX_BYTES
            ):
                anchor_parts.append(f"Current user request:\n{latest_user_goal}")
            prompt_text = "\n\n".join(p for p in anchor_parts if p)
    else:
        fresh_prompt = _serialize_fresh_prompt(effective_system, messages)
        prompt_text = fresh_prompt
        attach_msgs = messages
        prev_cid = None
        existing_meta = None
        cached_tokens = 0
    return (
        fresh_prompt,
        prompt_text,
        latest_user_text,
        latest_user_goal,
        tools_bridge,
        attach_msgs,
        existing_meta,
        prev_cid,
        cached_tokens,
    )


async def prepare_attempt_prompt_and_attachments(
    *,
    prompt_text: str,
    latest_user_text: str,
    latest_user_goal: str,
    tools_bridge: str,
    inline_budget: int,
    allowed_tools: set[str],
    existing_meta: tuple[str, ...] | None,
    temp_dir: str,
    attach_msgs: list[_PreparedMessage],
    materialize_fn: Callable[..., Any],
) -> tuple[str, list[str], bool, Path | None]:
    """Spill oversized prompt context to a temp file and materialize all attachments."""
    attempt_prompt, ctx_file_path, ctx_temp_dir = _spill_large_prompt_to_file(
        prompt_text,
        latest_user_text,
        max_inline_bytes=inline_budget,
        latest_user_goal=latest_user_goal,
        tools_bridge=tools_bridge,
    )
    used_spilled_file = ctx_file_path is not None
    if allowed_tools and (
        (not used_spilled_file and existing_meta is None) or (used_spilled_file and not tools_bridge)
    ):
        reminder = _format_sticky_tool_reminder(allowed_tools)
        if reminder and reminder not in attempt_prompt:
            attempt_prompt = f"{attempt_prompt}\n\n{reminder}"
    file_paths = await materialize_fn(temp_dir, attach_msgs)
    if ctx_file_path is not None:
        file_paths.append(str(ctx_file_path))
    return attempt_prompt, file_paths, used_spilled_file, ctx_temp_dir


def build_upstream_stream(
    *,
    use_ps: bool,
    client: Any,
    attempt_prompt: str,
    file_paths: list[str],
    model: str,
    thinking_level: str,
    temporary_turn: bool,
    existing_meta: tuple[str, ...] | None,
    upstream_timeout: float,
    completed_failure_retries: int,
    slot_acquired_at: float | None,
    retry_budget_fn: Callable[[float], float],
    stream_ps_fn: Callable[..., AsyncIterator[Any]],
    extract_continuation_fn: Callable[[tuple[str, ...] | None], Any],
    now: float,
) -> tuple[Any, AsyncIterator[Any]]:
    """Construct the active upstream stream iterator (processSession or StreamGenerate)."""
    chat = None
    if not use_ps:
        chat = (
            client.start_chat(metadata=list(existing_meta), model=model)
            if existing_meta is not None
            else client.start_chat(model=model)
        )
    attempt_timeout = upstream_timeout
    if completed_failure_retries > 0 and slot_acquired_at is not None:
        retry_budget = retry_budget_fn(upstream_timeout)
        if retry_budget > 0:
            rem_budget = max(30.0, retry_budget - (now - slot_acquired_at))
            attempt_timeout = min(upstream_timeout, rem_budget) if upstream_timeout > 0 else rem_budget
    if use_ps:
        upstream_iter: AsyncIterator[Any] = stream_ps_fn(
            client=client,
            prompt=attempt_prompt,
            files=file_paths or None,
            model=model,
            thinking_level=thinking_level,
            temporary=temporary_turn,
            continuation=extract_continuation_fn(existing_meta),
            timeout=attempt_timeout,
            first_content_timeout=None,
        )
    else:
        upstream_iter = client.generate_content_stream(
            prompt=attempt_prompt,
            model=model,
            thinking_level=thinking_level,
            files=file_paths or None,
            chat=chat,
            temporary=temporary_turn,
            timeout=attempt_timeout,
        )
    if inspect.iscoroutine(upstream_iter):
        async def _await_iter(coro=upstream_iter):
            gen = await coro
            async for item in gen:
                yield item
        upstream_iter = _await_iter()
    return chat, upstream_iter


def update_ps_last_text(
    *,
    ps_last_text: str,
    raw_ps_text: str,
    downstream_emitted: bool,
    reset_callback: Callable[[], None] | None = None,
) -> str:
    """Update tracked process-session cumulative text and reset pre-emission state on full replacement."""
    if not raw_ps_text:
        return ps_last_text
    if ps_last_text and not raw_ps_text.startswith(ps_last_text) and not ps_last_text.startswith(raw_ps_text):
        lcp = StreamTextAccumulator._common_prefix_len(ps_last_text, raw_ps_text)
        if lcp < StreamTextAccumulator._CUMULATIVE_REVISION_MIN_PREFIX and not downstream_emitted:
            if callable(reset_callback):
                reset_callback()
        return raw_ps_text
    if len(raw_ps_text) >= len(ps_last_text):
        return raw_ps_text
    return ps_last_text


def record_emitted_text(emitted_blocks: list[dict[str, Any]], piece: str) -> None:
    """Append visible text to the ordered emitted_blocks list, coalescing adjacent text blocks."""
    if not piece:
        return
    if emitted_blocks and emitted_blocks[-1].get("type") == "text":
        emitted_blocks[-1]["text"] += piece
    else:
        emitted_blocks.append({"type": "text", "text": piece})


def record_emitted_tool(emitted_blocks: list[dict[str, Any]], call: dict[str, Any]) -> None:
    """Append a normalized tool_use block to the ordered emitted_blocks list."""
    emitted_blocks.append(
        {
            "type": "tool_use",
            "id": call["id"],
            "name": call["name"],
            "input": call["input"],
        }
    )


def flush_provisional_events(
    provisional_events: list[tuple[str, Any]],
    visible_text_parts: list[str],
    emitted_blocks: list[dict[str, Any]],
    *,
    drop_transient_error_text: bool = False,
) -> list[tuple[str, Any]]:
    """Drain buffered provisional events, optionally stripping transient error text before a tool_use."""
    if not provisional_events:
        return []
    flushed = list(provisional_events)
    provisional_events.clear()
    if drop_transient_error_text:
        combined_text = "".join(str(payload) for kind, payload in flushed if kind == "text")
        if combined_text and _is_transient_failure_prefix(combined_text):
            flushed = [(kind, payload) for kind, payload in flushed if kind != "text"]
            visible_text_parts[:] = [part for part in visible_text_parts if not _is_transient_failure_prefix(part)]
            emitted_blocks[:] = [
                blk
                for blk in emitted_blocks
                if not (blk.get("type") == "text" and _is_transient_failure_prefix(str(blk.get("text") or "")))
            ]
    return flushed
