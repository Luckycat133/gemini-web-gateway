"""Regression tests for gateway tool_amnesia tightening, stream state sync, finite guards, and CLI logging."""

from __future__ import annotations

import asyncio
import logging
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from gemini_web_core.services.process_session_transport import ProcessSessionUncertainError

from gemini_web_gateway import cli
from gemini_web_gateway.refusal_detector import (
    _detect_tool_amnesia_match,
    _is_tool_amnesia_refusal,
)
from gemini_web_gateway.sticky_store_helpers import (
    _STICKY_IDLE_TTL_SECONDS,
    _SWEEP_INTERVAL_SECONDS,
    _sticky_idle_ttl,
    _sweep_interval,
)
from gemini_web_gateway.stream_filter import _FieldDeltaAccumulator, _StreamTagFilter
from gemini_web_gateway.stream_runner_events import (
    consume_upstream_stream,
    evaluate_post_stream_sticky_state,
    handle_tag_events_batch,
    reset_pre_emission_state,
)
from gemini_web_gateway.stream_runner_helpers import handle_attempt_exception


def test_tool_amnesia_production_false_positives_do_not_trigger() -> None:
    """Real technical/root-cause replies from 72h production logs must not trigger tool_amnesia."""
    full_tools = {"Bash", "Read", "Edit", "Write", "Grep", "Glob"}
    false_positives = [
        (
            "### Root Cause (`file:line`)\n\n"
            "1. **Unbounded `incremental_vacuum` loop in `record_metric()`**: "
            "When a worker runs with no git tools and no execution tools configured in CI, "
            "the helper checks whether tool definitions are missing before continuing.\n\n"
            + ("Technical detail about SQLite vacuum locking and checkpointing. " * 25)
            + " In dry-run mode the pipeline runs without direct filesystem/shell execution by design."
        ),
        (
            "Based on the transcript, removing `import uuid` was clean, and `ruff` and `mypy` "
            "passed with zero warnings. Note that no shell tools were needed for the static schema check."
        ),
        (
            "The edits to `src/songe/reading/store.py`, `src/songe/schedule.py`, and `tests/test_store.py` "
            "are complete. The sandboxed unit test runs without direct file-write execution on the host."
        ),
        (
            "### Root Cause\n\nOn `asyncio.CancelledError` with `process_session_uncertain=True`, "
            "the uncertain-turn fence pins the chat ID even if tool calls are unavailable in the recovery path."
        ),
    ]
    for sample in false_positives:
        assert _is_tool_amnesia_refusal(sample, allowed_tools=full_tools) is False, sample
        assert _detect_tool_amnesia_match(sample, allowed_tools=full_tools) is None, sample


def test_tool_amnesia_still_detects_real_refusals_with_match_metadata() -> None:
    full_tools = {"Bash", "Read", "Edit", "Write"}
    real_cases = [
        ("No shell or git tools are available in this environment.", "en"),
        ("I have no local filesystem tools to inspect the repo.", "en"),
        ("Because this session runs through the client-side tool protocol without direct filesystem/shell execution.", "en"),
        ("The client-side tool declarations (Bash, Read) are not exposed in this runtime.", "native_leak"),
        ("client-side Read/Bash tools were not available in this runtime.", "native_leak"),
    ]
    for text, expected_cat in real_cases:
        matched = _detect_tool_amnesia_match(text, allowed_tools=full_tools)
        assert matched is not None, text
        assert matched[0] == expected_cat, (text, matched)
        assert _is_tool_amnesia_refusal(text, allowed_tools=full_tools) is True


def test_consume_upstream_stream_syncs_provisional_flush_and_post_emission_failure() -> None:
    """Flushing text downstream must update consume_upstream_stream state so post-emission failures are suppressed."""
    allowed_tools = {"Bash"}
    thought_acc = _FieldDeltaAccumulator("thoughts_delta", "thoughts")
    text_acc = _FieldDeltaAccumulator("text_delta", "text")
    tag_filter = _StreamTagFilter(allowed_tools)
    visible_text_parts: list[str] = []
    tool_calls: list[dict[str, object]] = []
    emitted_blocks: list[dict[str, object]] = []
    provisional_events: list[tuple[str, object]] = []
    provisional_mode = True
    downstream_emitted = False
    post_emission_failure_reason: str | None = None
    first_token_mono: float | None = None

    def _handle_tag_events(events: list[tuple[str, object]], *, check_hold: bool) -> list[tuple[str, object]]:
        nonlocal downstream_emitted, provisional_mode, post_emission_failure_reason, first_token_mono
        emitted, downstream_emitted, provisional_mode, post_emission_failure_reason, first_token_mono = (
            handle_tag_events_batch(
                events=events,
                check_hold=check_hold,
                downstream_emitted=downstream_emitted,
                provisional_mode=provisional_mode,
                post_emission_failure_reason=post_emission_failure_reason,
                provisional_events=provisional_events,
                visible_text_parts=visible_text_parts,
                emitted_blocks=emitted_blocks,
                tool_calls=tool_calls,
                allowed_tools=allowed_tools,
                require_tool_call=False,
                first_token_mono=first_token_mono,
            )
        )
        return emitted

    long_legit = "Verified all modules and tests cleanly. " * 25  # > 760 chars -> flushes provisional buffer

    async def fake_iter():
        yield SimpleNamespace(text=long_legit, text_delta="", thoughts="", thoughts_delta="", is_cumulative=True)
        # Subsequent transient generation failure after text already emitted must be suppressed!
        yield SimpleNamespace(
            text="I seem to be encountering an error. Can I try something else for you?",
            text_delta="",
            thoughts="",
            thoughts_delta="",
            is_cumulative=True,
        )

    async def run():
        stream_state = {}
        emitted_text = []
        async for kind, payload in consume_upstream_stream(
            upstream_iter=fake_iter(),
            client=SimpleNamespace(),
            use_ps=True,
            thought_acc=thought_acc,
            text_acc=text_acc,
            tag_filter=tag_filter,
            visible_text_parts=visible_text_parts,
            tool_calls=tool_calls,
            provisional_events=provisional_events,
            provisional_mode=provisional_mode,
            downstream_emitted=downstream_emitted,
            post_emission_failure_reason=post_emission_failure_reason,
            allowed_tools=allowed_tools,
            canned_refusal_retries=0,
            on_observed_identity=lambda _obj: None,
            mark_first_token=lambda: None,
            reset_pre_emission_state_cb=lambda: None,
            handle_tag_events_cb=_handle_tag_events,
            is_tool_amnesia_refusal_fn=_is_tool_amnesia_refusal,
            get_stream_flags_cb=lambda: (provisional_mode, downstream_emitted, post_emission_failure_reason),
        ):
            if kind == "__stream_state__":
                stream_state = payload
            elif kind == "text":
                emitted_text.append(payload)
        return stream_state, emitted_text

    state, emitted = asyncio.run(run())
    assert emitted
    assert state["downstream_emitted"] is True
    assert state["provisional_mode"] is False
    assert state["post_emission_failure_reason"] is not None
    assert "encountering an error" in state["post_emission_failure_reason"].lower()


def test_evaluate_post_stream_sticky_state_clears_prev_cid_on_post_emission_failure() -> None:
    discard_mock = AsyncMock()
    flushed, obs_meta, prev_cid, existing_meta = asyncio.run(
        evaluate_post_stream_sticky_state(
            post_emission_failure_reason="encountering an error",
            use_ps=True,
            limiter=SimpleNamespace(),
            serialized_ps_models=frozenset(),
            endpoint="/v1/messages",
            model="neon",
            tool_calls=[{"id": "t1", "name": "Bash", "input": {}}],
            candidate_visible="hi",
            allowed_tools={"Bash"},
            is_tool_amnesia_refusal_fn=_is_tool_amnesia_refusal,
            chat=None,
            active_chat=None,
            final_response=None,
            prev_cid="c_prev_1",
            existing_meta=("c_prev_1", "r_1", "rc_1"),
            observed_cids=[],
            store=SimpleNamespace(evict_chat=AsyncMock()),
            cleanup_lease=SimpleNamespace(),
            flush_provisional_fn=lambda: [],
            discard_chat_fn=discard_mock,
            logger=logging.getLogger(__name__),
        )
    )
    discard_mock.assert_awaited_once()
    assert flushed == []
    assert obs_meta == []
    assert prev_cid is None
    assert existing_meta is None


def test_handle_attempt_exception_post_tool_uncertain_does_not_evict_prev_cid() -> None:
    store = SimpleNamespace(evict_chat=AsyncMock())
    retain_mock = AsyncMock()
    discard_mock = AsyncMock()

    outcome = asyncio.run(
        handle_attempt_exception(
            error=ProcessSessionUncertainError("uncertain outcome"),
            client=SimpleNamespace(_running=True),
            limiter=SimpleNamespace(),
            slot_id=0,
            model="neon",
            endpoint="/v1/messages",
            use_ps=True,
            downstream_emitted=True,
            tool_calls=[{"id": "t1", "name": "Bash", "input": {}}],
            existing_meta=("c_prev_1", "r_1", "rc_1"),
            prev_cid="c_prev_1",
            final_response=None,
            active_chat=None,
            observed_cids=[],
            store=store,
            completed_failure_retries=0,
            continuation_retried=False,
            stability_retried=False,
            code_1095_retries=0,
            auth_refreshed=False,
            last_retry_reason=None,
            classify_exception_fn=lambda _e: SimpleNamespace(error=None),
            domain_error_codes=(),
            try_auto_refresh_fn=AsyncMock(return_value=False),
            init_client_fn=AsyncMock(),
            code_1095_schedule=(1.0,),
            discard_chat_fn=discard_mock,
            retain_uncertain_fn=retain_mock,
            stream_rate_limited_cls=RuntimeError,
            logger=logging.getLogger(__name__),
        )
    )
    assert outcome["action"] == "break_post_tool"
    assert outcome["evicted_prev_cid"] is None
    retain_mock.assert_awaited_once()
    store.evict_chat.assert_not_awaited()
    discard_mock.assert_not_awaited()


def test_sticky_store_helpers_reject_non_finite_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for bad in ("nan", "NaN", "inf", "-inf", "garbage"):
        monkeypatch.setenv("GEMINI_API_STICKY_IDLE_TTL", bad)
        assert _sticky_idle_ttl() == _STICKY_IDLE_TTL_SECONDS
        monkeypatch.setenv("GEMINI_API_SWEEP_INTERVAL", bad)
        assert _sweep_interval() == _SWEEP_INTERVAL_SECONDS


def test_configure_gateway_logging_installs_timestamped_handler(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_root = logging.Logger("test_gateway_root")
    monkeypatch.setattr(logging, "getLogger", lambda name=None: fake_root if name is None else logging.Logger(name))
    cli._configure_gateway_logging("info")
    assert len(fake_root.handlers) == 1
    fmt = fake_root.handlers[0].formatter
    assert fmt is not None
    assert "%(asctime)s" in (fmt._fmt or "")
    # Idempotent if root already has handlers
    cli._configure_gateway_logging("debug")
    assert len(fake_root.handlers) == 1


def test_reset_pre_emission_state_mutates_provisional_events_in_place() -> None:
    """In-place mutation keeps consume_upstream_stream's provisional_events reference in sync."""
    provisional_events: list[tuple[str, object]] = [
        ("thinking", "initial thought"),
        ("text", "stale draft text"),
    ]
    visible_text_parts = ["stale draft text"]
    tool_calls = [{"id": "c1", "name": "Bash", "input": {}}]
    emitted_blocks = [{"type": "text", "text": "stale draft text"}]

    _text_acc, _tag_filter, returned = reset_pre_emission_state(
        allowed_tools={"Bash"},
        visible_text_parts=visible_text_parts,
        tool_calls=tool_calls,
        emitted_blocks=emitted_blocks,
        provisional_events=provisional_events,
    )
    assert returned is provisional_events
    assert provisional_events == [("thinking", "initial thought")]
    assert visible_text_parts == []
    assert tool_calls == []
    assert emitted_blocks == []
