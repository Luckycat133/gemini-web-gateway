"""Structured outcome logging and terminal telemetry helpers for streaming requests."""

from __future__ import annotations

from collections.abc import Callable
import json
import logging
import time
from typing import Any, Protocol, TypedDict

from .concurrency import _api_error_response_parts
from .protocol import _estimate_tokens
from .redaction import redact_gateway_text
from .telemetry import GatewayTelemetry, RequestRecord

logger = logging.getLogger(__name__)


class StreamTelemetryState(TypedDict):
    """Mutable single-shot telemetry guard shared across stream lifecycle paths."""

    recorded: bool


class RequestRecordFactory(Protocol):
    """Constructor protocol for building sanitized stream telemetry records."""

    def __call__(
        self,
        *,
        id: str,
        timestamp: float,
        endpoint: str,
        model: str,
        thinking_level: str,
        transport: str,
        temporary: bool,
        sticky_hit: bool,
        tools_count: int,
        tool_calls_count: int,
        input_tokens_est: int,
        output_tokens_est: int,
        cached_tokens_est: int,
        wait_ms: int,
        elapsed_ms: int,
        status: str,
        ttft_ms: int | None = None,
        error_type: str | None = None,
        error_code: str | None = None,
        retry_count: int = 0,
        retry_reason: str | None = None,
    ) -> RequestRecord: ...


class TelemetryRecorder(Protocol):
    """Recorder protocol compatible with GatewayTelemetry and test doubles."""

    def record(
        self,
        record: RequestRecord,
        *,
        tool_amnesia_retries: int = 0,
        canned_refusal_retries: int = 0,
    ) -> None: ...


def log_request_outcome(
    *,
    endpoint: str,
    model: str,
    thinking_level: str,
    transport_label: str,
    used_temporary: bool,
    sticky_hit: bool,
    tools_count: int,
    tool_calls_count: int,
    wait_ms: int,
    elapsed_ms: int,
    slow_wait_ms: int,
    slow_elapsed_ms: int,
    status: str = "ok",
    error: BaseException | None = None,
    cancelled: bool = False,
) -> None:
    """Emit structured request and slow-request log lines."""
    if cancelled:
        logger.warning(
            "gateway_request_cancelled endpoint=%s model=%s stage=%s wait_ms=%d elapsed_ms=%d",
            endpoint,
            model,
            "queued" if wait_ms == elapsed_ms else "running",
            wait_ms,
            elapsed_ms,
        )
        return
    if error is not None:
        err_exc = error if isinstance(error, Exception) else Exception(str(error))
        status_code, err_type, _msg, _hdrs = _api_error_response_parts(err_exc, anthropic=(endpoint == "/v1/messages"))
        err_name = err_type or type(error).__name__
        detail = redact_gateway_text(" ".join(str(error).split()))[:240]
        logger.warning(
            "gateway_request_error status=%s err=%s endpoint=%s model=%s wait_ms=%d elapsed_ms=%d detail=%s",
            status_code,
            err_name,
            endpoint,
            model,
            wait_ms,
            elapsed_ms,
            detail,
        )
        if wait_ms >= slow_wait_ms or elapsed_ms >= slow_elapsed_ms:
            logger.warning(
                "gateway_slow_request status=error code=%s err=%s endpoint=%s model=%s wait_ms=%d elapsed_ms=%d",
                status_code,
                err_name,
                endpoint,
                model,
                wait_ms,
                elapsed_ms,
            )
        return
    logger.info(
        "gateway_request endpoint=%s model=%s thinking=%s transport=%s temporary=%d sticky=%s tools=%d tool_calls=%d wait_ms=%d elapsed_ms=%d",
        endpoint,
        model,
        thinking_level,
        transport_label,
        1 if used_temporary else 0,
        "hit" if sticky_hit else "miss",
        tools_count,
        tool_calls_count,
        wait_ms,
        elapsed_ms,
    )
    if wait_ms >= slow_wait_ms or elapsed_ms >= slow_elapsed_ms:
        logger.warning(
            "gateway_slow_request status=%s endpoint=%s model=%s wait_ms=%d elapsed_ms=%d",
            status,
            endpoint,
            model,
            wait_ms,
            elapsed_ms,
        )


def record_stream_telemetry(
    *,
    telemetry: TelemetryRecorder | GatewayTelemetry | None,
    telemetry_state: Any,
    request_record_cls: Any,
    ticket_id: str,
    endpoint: str,
    model: str,
    thinking_level: str,
    used_process_session: bool,
    used_temporary: bool,
    sticky_hit: bool,
    tools_count: int,
    tool_calls: list[dict[str, Any]],
    total_input_tokens_est: int,
    cached_tokens: int,
    estimate_tokens: Callable[[str], int],
    started: float,
    slot_acquired_at: float | None,
    retry_count: int,
    last_retry_reason: str | None,
    tool_amnesia_retries: int,
    canned_refusal_retries: int,
    ttft_ms: int | None = None,
    full_visible: str = "",
    full_thinking: str = "",
    error: BaseException | None = None,
    cancelled: bool = False,
) -> tuple[int, int, str]:
    """Record a terminal stream telemetry entry once and return (wait_ms, elapsed_ms, transport_label)."""
    elapsed_ms = int((time.monotonic() - started) * 1000)
    wait_ms = (
        int((slot_acquired_at - started) * 1000)
        if slot_acquired_at is not None
        else (elapsed_ms if error is not None or cancelled else 0)
    )
    transport_label = "process_session" if used_process_session else "stream_generate"
    if telemetry is None or telemetry_state.get("recorded"):
        return max(0, wait_ms), max(0, elapsed_ms), transport_label

    telemetry_state["recorded"] = True
    cached_est = min(cached_tokens, total_input_tokens_est) if sticky_hit else 0
    if cancelled:
        record = request_record_cls(
            id=ticket_id,
            timestamp=time.time(),
            endpoint=endpoint,
            model=model,
            thinking_level=thinking_level,
            transport=transport_label,
            temporary=used_temporary,
            sticky_hit=sticky_hit,
            tools_count=tools_count,
            tool_calls_count=len(tool_calls),
            input_tokens_est=total_input_tokens_est,
            output_tokens_est=0,
            cached_tokens_est=cached_est,
            wait_ms=max(0, wait_ms),
            elapsed_ms=max(0, elapsed_ms),
            status="error",
            ttft_ms=ttft_ms,
            error_type="client_cancelled",
            error_code="499",
            retry_count=retry_count,
            retry_reason=last_retry_reason,
        )
    elif error is not None:
        err_exc = error if isinstance(error, Exception) else Exception(str(error))
        status_code, err_type, _msg, _hdrs = _api_error_response_parts(err_exc, anthropic=(endpoint == "/v1/messages"))
        record = request_record_cls(
            id=ticket_id,
            timestamp=time.time(),
            endpoint=endpoint,
            model=model,
            thinking_level=thinking_level,
            transport=transport_label,
            temporary=used_temporary,
            sticky_hit=sticky_hit,
            tools_count=tools_count,
            tool_calls_count=len(tool_calls),
            input_tokens_est=total_input_tokens_est,
            output_tokens_est=0,
            cached_tokens_est=cached_est,
            wait_ms=max(0, wait_ms),
            elapsed_ms=max(0, elapsed_ms),
            status="error",
            ttft_ms=ttft_ms,
            error_type=err_type or type(error).__name__,
            error_code=str(status_code),
            retry_count=retry_count,
            retry_reason=last_retry_reason,
        )
    else:
        out_tokens_est = (
            estimate_tokens(full_visible)
            + estimate_tokens(full_thinking)
            + sum(
                estimate_tokens(str(call.get("name", "")))
                + estimate_tokens(json.dumps(call.get("input", {}), ensure_ascii=False))
                for call in tool_calls
            )
        )
        record = request_record_cls(
            id=ticket_id,
            timestamp=time.time(),
            endpoint=endpoint,
            model=model,
            thinking_level=thinking_level,
            transport=transport_label,
            temporary=used_temporary,
            sticky_hit=sticky_hit,
            tools_count=tools_count,
            tool_calls_count=len(tool_calls),
            input_tokens_est=total_input_tokens_est,
            output_tokens_est=out_tokens_est,
            cached_tokens_est=cached_est,
            wait_ms=max(0, wait_ms),
            elapsed_ms=max(0, elapsed_ms),
            status="ok",
            ttft_ms=ttft_ms,
            retry_count=retry_count,
            retry_reason=last_retry_reason,
        )
    telemetry.record(
        record,
        tool_amnesia_retries=tool_amnesia_retries,
        canned_refusal_retries=canned_refusal_retries,
    )
    return max(0, wait_ms), max(0, elapsed_ms), transport_label


def record_and_log_outcome(
    *,
    telemetry: Any,
    telemetry_state: dict[str, bool],
    request_record_cls: Any,
    ticket_id: str,
    endpoint: str,
    model: str,
    thinking_level: str,
    used_process_session: bool,
    used_temporary: bool,
    sticky_hit: bool,
    tools_count: int,
    tool_calls: list[dict[str, Any]],
    total_input_tokens_est: int,
    cached_tokens: int,
    started: float,
    slot_acquired_at: float | None,
    retry_count: int,
    last_retry_reason: str | None,
    tool_amnesia_retries: int,
    canned_refusal_retries: int,
    slow_wait_ms: int,
    slow_elapsed_ms: int,
    ttft_ms: int | None = None,
    full_visible: str = "",
    full_thinking: str = "",
    error: BaseException | None = None,
    cancelled: bool = False,
) -> None:
    """Record terminal telemetry and emit structured request + slow-request logs."""
    wait_ms, elapsed_ms, transport_label = record_stream_telemetry(
        telemetry=telemetry,
        telemetry_state=telemetry_state,
        request_record_cls=request_record_cls,
        ticket_id=ticket_id,
        endpoint=endpoint,
        model=model,
        thinking_level=thinking_level,
        used_process_session=used_process_session,
        used_temporary=used_temporary,
        sticky_hit=sticky_hit,
        tools_count=tools_count,
        tool_calls=tool_calls,
        total_input_tokens_est=total_input_tokens_est,
        cached_tokens=cached_tokens,
        estimate_tokens=_estimate_tokens,
        started=started,
        slot_acquired_at=slot_acquired_at,
        retry_count=retry_count,
        last_retry_reason=last_retry_reason,
        tool_amnesia_retries=tool_amnesia_retries,
        canned_refusal_retries=canned_refusal_retries,
        ttft_ms=ttft_ms,
        full_visible=full_visible,
        full_thinking=full_thinking,
        error=error,
        cancelled=cancelled,
    )
    log_request_outcome(
        endpoint=endpoint,
        model=model,
        thinking_level=thinking_level,
        transport_label=transport_label,
        used_temporary=used_temporary,
        sticky_hit=sticky_hit,
        tools_count=tools_count,
        tool_calls_count=len(tool_calls),
        wait_ms=wait_ms,
        elapsed_ms=elapsed_ms,
        slow_wait_ms=slow_wait_ms,
        slow_elapsed_ms=slow_elapsed_ms,
        status="ok",
        error=error,
        cancelled=cancelled,
    )
