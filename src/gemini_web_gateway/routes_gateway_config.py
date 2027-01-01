"""Gateway /v1/gateway/config payload builder and PATCH request validator."""

from __future__ import annotations

from collections.abc import Mapping
import math
from typing import Any

from starlette.responses import JSONResponse


def build_gateway_config_payload(
    *,
    summary: Mapping[str, Any],
    limiter: Any,
    store: Any,
    watcher: Any,
    web_approvals_enabled: bool,
    prefer_conversation_allow: bool,
    mac_approvals_enabled: bool,
) -> dict[str, Any]:
    """Assemble the JSON payload returned by GET/PATCH /v1/gateway/config."""
    return {
        "max_concurrency": limiter.max_concurrent,
        "max_queue": limiter.max_queued,
        "queue_timeout_seconds": limiter.queue_timeout,
        "model_concurrency_limits": limiter.model_concurrency_limits(),
        "temporary_chat": summary["temporary_chat"],
        "prompt_cache_ttl_seconds": int(store.idle_ttl_seconds),
        "process_session_models": summary["process_session_models"],
        "process_session_max_prompt_bytes": summary["process_session_max_prompt_bytes"],
        "chat_only": summary["chat_only"],
        "web_task_approvals_enabled": web_approvals_enabled,
        "task_prefer_conversation_allow": prefer_conversation_allow,
        "task_approval_watcher_running": watcher is not None and not watcher.done(),
        "mac_app_approvals_enabled": mac_approvals_enabled,
    }


def _bad_config_response(message: str) -> JSONResponse:
    return JSONResponse(
        {"error": {"type": "invalid_request_error", "message": message}},
        status_code=400,
    )


def parse_gateway_config_patch(body: Any) -> tuple[dict[str, Any] | None, JSONResponse | None]:
    """Validate PATCH /v1/gateway/config body and return (parsed_fields, error_response)."""
    if not isinstance(body, Mapping):
        return None, _bad_config_response("Expected JSON object")

    max_conc: int | None = None
    if "max_concurrency" in body:
        raw_mc = body["max_concurrency"]
        if type(raw_mc) is not int or not (1 <= raw_mc <= 16):
            return None, _bad_config_response("max_concurrency must be an integer between 1 and 16")
        max_conc = raw_mc

    update_mq = "max_queue" in body
    max_q: int | None = None
    if update_mq:
        raw_mq = body["max_queue"]
        if raw_mq is not None and (type(raw_mq) is not int or not (0 <= raw_mq <= 1000)):
            return None, _bad_config_response(
                "max_queue must be null (unbounded) or an integer between 0 and 1000"
            )
        max_q = raw_mq

    q_timeout: float | None = None
    if "queue_timeout_seconds" in body:
        raw_qt = body["queue_timeout_seconds"]
        if (
            isinstance(raw_qt, bool)
            or not isinstance(raw_qt, (int, float))
            or not math.isfinite(raw_qt)
            or raw_qt < 0
            or raw_qt > 3600
        ):
            return None, _bad_config_response("queue_timeout_seconds must be a finite number between 0 and 3600")
        q_timeout = float(raw_qt)

    web_approvals: bool | None = None
    if "web_task_approvals_enabled" in body:
        raw_wa = body["web_task_approvals_enabled"]
        if type(raw_wa) is not bool:
            return None, _bad_config_response("web_task_approvals_enabled must be a boolean")
        web_approvals = raw_wa

    prefer_conv: bool | None = None
    if "task_prefer_conversation_allow" in body:
        raw_pc = body["task_prefer_conversation_allow"]
        if type(raw_pc) is not bool:
            return None, _bad_config_response("task_prefer_conversation_allow must be a boolean")
        prefer_conv = raw_pc

    return {
        "max_concurrency": max_conc,
        "update_max_queue": update_mq,
        "max_queue": max_q,
        "queue_timeout_seconds": q_timeout,
        "web_task_approvals_enabled": web_approvals,
        "task_prefer_conversation_allow": prefer_conv,
    }, None
