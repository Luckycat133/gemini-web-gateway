"""Retry-classification helpers extracted from stream_runner.py."""

from __future__ import annotations

from dataclasses import dataclass
import os
from typing import Any


@dataclass(frozen=True)
class RetryDecision:
    """Decision produced when classifying a non-fatal upstream stream error."""

    retry_requested: bool
    retry_fresh: bool
    retry_delay: float
    retry_reason: str | None
    increment_code_1095: bool = False
    set_stability_retried: bool = False
    preserve_sticky: bool = False
    client_reset_mode: str | None = None  # None | "reset_false" | "reset_true"
    mark_sg_pace: bool = False
    mark_sg_1095: bool = False
    should_evict_prev_cid: bool = False
    wrap_rate_limited: bool = False


def classify_stream_error(
    error: BaseException,
    *,
    downstream_emitted: bool,
    existing_meta: tuple[str, ...] | None,
    prev_cid: str | None,
    client_running: bool,
    code_1095_retries: int,
    code_1095_schedule: tuple[float, ...],
    stability_retried: bool,
    is_retryable_upstream_error_fn: Any,
    is_pytest: bool | None = None,
) -> RetryDecision:
    """Classify a stream exception into a retry or eviction/raise directive."""
    if is_pytest is None:
        is_pytest = bool(os.environ.get("PYTEST_CURRENT_TEST"))

    err_text = str(error)
    is_code_1095 = "code: 1095" in err_text
    can_retry = not downstream_emitted and (
        (is_code_1095 and code_1095_retries < len(code_1095_schedule))
        or (
            not is_code_1095
            and not stability_retried
            and is_retryable_upstream_error_fn(
                error,
                has_sticky_meta=existing_meta is not None,
                client_closed=not client_running,
            )
        )
    )
    if can_retry:
        if is_code_1095:
            retry_delay = 0.0 if is_pytest else code_1095_schedule[code_1095_retries]
            preserve_sticky = existing_meta is not None and (code_1095_retries + 1) == 1
            return RetryDecision(
                retry_requested=True,
                retry_fresh=not preserve_sticky,
                retry_delay=retry_delay,
                retry_reason="code_1095",
                increment_code_1095=True,
                preserve_sticky=preserve_sticky,
                mark_sg_pace=not is_pytest,
            )

        reset_mode: str | None = None
        if not client_running:
            reset_mode = "reset_false"
        elif any(t in err_text for t in ("curl: (", "SSL_connect", "Connection closed", "Status: 0")):
            reset_mode = "reset_true"
        return RetryDecision(
            retry_requested=True,
            retry_fresh=True,
            retry_delay=0.0,
            retry_reason="upstream_stability",
            set_stability_retried=True,
            client_reset_mode=reset_mode,
        )

    client_reset_mode = "reset_false" if (not is_code_1095 and not client_running) else None
    return RetryDecision(
        retry_requested=False,
        retry_fresh=False,
        retry_delay=0.0,
        retry_reason=None,
        client_reset_mode=client_reset_mode,
        should_evict_prev_cid=bool(prev_cid),
        mark_sg_1095=is_code_1095 and not is_pytest,
        wrap_rate_limited=is_code_1095,
    )
