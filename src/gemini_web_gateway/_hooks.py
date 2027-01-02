"""Shared lightweight runtime hooks and numeric coercion helpers."""

from __future__ import annotations

from contextlib import suppress
import math
import sys
import time
from typing import Any


def _http_api_attr(name: str, default: Any) -> Any:
    """Resolve a monkeypatchable attribute from `gemini_web_gateway.http_api` if loaded."""
    mod = sys.modules.get("gemini_web_gateway.http_api")
    if mod is not None and hasattr(mod, name):
        return getattr(mod, name)
    return default


def _time_mod() -> Any:
    """Return the active `time` module (respecting monkeypatches on `http_api.time`)."""
    return _http_api_attr("time", time)


def _to_finite_float(value: Any) -> float | None:
    """Coerce a value to a finite float, returning None for booleans/NaN/Inf/invalid values."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        num = float(value)
        return num if math.isfinite(num) else None
    with suppress(TypeError, ValueError):
        num = float(str(value).strip())
        return num if math.isfinite(num) else None
    return None
