"""Secret, cookie, and auth-header redaction for gateway logs and error responses."""

from __future__ import annotations

import importlib
import re
from typing import Any

_REDACTED = "[REDACTED]"

_PEM_BLOCK_RE = re.compile(
    r"-----BEGIN [A-Z0-9 ]{0,40}PRIVATE KEY(?: BLOCK)?-----.*?-----END [A-Z0-9 ]{0,40}PRIVATE KEY(?: BLOCK)?-----",
    re.DOTALL,
)
_JWT_RE = re.compile(r"(?<![A-Za-z0-9_-])eyJ[A-Za-z0-9_-]{10,4096}\.eyJ[A-Za-z0-9_-]{10,4096}\.[A-Za-z0-9_-]{10,4096}")
_PREFIX_SECRET_RE = re.compile(
    r"\b(?:AKIA[0-9A-Z]{16}|gh[pousr]_[A-Za-z0-9]{20,1024}|github_pat_[A-Za-z0-9_]{22,1024}"
    r"|xox[baprs]-[A-Za-z0-9-]{10,1024}|AIza[0-9A-Za-z_-]{30,1024}|sk-(?:proj-|ant-)?[A-Za-z0-9_-]{20,1024})\b"
)
_AUTH_HEADER_RE = re.compile(
    r"(?i)(\b(?:proxy-)?authorization\s*[:=]\s*[\"']?(?:bearer|basic|digest|token|apikey)\s+)([^\s\"',;\]}]+)"
)
_BEARER_TOKEN_RE = re.compile(r"(?i)(\bBearer\s+)([A-Za-z0-9._~+/=%-]{12,4096})")
_COOKIE_HEADER_RE = re.compile(r"(?i)(\b(?:set-)?cookie2?\s*[:=]\s*)([^\r\n\"'\]}]+)")
_GEMINI_TOKEN_PAIR_RE = re.compile(
    r"(?i)(\b(?:__Secure-1PSID(?:TS|CC)?|__Secure-3PSID(?:TS|CC)?|NID|SIDCC|SNlM0e|f\.sid|at)"
    r"(?:\s*[\"']?\s*[:=]\s*[\"']?|=|%3[dD]))([^\s&\"',;\\\]})]{6,4096})"
)
_QUERY_SECRET_RE = re.compile(
    r"(?i)([?&;#](?:api[_-]?key|access[_-]?token|refresh[_-]?token|auth[_-]?token|id[_-]?token|token|secret|password|passwd|cookie|session[_-]?id|key|at)=)([^&\s\"'<>#;\\]{4,4096})"
)
_JSON_SECRET_FIELD_RE = re.compile(
    r"""(?i)("(?:__Secure-1PSID(?:TS|CC)?|SNlM0e|authorization|proxy-authorization|cookie|set-cookie|api[_-]?key|access[_-]?token|refresh[_-]?token|token|secret|password)"\s*:\s*")([^"\\\r\n]{6,4096})(")"""
)
# Exact C-speed literal pre-filter triggers covering both local and gemini-web-core redaction rules.
_SENSITIVE_LOWER_HINTS: tuple[str, ...] = (
    "-----begin ",
    "eyj",
    "akia",
    "ghp_",
    "gho_",
    "ghu_",
    "ghs_",
    "ghr_",
    "github_pat_",
    "xox",
    "aiza",
    "sk-",
    "bearer",
    "basic",
    "digest",
    "authorization",
    "cookie",
    "psid",
    "nid=",
    "nid:",
    "nid%3d",
    "sidcc",
    "snlm0e",
    "f.sid",
    "sapisid",
    "apisid",
    "lsid",
    "osid",
    "__secure-",
    "__host-",
    "sb-sb-auth-token",
    "/users/",
    "/home/",
    "\\users\\",
    "key=",
    "token=",
    "secret=",
    "password=",
    "passwd=",
    "session_id=",
    "session-id=",
    "&at=",
    "?at=",
    ";at=",
    "#at=",
    "at%3d",
    '":',
    '" :',
)
_UNSET = object()
_CACHED_CORE_REDACT: Any = _UNSET


def _may_contain_sensitive(text: str) -> bool:
    low = text.lower()
    return any(hint in low for hint in _SENSITIVE_LOWER_HINTS)


def _redact_cookie_pairs(raw_cookie: str) -> str:
    parts: list[str] = []
    for segment in raw_cookie.split(";"):
        name, eq, val = segment.partition("=")
        if not eq:
            parts.append(segment)
            continue
        stripped_name = name.strip().lower()
        if stripped_name in {"path", "domain", "expires", "max-age", "samesite", "priority"}:
            parts.append(segment)
            continue
        bare = val.strip().strip('"')
        if bare in {_REDACTED, "<redacted>"} or len(bare) < 6:
            parts.append(segment)
        else:
            parts.append(name + eq + val.replace(bare, _REDACTED, 1))
    return ";".join(parts)


def _fallback_redact_text(text: str) -> str:
    """Defensive local redactor used when gemini_web_core.infrastructure.redaction is absent."""
    if not text:
        return text
    out = _PEM_BLOCK_RE.sub(_REDACTED, text)
    out = _JWT_RE.sub(_REDACTED, out)
    out = _PREFIX_SECRET_RE.sub(_REDACTED, out)
    out = _AUTH_HEADER_RE.sub(rf"\1{_REDACTED}", out)
    out = _BEARER_TOKEN_RE.sub(rf"\1{_REDACTED}", out)
    out = _COOKIE_HEADER_RE.sub(lambda m: m.group(1) + _redact_cookie_pairs(m.group(2)), out)
    out = _GEMINI_TOKEN_PAIR_RE.sub(rf"\1{_REDACTED}", out)
    out = _QUERY_SECRET_RE.sub(rf"\1{_REDACTED}", out)
    out = _JSON_SECRET_FIELD_RE.sub(rf"\1{_REDACTED}\3", out)
    return out


def _core_redact_fn() -> Any:
    global _CACHED_CORE_REDACT
    if _CACHED_CORE_REDACT is not _UNSET:
        return _CACHED_CORE_REDACT
    try:
        mod = importlib.import_module("gemini_web_core.infrastructure.redaction")
        _CACHED_CORE_REDACT = getattr(mod, "redact_text", None)
    except Exception:
        _CACHED_CORE_REDACT = None
    return _CACHED_CORE_REDACT


def redact_gateway_text(text: str, *, known_secrets: tuple[str, ...] = ()) -> str:
    """Redact credentials, cookies, and tokens from log details and error responses."""
    if not text:
        return text
    if not known_secrets and not _may_contain_sensitive(text):
        return text
    core_fn = _core_redact_fn()
    if callable(core_fn):
        try:
            return str(core_fn(text, known_secrets=known_secrets))
        except TypeError:
            return str(core_fn(text))
        except Exception:
            pass
    cleaned = text
    for secret in sorted((s for s in known_secrets if s and len(s) >= 6), key=len, reverse=True):
        cleaned = cleaned.replace(secret, _REDACTED)
    return _fallback_redact_text(cleaned)
