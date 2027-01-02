"""CI hygiene checks ensuring no real secrets or private home paths enter src/ or tests/."""

from __future__ import annotations

import logging
import os
from pathlib import Path
import re
import stat

from gemini_web_gateway.concurrency_errors import _api_error_response_parts
from gemini_web_gateway.redaction import redact_gateway_text
from gemini_web_gateway.stream_telemetry import log_request_outcome

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SCAN_DIRS = (_REPO_ROOT / "src", _REPO_ROOT / "tests")
_MAX_FILE_BYTES = 2 * 1024 * 1024
_EXCLUDED_DIRS = frozenset({"__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache", ".venv", ".git"})
_ALLOWED_HOME_USERS = frozenset({"demo", "alice", "bob", "test", "user", "example", "dev", "runner", "ci"})
_PLACEHOLDER_RE = re.compile(r"example|placeholder|dummy|fake|sample|test|xxxx|\*{3}", re.IGNORECASE)

_SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("AWS access key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("GitHub token", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,256}\b")),
    ("GitHub PAT", re.compile(r"\bgithub_pat_[A-Za-z0-9_]{22,256}\b")),
    ("Slack token", re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{10,256}\b")),
    ("Google API key", re.compile(r"\bAIza[0-9A-Za-z_-]{30,256}\b")),
    ("OpenAI/Anthropic key", re.compile(r"\bsk-(?:proj-|ant-)?[A-Za-z0-9_-]{24,256}\b")),
    ("Private key block", re.compile(r"-----BEGIN [A-Z0-9 ]{0,40}PRIVATE KEY-----")),
    ("Real 1PSID cookie literal", re.compile(r"__Secure-1PSID\s*=\s*g\.a000[A-Za-z0-9._-]{20,}")),
)
_PRIVATE_HOME_RE = re.compile(r"(?:/Users/|/home/|C:\\\\Users\\\\)([A-Za-z0-9._-]{2,64})[/\\]")


def _read_regular_bounded(path: Path) -> bytes | None:
    try:
        st = os.lstat(path)
        if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
            return None
        flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
        with os.fdopen(os.open(str(path), flags), "rb") as handle:
            if not stat.S_ISREG(os.fstat(handle.fileno()).st_mode):
                return None
            data = handle.read(_MAX_FILE_BYTES + 1)
    except OSError:
        return None
    if len(data) > _MAX_FILE_BYTES or b"\x00" in data:
        return None
    return data


def test_repo_contains_no_real_secrets_or_private_home_paths() -> None:
    findings: list[str] = []
    for root in _SCAN_DIRS:
        if not root.is_dir():
            continue
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = sorted(d for d in dirnames if d not in _EXCLUDED_DIRS and not Path(dirpath, d).is_symlink())
            for filename in sorted(filenames):
                path = Path(dirpath, filename)
                if path.suffix.lower() not in {".py", ".json", ".toml", ".yaml", ".yml", ".md", ".txt"}:
                    continue
                raw = _read_regular_bounded(path)
                if raw is None:
                    continue
                text = raw.decode("utf-8", errors="replace")
                rel = path.relative_to(_REPO_ROOT)
                for lineno, line in enumerate(text.splitlines(), start=1):
                    for label, pattern in _SECRET_PATTERNS:
                        for match in pattern.finditer(line):
                            if not _PLACEHOLDER_RE.search(match.group(0)):
                                findings.append(f"{rel}:{lineno}: {label}")
                    for home_match in _PRIVATE_HOME_RE.finditer(line):
                        user = home_match.group(1).lower()
                        if user not in _ALLOWED_HOME_USERS:
                            findings.append(f"{rel}:{lineno}: private home path user={user!r}")
    assert findings == [], "Secret/privacy hygiene violations:\n" + "\n".join(findings)


def test_gateway_redaction_scrubs_cookies_tokens_and_telemetry_errors(caplog: object) -> None:
    from gemini_web_gateway.redaction import _fallback_redact_text

    psid = "g.a000DEMO_PSID_SECRET_TOKEN_1234567890"
    psidts = "sidts-CjIBDEMO_ROTATED_SECRET_9876543210"
    snlm0e = "AJuLMuDEMO_SNLM0E_CSRF_TOKEN_ABCDEF1234"
    bearer = "eyJhbGciOiJSUzI1NiJ9.eyJzdWIiOiJ1c2VyMTIzNDU2In0.SIGNATURE_DEMO_PART_123456789"
    raw = (
        f"Upstream failed:\n"
        f"Cookie: __Secure-1PSID={psid}; __Secure-1PSIDTS={psidts}; Path=/\n"
        f"Authorization: Bearer {bearer}\n"
        f"SNlM0e={snlm0e}\n"
        f"https://gemini.google.com/app?at=SECRET_QUERY_AT_999999&hl=en"
    )
    for fn in (redact_gateway_text, _fallback_redact_text):
        redacted = fn(raw)
        for secret in (psid, psidts, snlm0e, bearer, "SECRET_QUERY_AT_999999"):
            assert secret not in redacted
        assert "__Secure-1PSID=" in redacted
        assert "Path=/" in redacted
        assert "hl=en" in redacted

    status, _err_type, msg, _hdrs = _api_error_response_parts(RuntimeError(raw), anthropic=True)
    assert status == 502
    for secret in (psid, psidts, snlm0e, bearer, "SECRET_QUERY_AT_999999"):
        assert secret not in msg

    with caplog.at_level(logging.WARNING):  # type: ignore[union-attr]
        log_request_outcome(
            endpoint="/v1/messages",
            model="neon",
            thinking_level="medium",
            transport_label="process_session",
            used_temporary=True,
            sticky_hit=False,
            tools_count=1,
            tool_calls_count=0,
            wait_ms=1,
            elapsed_ms=5,
            slow_wait_ms=5000,
            slow_elapsed_ms=30000,
            error=RuntimeError(raw),
        )
    logged = "\n".join(rec.getMessage() for rec in caplog.records)  # type: ignore[union-attr]
    for secret in (psid, psidts, snlm0e, bearer, "SECRET_QUERY_AT_999999"):
        assert secret not in logged

    # Spaced/tabbed JSON secret keys & bare at=/NID= pairs must never bypass redaction
    for sample, leaked in (
        ('{"password"  : "supersecret123"}', "supersecret123"),
        ('{"secret"\t:\t"mysecretvalue999"}', "mysecretvalue999"),
        ("at=my_xsrf_secret_value", "my_xsrf_secret_value"),
        ("NID = my_nid_secret_123456", "my_nid_secret_123456"),
    ):
        for fn in (redact_gateway_text, _fallback_redact_text):
            assert leaked not in fn(sample)
