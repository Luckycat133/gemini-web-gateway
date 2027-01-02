"""Canned refusal, transient failure, and tool-amnesia classifiers for streamed replies."""

from __future__ import annotations

from functools import lru_cache
import re

from gemini_web_core.constants import (
    GEMINI_GENERIC_FAILURE_REPLY as GEMINI_GENERIC_FAILURE_REPLY,
    is_generation_failure_reply,
    is_research_refusal_reply,
)

from .refusal_patterns import (
    _CANNED_REFUSAL_RE as _CANNED_REFUSAL_RE,
    _CANNED_REFUSAL_REPLIES as _CANNED_REFUSAL_REPLIES,
    _CAP_READ_OR_FS_RE as _CAP_READ_OR_FS_RE,
    _CAP_SHELL_RE as _CAP_SHELL_RE,
    _CAP_WEB_RE as _CAP_WEB_RE,
    _CAP_WRITE_RE as _CAP_WRITE_RE,
    _EN_AMNESIA_HINTS,
    _FENCED_CODE_BLOCK_RE as _FENCED_CODE_BLOCK_RE,
    _GEMINI_ACTIVITY_OFF_CONTEXT_RE as _GEMINI_ACTIVITY_OFF_CONTEXT_RE,
    _GEMINI_ACTIVITY_URL_RE as _GEMINI_ACTIVITY_URL_RE,
    _INLINE_CODE_TOKEN_RE as _INLINE_CODE_TOKEN_RE,
    _LEADING_BOILERPLATE_RE as _LEADING_BOILERPLATE_RE,
    _MULTI_ASCII_HINTS,
    _NATIVE_ACTION_CARD_URL_RE as _NATIVE_ACTION_CARD_URL_RE,
    _NATIVE_LEAK_ASCII_HINTS,
    _NATIVE_LEAK_ZH_HINTS,
    _NATIVE_NOTEBOOK_URL_RE as _NATIVE_NOTEBOOK_URL_RE,
    _ORPHAN_CLOSE_TAG_PREFIX_RE as _ORPHAN_CLOSE_TAG_PREFIX_RE,
    _ORPHAN_CLOSE_TAG_SUFFIX_RE as _ORPHAN_CLOSE_TAG_SUFFIX_RE,
    _PROVISIONAL_BUFFER_MAX_CHARS as _PROVISIONAL_BUFFER_MAX_CHARS,
    _TOOL_AMNESIA_EN_RE as _TOOL_AMNESIA_EN_RE,
    _TOOL_AMNESIA_LEAD_WINDOW_CHARS as _TOOL_AMNESIA_LEAD_WINDOW_CHARS,
    _TOOL_AMNESIA_MULTILINGUAL_RE as _TOOL_AMNESIA_MULTILINGUAL_RE,
    _TOOL_AMNESIA_NATIVE_LEAK_RE as _TOOL_AMNESIA_NATIVE_LEAK_RE,
    _TOOL_AMNESIA_PROVISIONAL_SCAN_CHARS as _TOOL_AMNESIA_PROVISIONAL_SCAN_CHARS,
    _TOOL_AMNESIA_ZH_RE as _TOOL_AMNESIA_ZH_RE,
    _TRANSIENT_FAILURE_PHRASES as _TRANSIENT_FAILURE_PHRASES,
    _TRANSIENT_FAILURE_PREFIX_RE as _TRANSIENT_FAILURE_PREFIX_RE,
    _TRANSIENT_FAILURE_REPEAT_RE as _TRANSIENT_FAILURE_REPEAT_RE,
    _TRANSIENT_FAILURE_SUFFIX_RE as _TRANSIENT_FAILURE_SUFFIX_RE,
    _UNCLOSED_FENCE_RE as _UNCLOSED_FENCE_RE,
)
from ._hooks import _http_api_attr


def _is_quoted_match(text: str, start: int) -> bool:
    """Return True when a regex match appears inside inline quotes or backticks."""
    if start > 0 and text[start - 1] in {'"', "'", "`", "“", "‘", "「", "『"}:
        return True
    prefix = text[:start]
    if prefix.count("`") % 2 == 1 or prefix.count('"') % 2 == 1:
        return True
    if prefix.count("“") > prefix.count("”"):
        return True
    if prefix.count("「") > prefix.count("」"):
        return True
    if prefix.count("『") > prefix.count("』"):
        return True
    return False


def _normalize_ws(text: str) -> str:
    return " ".join(text.split()).strip()


def _has_transient_failure_keyword(text: str) -> bool:
    lower = text.lower()
    return (
        "encountering an error" in lower
        or "error doing what you asked" in lower
        or "hard time fulfilling" in lower
        or "something went wrong" in lower
        or "오류가 발생한 것 같습니다" in text
        or "<tool_call" in lower
        or "</tool_call>" in lower
    )


def _strip_amnesia_scan_copy(text: str) -> str:
    stripped = text
    if "```" in stripped:
        stripped = _FENCED_CODE_BLOCK_RE.sub(" ", stripped)
        if "```" in stripped:
            stripped = _UNCLOSED_FENCE_RE.sub(" ", stripped)
    lead_ch = stripped.lstrip()[:1]
    if lead_ch in {"#", "`", "c", "C"}:
        stripped = _LEADING_BOILERPLATE_RE.sub("", stripped)
    if "`" in stripped:
        stripped = _INLINE_CODE_TOKEN_RE.sub(r"\1", stripped)
    return _normalize_ws(stripped)


def _match_permitted_for_allowed_tools(match: re.Match[str], allowed_tools: set[str] | frozenset[str] | None) -> bool:
    if not allowed_tools:
        return True
    snippet = match.group(0)
    mentions_web = bool(_CAP_WEB_RE.search(snippet))
    mentions_shell = bool(_CAP_SHELL_RE.search(snippet))
    mentions_write = bool(_CAP_WRITE_RE.search(snippet))
    mentions_read_or_fs = bool(_CAP_READ_OR_FS_RE.search(snippet))
    if (
        mentions_shell
        and mentions_read_or_fs
        and not re.search(
            r"(?:\b(?:file[- ]?system|filesystem|files?|read(?:ing)?|open|view|inspect|any\s+tools?)\b|文件|路径|图片|读取|查看|代码|目录|仓库)",
            snippet,
            re.IGNORECASE,
        )
    ):
        mentions_read_or_fs = False
    if mentions_read_or_fs and not mentions_web:
        return True
    if not mentions_shell and not mentions_write and not mentions_web:
        return True
    lower_tools = [t.lower() for t in allowed_tools]
    has_shell = any(
        k in t
        for t in lower_tools
        for k in ("bash", "shell", "exec", "run_command", "terminal", "command", "powershell")
    )
    has_write = any(k in t for t in lower_tools for k in ("edit", "write", "patch", "replace", "create"))
    has_web = has_shell or any(
        k in t for t in lower_tools for k in ("webfetch", "websearch", "search", "fetch", "curl", "browser", "http")
    )
    has_read = has_shell or any(
        k in t
        for t in lower_tools
        for k in ("read", "glob", "grep", "find", "view", "cat", "file", "fs", "list_dir", "list_files")
    )
    if mentions_read_or_fs and mentions_web:
        return has_web or ("本地核对" in snippet and has_read)
    permitted = False
    if mentions_shell:
        permitted = permitted or has_shell
    if mentions_write:
        permitted = permitted or has_write
    if mentions_web:
        permitted = permitted or has_web
    return permitted


def _is_native_action_card_reply(text: str) -> bool:
    """Detect Gemini native confirmation/action-card replies from server-side extensions."""
    if not text:
        return False
    lower = text.lower()
    if "action_card_content/" not in lower and "elicit:" not in lower:
        return False
    stripped = _FENCED_CODE_BLOCK_RE.sub(" ", text)
    stripped = _UNCLOSED_FENCE_RE.sub(" ", stripped)
    for match in _NATIVE_ACTION_CARD_URL_RE.finditer(stripped):
        if not _is_quoted_match(stripped, match.start()):
            return True
    return False


def _has_unquoted_native_notebook_url(text: str) -> bool:
    """Detect unquoted Gemini NotebookLM URLs created/referenced by server-side extensions."""
    if not text or "gemini.google.com/notebook/" not in text.lower():
        return False
    stripped = _FENCED_CODE_BLOCK_RE.sub(" ", text)
    stripped = _UNCLOSED_FENCE_RE.sub(" ", stripped)
    for match in _NATIVE_NOTEBOOK_URL_RE.finditer(stripped):
        if not _is_quoted_match(stripped, match.start()):
            return True
    return False


def _has_unquoted_gemini_activity_leak(text: str) -> str | None:
    """Detect unquoted myactivity.google.com/product/gemini native Workspace-off leaks."""
    if not text or "myactivity.google.com/product/gemini" not in text.lower():
        return None
    stripped = _FENCED_CODE_BLOCK_RE.sub(" ", text)
    stripped = _UNCLOSED_FENCE_RE.sub(" ", stripped)
    if not _GEMINI_ACTIVITY_OFF_CONTEXT_RE.search(stripped):
        return None
    for match in _GEMINI_ACTIVITY_URL_RE.finditer(stripped):
        if not _is_quoted_match(stripped, match.start()):
            return match.group(0)[:100]
    return None


@lru_cache(maxsize=64)
def _compile_declared_tool_amnesia_re(names: tuple[str, ...]) -> re.Pattern[str] | None:
    if not names:
        return None
    escaped_names = "|".join(re.escape(name) for name in names)
    return re.compile(
        rf"(?:\bI\s+(?:currently\s+|still\s+)?(?:(?:do\s+not|don['’]t)\s+have|have\s+no)\s+"
        rf"(?:direct\s+)?(?:access\s+to\s+)?(?:(?:a|an|the)\s+)?(?:(?:client[- ]?side|local)\s+)?(?:{escaped_names})\s+tool\b"
        rf"|\bI\s+(?:cannot|can['’]t|am\s+(?:not\s+able|unable)\s+to)\s+"
        rf"(?:directly\s+)?(?:call|invoke|use|run|execute|emit\s+a\s+(?:(?:client[- ]?side|local)\s+)?(?:`?<tool_call>`?\s+block|call)\s+for)\s+"
        rf"(?:(?:the|a|an)\s+)?(?:(?:client[- ]?side|local)\s+)?(?:{escaped_names})(?:\s+tool)?"
        rf"(?:\s+(?:directly|here)){{0,2}}\b"
        rf"|\b(?:the|this|that)\s+(?:(?:client[- ]?side|local)\s+)?(?:{escaped_names})\s+tool\s+"
        rf"(?:(?:is\s+(?:currently\s+|actually\s+)?not|isn['’]t)\s+(?:currently\s+|actually\s+)?available"
        rf"|is\s+(?:currently\s+|actually\s+)?unavailable)\b"
        rf"|\b(?:{escaped_names})\b(?:\s*(?:tool|function))?\s+"
        rf"(?:is\s+(?:currently\s+|actually\s+)?not|isn['’]t)\s+"
        rf"(?:available|exposed|registered|enabled|in\s+(?:this|the)\s+(?:current\s+)?(?:tool\s+)?(?:namespace|toolset|session|environment))\b"
        rf"|\b(?:without|no)\s+(?:a\s+|an\s+|the\s+)?(?:{escaped_names})(?:\s*[/,]\s*(?:{escaped_names}))*\s+(?:tool|function)\b"
        rf"|(?:没有|无|缺少|未提供|未注册|未启用|未加载|不支持|找不到|无法(?:调用|使用|执行))(?:\s*(?:可用的|本地|直接))?\s*(?:{escaped_names})(?![A-Za-z0-9_])"
        rf"|(?<![A-Za-z0-9_])(?:{escaped_names})(?:\s*(?:[/、，,]|和|或)\s*(?:{escaped_names}))*(?:\s*工具)?[^。！？\n]{{0,20}}"
        rf"(?:不可用|不存在|未注册|未启用|未暴露|未提供|未加载|不在[^。！？\n]{{0,12}}(?:命名空间|工具集|列表)|无法(?:调用|使用|执行)))",
        re.IGNORECASE,
    )


def _detect_tool_amnesia_match(
    text: str,
    *,
    allowed_tools: set[str] | frozenset[str] | None = None,
    scan_full: bool = False,
) -> tuple[str, str] | None:
    """Return (category, matched_snippet) when a reply exhibits tool amnesia, else None."""
    if not text or not text.strip():
        return None
    if _is_native_action_card_reply(text):
        return ("native_action_card", "action_card_content")
    if allowed_tools:
        activity_leak = _has_unquoted_gemini_activity_leak(text)
        if activity_leak is not None:
            return ("native_activity_leak", activity_leak)
    cleaned = _strip_amnesia_scan_copy(text)
    cleaned_lower = cleaned.lower()
    is_cleaned_ascii = cleaned.isascii()
    if any(h in cleaned_lower for h in _NATIVE_LEAK_ASCII_HINTS) or (
        not is_cleaned_ascii and any(h in cleaned for h in _NATIVE_LEAK_ZH_HINTS)
    ):
        for match in _TOOL_AMNESIA_NATIVE_LEAK_RE.finditer(cleaned):
            if not _is_quoted_match(cleaned, match.start()):
                return ("native_leak", match.group(0)[:100])
    lead = cleaned if scan_full else cleaned[:_TOOL_AMNESIA_LEAD_WINDOW_CHARS]
    if not lead:
        return None
    lead_lower = cleaned_lower if scan_full else cleaned_lower[:_TOOL_AMNESIA_LEAD_WINDOW_CHARS]
    is_ascii = is_cleaned_ascii or lead.isascii()
    if any(h in lead_lower for h in _EN_AMNESIA_HINTS):
        for match in _TOOL_AMNESIA_EN_RE.finditer(lead):
            if not _is_quoted_match(lead, match.start()) and _match_permitted_for_allowed_tools(match, allowed_tools):
                return ("en", match.group(0)[:100])
    if not is_ascii:
        for match in _TOOL_AMNESIA_ZH_RE.finditer(lead):
            if not _is_quoted_match(lead, match.start()) and _match_permitted_for_allowed_tools(match, allowed_tools):
                return ("zh", match.group(0)[:100])
    if not is_ascii or any(h in lead_lower for h in _MULTI_ASCII_HINTS):
        for match in _TOOL_AMNESIA_MULTILINGUAL_RE.finditer(lead):
            if not _is_quoted_match(lead, match.start()) and _match_permitted_for_allowed_tools(match, allowed_tools):
                return ("multilingual", match.group(0)[:100])
    if allowed_tools and any(n.lower() in lead_lower for n in allowed_tools if n):
        cache_key = tuple(sorted((n for n in allowed_tools if n), key=lambda s: (-len(s), s)))
        declared_re = _compile_declared_tool_amnesia_re(cache_key)
        if declared_re is not None:
            for match in declared_re.finditer(lead):
                if not _is_quoted_match(lead, match.start()):
                    return ("declared_tool", match.group(0)[:100])
    return None


def _is_tool_amnesia_refusal(
    text: str,
    *,
    allowed_tools: set[str] | frozenset[str] | None = None,
    scan_full: bool = False,
) -> bool:
    """Detect EN/ZH refusals where the model forgets client-side tools are available."""
    return _detect_tool_amnesia_match(text, allowed_tools=allowed_tools, scan_full=scan_full) is not None


def _should_hold_provisional_buffer(
    text: str,
    *,
    has_tools: bool = False,
    allowed_tools: set[str] | frozenset[str] | None = None,
    require_tool_call: bool = False,
) -> bool:
    """Return True while streamed text should remain buffered before flushing downstream."""
    if not text:
        return True
    if len(text) <= _PROVISIONAL_BUFFER_MAX_CHARS:
        return True
    if _is_transient_failure_prefix(text) or _is_native_action_card_reply(text):
        return True
    if not has_tools and not allowed_tools:
        return False
    if require_tool_call and len(text) <= 4096:
        return True
    scan_text = _strip_amnesia_scan_copy(text)
    if len(scan_text) <= _TOOL_AMNESIA_PROVISIONAL_SCAN_CHARS:
        return True
    return _is_tool_amnesia_refusal(text, allowed_tools=allowed_tools)


def _is_retryable_canned_refusal(
    text: str,
    *,
    has_tools: bool = False,
    allowed_tools: set[str] | frozenset[str] | None = None,
) -> bool:
    normalized = _normalize_ws(text)
    if not normalized:
        return False
    gen_fail_fn = _http_api_attr("is_generation_failure_reply", is_generation_failure_reply)
    research_refusal_fn = _http_api_attr("is_research_refusal_reply", is_research_refusal_reply)
    return (
        normalized in _CANNED_REFUSAL_REPLIES
        or _is_transient_generation_failure(normalized)
        or _is_native_action_card_reply(text)
        or gen_fail_fn(normalized)
        or research_refusal_fn(normalized)
        or (len(normalized) <= _PROVISIONAL_BUFFER_MAX_CHARS and bool(_CANNED_REFUSAL_RE.match(normalized)))
        or ((has_tools or bool(allowed_tools)) and _is_tool_amnesia_refusal(text, allowed_tools=allowed_tools))
    )


def _is_transient_generation_failure(text: str) -> bool:
    normalized = _normalize_ws(text)
    if not normalized:
        return False
    if not _has_transient_failure_keyword(normalized):
        return False
    without_orphan_close = _ORPHAN_CLOSE_TAG_PREFIX_RE.sub("", normalized).strip()
    if not without_orphan_close:
        return False
    for candidate in (normalized, without_orphan_close):
        if candidate.rstrip(".?") in _TRANSIENT_FAILURE_PHRASES:
            return True
        if _TRANSIENT_FAILURE_REPEAT_RE.match(candidate):
            return True
        prefix_match = _TRANSIENT_FAILURE_PREFIX_RE.match(candidate)
        if prefix_match is not None:
            tail = candidate[prefix_match.end() :].strip().lower()
            if not tail or any(p.lower().startswith(tail) for p in _TRANSIENT_FAILURE_PHRASES):
                return True
    lower = normalized.lower()
    if "<tool_call" in lower and _TRANSIENT_FAILURE_SUFFIX_RE.search(normalized):
        return True
    return False


def _strip_transient_generation_failure_suffix(text: str) -> tuple[str, str | None]:
    """Strip trailing/standalone upstream transient generation failure phrases from text."""
    if not text or not text.strip():
        return text, None
    if not _has_transient_failure_keyword(text):
        return text, None
    if _is_transient_generation_failure(text):
        lower = text.lower()
        if "<tool_call" not in lower:
            return "", _normalize_ws(text)
    match = _TRANSIENT_FAILURE_SUFFIX_RE.search(text)
    if match is None:
        return text, None
    matched = _normalize_ws(match.group(0))
    prefix = text[: match.start()]
    if "<tool_call" not in prefix.lower() and "[tool_call" not in prefix.lower():
        prefix = _ORPHAN_CLOSE_TAG_SUFFIX_RE.sub("", prefix)
    return prefix.rstrip(), matched


def _is_transient_failure_prefix(text: str) -> bool:
    """Return True while streamed text still consists exclusively of known transient error phrasing."""
    normalized = _normalize_ws(text)
    if not normalized:
        return False
    if not _has_transient_failure_keyword(normalized):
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
    if open_idx < 0 or _is_quoted_match(stripped, open_idx):
        return False
    if "</tool_call>" in lower[open_idx:]:
        return False
    prefix = stripped[:open_idx].strip()
    return len(prefix) <= _PROVISIONAL_BUFFER_MAX_CHARS
