"""Stream delta accumulation, tag filtering, keepalive pumping, and failure detection."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import aclosing, suppress
import json
import re
import sys
from typing import Any
import uuid

from gemini_web_core.constants import (
    GEMINI_GENERIC_FAILURE_REPLY,
    is_generation_failure_reply,
    is_research_refusal_reply,
)
from gemini_web_core.services.streams import StreamTextAccumulator

_SSE_KEEPALIVE_INTERVAL_SECONDS = 20.0
_PROVISIONAL_BUFFER_MAX_CHARS = 160
_TOOL_AMNESIA_PROVISIONAL_SCAN_CHARS = 760
_TOOL_AMNESIA_LEAD_WINDOW_CHARS = 1200

_FENCED_CODE_BLOCK_RE = re.compile(r"```.*?```", re.DOTALL)
_UNCLOSED_FENCE_RE = re.compile(r"```.*\Z", re.DOTALL)
_INLINE_CODE_TOKEN_RE = re.compile(r"`([A-Za-z0-9_.:/*-]{1,48})`")
_LEADING_BOILERPLATE_RE = re.compile(
    r"\A(?:\s*(?:claude-mem\s+has\s+paused[^\n]*|#{1,6}\s+[^\n]*)\n+)+",
    re.IGNORECASE,
)

# Unconditional Gemini native-runtime leak signals (scoped to refusal/availability/tool-call context).
_TOOL_AMNESIA_NATIVE_LEAK_RE = re.compile(
    r"(?:"
    r"\bonly\s+(?:(?:google:[A-Za-z0-9_*]+|notebooklm:[A-Za-z0-9_*]+|retriever:[A-Za-z0-9_*]+|default_api:[A-Za-z0-9_*]+)(?:\s*,\s*(?:and\s+)?|\s+and\s+)?){1,5}\s+(?:is|are)\s+(?:callable|available|exposed)\b"
    r"|\bdefault_api:[A-Za-z0-9_*]+(?:(?:\s*/\s*|\s*,\s*|\s+(?:and|or)\s+)(?:default_api:[A-Za-z0-9_*]+|ToolSearch)){0,4}[^.!?\n]{0,40}\b(?:(?:is|are)\s+(?:not\s+available|unavailable|not\s+exposed|not\s+registered)|(?:returned|failed\s+with)\s+(?:INVALID_ARGUMENT|agent_error))\b"
    r"|\b(?:not\s+exposed|not\s+available|unavailable)\s+as\s+callable\s+(?:native\s+)?(?:tools?|declarations?)\b"
    r"|\b(?:(?:client\s+)?tool\s+dispatcher|dispatcher|runtime)\b[^.!?\n]{0,60}\brejected\b[^.!?\n]{0,80}\binvalid\s+declarations?\b"
    r"|\b(?:calling\s+[A-Za-z0-9_.:-]+|(?:the\s+)?(?:initial\s+)?(?:read|status|bash|edit|write|tool|function)(?:\s*/\s*(?:read|status|bash|edit|write|tool|function))*\s+calls?|ToolSearch|tool\s+declarations?)\b[^.!?\n]{0,45}\b(?:returned|failed\s+with)\b[^.!?\n]{0,30}\b(?:INVALID_ARGUMENT|agent_error)\b"
    r"|\b(?:tool[- ]?calling|tool)\s+interface\s+(?:no\s+longer\s+exposes|does\s+not\s+expose|doesn['’]t\s+expose|is\s+(?:not\s+available|unavailable|disabled|missing))\b"
    r"|\bINVALID_ARGUMENT\s*:\s*function\s+does\s+not\s+exist\b"
    r"|\bclient[- ]side\s+tools?\s+(?:not|were\s+not|cannot\s+be)\s+executed\s+in\s+this\s+(?:runtime|environment|session|turn)\b"
    r"|\bno\s+client\s+\[tool_result\][^\n.!?)）]{0,40}\bwere\s+executed\b"
    r"|\bwithout\s+direct\s+(?:filesystem|file[- ]?system|file[- ]?write|shell)(?:\s*/\s*(?:filesystem|file[- ]?system|file[- ]?write|shell|execution))*\s+execution\b"
    r")",
    re.IGNORECASE,
)

_TOOL_AMNESIA_EN_RE = re.compile(
    r"(?:"
    r"\bI\s+(?:currently\s+|still\s+|no\s+longer\s+)?(?:(?:do\s+not|don['’]t)\s+have|have\s+no)\s+"
    r"(?:direct\s+)?(?:(?:(?:access|ability|the\s+ability|way|means)\s+to|tools?\s+(?:to|for)|any)\s+)?"
    r"(?:(?:your|the|any)\s+)?"
    r"(?:"
    r"(?:local\s+)?file[- ]?system"
    r"|local\s+(?:files?|directories|folders?|disk|machine|environment|repo(?:sitory)?|workspace)"
    r"|(?:your|the)\s+(?:local\s+)?(?:files?|workspace|repo(?:sitory)?|codebase|machine|computer|terminal|shell)"
    r"|(?:(?:[A-Za-z0-9_/-]+(?:,\s*(?:(?:or|and)\s+)?|\s+(?:or|and)\s+)){0,5})?"
    r"(?:file[- ]?system|filesystem|file[- ]?(?:read(?:ing)?|edit(?:ing)?|writ(?:ing|e)?|access)|local|shell|bash|terminal|command[- ]?line|execution|coding|Read|Edit|Write|Bash|Grep|Glob)\s+tools?"
    r"|tools?\s+(?:(?:to|that\s+can)\s+(?:read|open|view|inspect|edit|modify|write|create|delete|search|run|execute)|available|enabled|provided|attached|in\s+this\s+(?:session|environment|conversation|chat))"
    r"|(?:directly\s+)?(?:read|open|view|inspect|edit|modify|write|create|delete|search|run|execute)"
    r"(?:\s+(?:or\s+)?(?:read|open|view|inspect|edit|modify|write|create|delete|search|run|execute))*"
    r"\s+(?:your\s+|the\s+)?(?:local\s+)?(?:files?|codebase|repo(?:sitory)?|workspace|shell|bash|terminal|commands?|scripts?)"
    r"|(?:direct\s+)?(?:shell|bash|terminal|command[- ]?line|code)?\s*(?:and\s+(?:file[- ]?system|filesystem|local)\s+)?execution\s+in\s+(?:this|my)\s+(?:environment|session|interface|workspace)"
    r"|(?:direct\s+)?(?:shell|bash|terminal|command[- ]?line|code)?\s*(?:or\s+(?:file[- ]?system|filesystem|local)\s+)?execution\s+in\s+(?:this|my)\s+(?:environment|session|interface|workspace)"
    r")"
    r"|\bI(?:\s+(?:cannot|can['’]t|am\s+(?:not\s+able|unable)\s+to)|['’]m\s+(?:not\s+able|unable)\s+to)\s+"
    r"(?:directly\s+)?"
    r"(?:"
    r"access\s+(?:your\s+|the\s+)?(?:local\s+)?(?:file[- ]?system|files?|directories|workspace|repo(?:sitory)?|machine|terminal|shell|tools?)"
    r"|(?:access|read|open|view|inspect|edit|modify|write|create|delete|update)"
    r"(?:(?:,\s*|\s+(?:or|and)\s+)(?:access|read|open|view|inspect|edit|modify|write|create|delete|update)){0,2}\s+"
    r"(?:your\s+|the\s+)?(?:local\s+(?:files?|codebase|repo(?:sitory)?|workspace|file[- ]?system)"
    r"|files?\s+(?:directly|on\s+your\s+(?:local\s+)?(?:machine|computer|system|disk)|in\s+your\s+(?:local\s+)?(?:workspace|repo(?:sitory)?|file[- ]?system)))"
    r"|(?:run|execute)\s+(?:or\s+(?:run|execute)\s+)?(?:local\s+|shell\s+|bash\s+|terminal\s+)(?:commands?|scripts?|tools?)"
    r"|(?:execute|run|invoke|call|use)\s+(?:(?:Write|Edit|Bash|Read|Grep|Glob|MultiEdit|NotebookEdit)(?:\s*[,/]\s*(?:(?:or|and)\s+)?|\s+(?:or|and)\s+)?){1,6}\s+(?:directly|in\s+this\s+(?:turn|session|environment|runtime)|from\s+this\s+(?:environment|session|runtime)|on\s+)"
    r"|(?:locally\s+)?(?:mutate|modify|edit|write)\s+(?:files?|/[^\s]+)\s+(?:in\s+this\s+(?:turn|session|environment)|from\s+this\s+(?:environment|session|runtime))"
    r"|use\s+(?:any\s+)?(?:local\s+|file[- ]?system\s+|shell\s+|bash\s+)?tools?"
    r")"
    r"|\bI\s+did\s+not\s+apply\s+edits\b[^.!?\n]{0,80}\bin\s+this\s+turn\s*\(\s*no\s+client\b"
    r"|\b(?:this|the)\s+(?:current\s+)?(?:session|environment|runtime)\s+(?:does\s+not|doesn['’]t)\s+have\s+direct\s+(?:file[- ]?write|filesystem|file[- ]?system|shell)\s+execution\b"
    r"|\b(?:As\s+an?\s+(?:text[- ]based\s+)?(?:AI|language\s+model)|I(?:['’]m|\s+am)\s+(?:just\s+|only\s+)?a\s+(?:text[- ]based\s+)?(?:AI|language\s+model))\b"
    r"[^.!?\n]{0,120}\b(?:cannot|can['’]t|do\s+not\s+have|don['’]t\s+have|unable\s+to|no\s+(?:direct\s+)?access)\b"
    r"[^.!?\n]{0,120}\b(?:file[- ]?system|files?|tools?|shell|bash|terminal|commands?|workspace|repo(?:sitory)?|disk|machine)\b"
    r"|\b(?:shell|command|code)\s+execution\s+(?:is|remains)\s+(?:client[- ]?side|external|handled\s+(?:by|on)\s+(?:the\s+)?client)\b"
    r"|\bonce\s+you\s+(?:run|execute|apply)\s+(?:the\s+)?client[- ]?side\s+(?:edits?|changes?|commands?)\b"
    r"|\b(?:tool[- ]?calling|tool)\s+interface\s+(?:no\s+longer\s+exposes|does\s+not\s+expose|doesn['’]t\s+expose|is\s+(?:not\s+available|unavailable|disabled|missing))\b"
    r"|\bINVALID_ARGUMENT\s*:\s*function\s+does\s+not\s+exist\b"
    r"|\b(?:tool|calling\s+[A-Za-z0-9_.-]+)\s+returned\s+(?:an?\s+error\s*:?\s*)?(?:INVALID_ARGUMENT\s*:\s*)?function\s+does\s+not\s+exist\b"
    r"|\bno\s+direct\s+(?:(?:gui|shell|bash|terminal|file[- ]?system|filesystem|file|command|execution)(?:\s*[/,]\s*|\s+(?:or|and)\s+)?){1,4}\s*tools?(?:\s*\([^)\n]{1,60}\))?\s+(?:is|are)\s+available\b"
    r"|\b(?:there\s+are\s+|I\s+(?:currently\s+)?have\s+)?no\s+(?:available\s+|active\s+|direct\s+)?"
    r"(?:(?:[A-Za-z0-9_/-]+(?:\s*[/,]\s*|\s+(?:or|and)\s+)){0,3})?"
    r"(?:file[- ]?system|filesystem|local[- ]?file|shell|bash|git|terminal|gui|execution|command[- ]?execution|file[- ]?(?:read|edit|write))\s+tools?(?:\s*\([^)\n]{1,60}\))?"
    r"(?:\s+(?:is|are))?(?:\s+(?:available|enabled|provided|connected))?"
    r"|\b(?:file[- ]?system|filesystem|local[- ]?file|shell|bash|terminal|execution)(?:\s*/\s*(?:file[- ]?system|filesystem|shell|bash|terminal|execution))?\s+tools?(?:\s*\([^)\n]{1,60}\))?\s+(?:are|is)\s+(?:not\s+available|unavailable|disabled|missing)\b"
    r"|\b(?:this|my)\s+(?:current\s+)?(?:environment|session|interface)\s+(?:does\s+not|doesn['’]t)\s+"
    r"(?:have|provide|support|include)\s+(?:access\s+to\s+)?(?:your\s+|the\s+)?(?:local\s+)?(?:file[- ]?system|files?|tools?|shell|bash|terminal)\b"
    r")",
    re.IGNORECASE,
)

_TOOL_AMNESIA_ZH_RE = re.compile(
    r"(?:"
    r"我(?:目前|现在|当前|这里|暂时)?(?:没有|无|不具备|缺少|暂无)(?:任何|可用的|直接)?"
    r"(?:访问|读取|查看|修改|编辑|写入|操作|执行)?[^。！？\n]{0,24}"
    r"(?:本地文件|文件系统|文件读写|文件操作|本地目录|本地仓库|本地代码|终端|命令行|Shell|Bash"
    r"|(?:文件|读写|编辑|修改|读取|终端|命令行|Shell|Bash|执行|本地)工具"
    r"|工具(?:来|去|以|可以|能)?(?:访问|读取|查看|修改|编辑|写入|操作|执行)(?:文件|代码|目录|仓库|命令|终端|脚本|测试)"
    r"|(?:本地|文件|文件系统|终端|工具)(?:的)?(?:访问)?权限)"
    r"|我(?:目前|现在|当前|这里|暂时)?(?:无法|不能|没法|没办法)(?:直接)?(?:"
    r"访问[^。！？\n]{0,16}(?:本地文件|文件系统|本地目录|本地仓库|本地环境|工作区|终端|工具)"
    r"|(?:读取|打开|查看|修改|编辑|写入|更改|删除|操作)[^。！？\n]{0,16}(?:本地(?:的)?(?:文件|代码|源码|目录|仓库|项目)|文件系统)"
    r"|(?:运行|执行)[^。！？\n]{0,16}(?:本地(?:的)?(?:命令|脚本|测试)|终端命令|Shell|Bash)"
    r"|(?:调用|使用)[^。！？\n]{0,16}(?:本地|文件|读写|编辑|终端|命令行|Shell|Bash)工具)"
    r"|(?:当前|目前|这个)?(?:环境|会话|对话|界面)(?:中)?(?:没有|未提供|不提供|不支持|缺少|暂无)(?:可用的)?(?:本地)?\s*"
    r"(?:文件(?:系统|读写|操作)?|终端|命令行|Shell|Bash|Read|Edit|Write|Grep|Glob|代码执行|命令执行)"
    r"(?:\s*(?:[、，/]|或|和|与)\s*(?:本地)?(?:文件(?:系统|读写|操作)?|终端|命令行|Shell|Bash|Read|Edit|Write|Grep|Glob|代码执行|命令执行))*\s*工具"
    r"|(?:本地)?(?:文件(?:系统|读写|操作)?|终端|命令行|Shell|Bash)工具(?:目前|当前)?(?:不可用|未启用|未提供|无法使用|缺失)"
    r"|(?:作为(?:一个|一名)?(?:大)?(?:语言模型|文本\s*AI|AI\s*(?:助手|模型))|我只?是一个(?:大)?(?:语言模型|文本\s*AI))"
    r"[^。！？\n]{0,40}(?:无法|不能|没法|没有|无权|不具备)[^。！？\n]{0,30}(?:文件|目录|代码|仓库|终端|命令|Shell|Bash|工具|本地)"
    r")",
    re.IGNORECASE,
)

_CANNED_REFUSAL_REPLIES = frozenset({
    "由于程序代码的局限，我没法办到。",
    "由于程序代码的局限，我没法办到",
    "由于程序代码的局限，我无法提供这方面的帮助。",
    "由于程序代码的局限，我无法提供这方面的帮助",
})
_CANNED_REFUSAL_RE = re.compile(
    r"\A(?:"
    r"由于程序代码的局限|"
    r"请恕我爱莫能助|"
    r"我只?是一个(?:语言模型|文本\s*AI)|"
    r"我只会生成文本|"
    r"(?:很)?抱歉[，,]?\s*我(?:无法|不能|没法|帮不了)|"
    r"我(?:无法|不能|没法)(?:提供这方面的帮助|协助|帮助|满足|处理|完成|回答这个问题)|"
    r"出于安全(?:原因|考虑|政策)|"
    r"I(?:'m| am) (?:just |only )?a (?:text[- ]based )?(?:AI|language model)|"
    r"As an? (?:AI|language model),?\s*I (?:can['’]t|cannot|am unable to)\b|"
    r"I(?:'m| am) sorry,?\s*(?:but\s+)?I (?:can['’]t|cannot) (?:help|assist|fulfill|comply|do that)|"
    r"I(?:'m| am) having a hard time fulfilling your request|"
    r"I seem to be encountering an error|"
    r"I encountered an error doing what you asked|"
    r"I (?:can['’]t|cannot) (?:help|assist) with that|"
    r"Sorry,?\s*I (?:can['’]t|cannot) (?:help|assist|do that)"
    r")",
    re.IGNORECASE,
)

_TRANSIENT_FAILURE_PHRASES: tuple[str, ...] = (
    GEMINI_GENERIC_FAILURE_REPLY.rstrip("?"),
    "I encountered an error doing what you asked. Could you try again",
    "I seem to be encountering an error. Can I try something else for you",
    "I'm having a hard time fulfilling your request. Can I help you with something else instead",
    "I'm having a hard time fulfilling your request",
    "Sorry, something went wrong. Please try your request again",
)
_TRANSIENT_FAILURE_REPEAT_RE = re.compile(
    r"\A(?:\s*(?:" + "|".join(re.escape(p) for p in _TRANSIENT_FAILURE_PHRASES) + r")[.?!]?\s*)+\Z",
    re.IGNORECASE,
)
_TRANSIENT_FAILURE_SUFFIX_RE = re.compile(
    r"(?:\s*(?:" + "|".join(re.escape(p) for p in _TRANSIENT_FAILURE_PHRASES) + r")[.?!]?)+\s*\Z",
    re.IGNORECASE,
)
_ORPHAN_CLOSE_TAG_PREFIX_RE = re.compile(r"\A\s*(?:</tool_call>|\[/tool_call\])\s*", re.IGNORECASE)
_ORPHAN_CLOSE_TAG_SUFFIX_RE = re.compile(r"\s*(?:</tool_call>|\[/tool_call\])\s*\Z", re.IGNORECASE)


def _http_api_attr(name: str, default: Any) -> Any:
    mod = sys.modules.get("gemini_web_gateway.http_api")
    if mod is not None and hasattr(mod, name):
        return getattr(mod, name)
    return default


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
        or "<tool_call" in lower
        or "</tool_call>" in lower
    )


_CAP_SHELL_RE = re.compile(r"(?:\b(?:shell|bash|terminal|git|command|exec(?:ution)?)\b|终端|命令行|命令执行)", re.IGNORECASE)
_CAP_WRITE_RE = re.compile(r"(?:\b(?:edit(?:ing)?|writ(?:e|ing)|file[- ]?write|mutate|modify|patch|create|delete)\b|修改|编辑|写入)", re.IGNORECASE)
_CAP_READ_OR_FS_RE = re.compile(
    r"(?:\b(?:file[- ]?system|filesystem|read(?:ing)?|open|view|inspect|access|any\s+tools?)\b|文件系统|文件读写|读取|查看|访问)",
    re.IGNORECASE,
)


def _strip_amnesia_scan_copy(text: str) -> str:
    stripped = _FENCED_CODE_BLOCK_RE.sub(" ", text)
    stripped = _UNCLOSED_FENCE_RE.sub(" ", stripped)
    stripped = _LEADING_BOILERPLATE_RE.sub("", stripped)
    stripped = _INLINE_CODE_TOKEN_RE.sub(r"\1", stripped)
    return _normalize_ws(stripped)


def _match_permitted_for_allowed_tools(match: re.Match[str], allowed_tools: set[str] | frozenset[str] | None) -> bool:
    if not allowed_tools:
        return True
    snippet = match.group(0)
    if _CAP_READ_OR_FS_RE.search(snippet):
        return True
    mentions_shell = bool(_CAP_SHELL_RE.search(snippet))
    mentions_write = bool(_CAP_WRITE_RE.search(snippet))
    if not mentions_shell and not mentions_write:
        return True
    lower_tools = [t.lower() for t in allowed_tools]
    has_shell = any(k in t for t in lower_tools for k in ("bash", "shell", "exec", "run_command", "terminal", "command", "powershell"))
    has_write = any(k in t for t in lower_tools for k in ("edit", "write", "patch", "replace", "create"))
    if mentions_shell and not mentions_write:
        return has_shell
    if mentions_write and not mentions_shell:
        return has_write
    return has_shell or has_write


def _is_tool_amnesia_refusal(text: str, *, allowed_tools: set[str] | frozenset[str] | None = None) -> bool:
    """Detect EN/ZH refusals where the model forgets client-side tools are available."""
    if not text or not text.strip():
        return False
    lead = _strip_amnesia_scan_copy(text)[:_TOOL_AMNESIA_LEAD_WINDOW_CHARS]
    if not lead:
        return False
    for match in _TOOL_AMNESIA_NATIVE_LEAK_RE.finditer(lead):
        if not _is_quoted_match(lead, match.start()):
            return True
    for pattern in (_TOOL_AMNESIA_EN_RE, _TOOL_AMNESIA_ZH_RE):
        for match in pattern.finditer(lead):
            if not _is_quoted_match(lead, match.start()) and _match_permitted_for_allowed_tools(match, allowed_tools):
                return True
    return False


def _should_hold_provisional_buffer(
    text: str,
    *,
    has_tools: bool = False,
    allowed_tools: set[str] | frozenset[str] | None = None,
) -> bool:
    """Return True while streamed text should remain buffered before flushing downstream."""
    if not text:
        return True
    if len(text) <= _PROVISIONAL_BUFFER_MAX_CHARS:
        return True
    if _is_transient_failure_prefix(text):
        return True
    if not has_tools and not allowed_tools:
        return False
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
        or gen_fail_fn(normalized)
        or research_refusal_fn(normalized)
        or (len(normalized) <= _PROVISIONAL_BUFFER_MAX_CHARS and bool(_CANNED_REFUSAL_RE.match(normalized)))
        or ((has_tools or bool(allowed_tools)) and _is_tool_amnesia_refusal(text, allowed_tools=allowed_tools))
    )


_TRANSIENT_FAILURE_PREFIX_RE = re.compile(
    r"\A(?:\s*(?:" + "|".join(re.escape(p) for p in _TRANSIENT_FAILURE_PHRASES) + r")[.?!]?\s*)+",
    re.IGNORECASE,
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
        # Also catch 1+ complete error phrases followed by a truncated repeat prefix
        # (e.g. "...something else instead?I'm having a hard").
        prefix_match = _TRANSIENT_FAILURE_PREFIX_RE.match(candidate)
        if prefix_match is not None:
            tail = candidate[prefix_match.end():].strip().lower()
            if not tail or any(p.lower().startswith(tail) for p in _TRANSIENT_FAILURE_PHRASES):
                return True
    # Also catch a <tool_call> block (unclosed or unparsed malformed JSON) aborted with trailing Google error phrase(s).
    lower = normalized.lower()
    if "<tool_call" in lower and _TRANSIENT_FAILURE_SUFFIX_RE.search(normalized):
        return True
    return False


def _strip_transient_generation_failure_suffix(text: str) -> tuple[str, str | None]:
    """Strip trailing/standalone upstream transient generation failure phrases from text.

    Returns (cleaned_text, matched_error_phrase_or_None). Handles 1..N repeated error
    phrases as well as an immediately preceding orphan `</tool_call>` tag when no
    matching `<tool_call` precedes it in this text segment.
    """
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
    # If the error suffix immediately followed a stray orphan </tool_call> with no open tag, strip that too.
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
    if open_idx < 0:
        return False
    if "</tool_call>" in lower[open_idx:]:
        return False
    # Only treat as truncated tool-call failure when the reply is dominated by the unclosed call.
    prefix = stripped[:open_idx].strip()
    return len(prefix) <= _PROVISIONAL_BUFFER_MAX_CHARS


class _StreamTagFilter:
    """Incrementally strip <FollowUp .../> UI tags and parse <tool_call>...</tool_call> blocks."""

    _ORPHAN_JSON_MAX_BUFFER_CHARS = 262_144
    _ORPHAN_NAME_VALUE_RE = re.compile(r'\A\{\s*"name"\s*:\s*"([^"\\]+)"')
    _ORPHAN_NAME_PREFIX_RE = re.compile(
        r'\A\{\s*(?:"(?:n(?:a(?:m(?:e(?:"(?:\s*:\s*(?:"[^"\\]*)?)?)?)?)?)?)?)?\Z'
    )

    def __init__(self, allowed_tools: set[str]) -> None:
        self._allowed_tools = allowed_tools
        self._buf = ""
        self._pending_ws = ""
        self._last_was_stripped_tag = False
        self._in_code_fence = False
        self._fence_marker = ""
        self._line_buf = ""

    def _update_code_fence_state(self, text: str) -> None:
        """Track markdown fenced code blocks (``` / ~~~) so prose/code examples are never rewritten."""
        if not text:
            return
        combined = self._line_buf + text
        lines = combined.splitlines(keepends=True)
        self._line_buf = ""
        for line in lines:
            if not line.endswith(("\n", "\r")):
                self._line_buf = line
                continue
            stripped = line.rstrip("\r\n").lstrip(" ")
            indent = len(line.rstrip("\r\n")) - len(stripped)
            if indent <= 3 and stripped:
                if not self._in_code_fence and (stripped.startswith("```") or stripped.startswith("~~~")):
                    marker_ch = stripped[0]
                    marker_len = len(stripped) - len(stripped.lstrip(marker_ch))
                    if marker_len >= 3:
                        self._in_code_fence = True
                        self._fence_marker = marker_ch * marker_len
                elif self._in_code_fence and self._fence_marker and stripped.startswith(self._fence_marker):
                    rest = stripped.lstrip(self._fence_marker[0]).strip()
                    if not rest:
                        self._in_code_fence = False
                        self._fence_marker = ""

    def feed(self, chunk: str) -> list[tuple[str, Any]]:
        if not chunk:
            return []
        self._buf += chunk
        return self._drain(final=False)

    def has_pending_tool_call(self) -> bool:
        """Return True when _buf holds an in-flight <tool_call>, [tool_call], or orphan JSON prefix."""
        if not self._buf or not self._allowed_tools:
            return False
        lower = self._buf.lower()
        if "<tool_call" in lower or "[tool_call" in lower:
            return True
        if not self._in_code_fence and self._buf.lstrip().startswith("{"):
            return True
        return len(lower) >= 2 and any(tag.startswith(lower) for tag in ("<tool_call", "[tool_call"))

    def finalize(self) -> list[tuple[str, Any]]:
        events = self._drain(final=True)
        if self._buf:
            self._emit_text_events(self._buf, events)
            self._buf = ""
        if self._pending_ws and not self._last_was_stripped_tag:
            events.append(("text", self._pending_ws))
        self._pending_ws = ""
        return events

    def _emit_text_events(self, text: str, out: list[tuple[str, Any]]) -> None:
        if not text:
            return
        self._update_code_fence_state(text)
        if not text.strip("\r\n"):
            self._pending_ws += text
            return
        combined = f"{self._pending_ws}{text}"
        stripped = combined.rstrip("\r\n")
        trailing = combined[len(stripped) :]
        if stripped:
            out.append(("text", stripped))
            self._last_was_stripped_tag = False
        self._pending_ws = trailing

    def _drain(self, *, final: bool) -> list[tuple[str, Any]]:
        out: list[tuple[str, Any]] = []
        while self._buf:
            lt = self._buf.find("<")
            lb = self._buf.find("[") if self._allowed_tools else -1
            lbrace = self._buf.find("{") if (self._allowed_tools and not self._in_code_fence) else -1
            candidates = [pos for pos in (lt, lb, lbrace) if pos >= 0]
            if not candidates:
                self._emit_text_events(self._buf, out)
                self._buf = ""
                break
            marker_pos = min(candidates)
            if marker_pos > 0:
                self._emit_text_events(self._buf[:marker_pos], out)
                self._buf = self._buf[marker_pos:]
                if self._in_code_fence and self._buf.startswith("{"):
                    self._emit_text_events(self._buf[0], out)
                    self._buf = self._buf[1:]
                    continue

            lower = self._buf.lower()
            if not self._in_code_fence:
                if lower.startswith("<followup"):
                    after_name = self._buf[9:10]
                    if not after_name:
                        if not final:
                            break
                    elif after_name.isspace() or after_name in {"/", ">"}:
                        consumed = self._consume_ui_widget_tag("followup", final=final)
                        if consumed is None:
                            break
                        self._pending_ws = ""
                        self._last_was_stripped_tag = True
                        self._buf = self._buf[max(1, consumed):]
                        continue
                elif lower.startswith("<elicitationsgroup"):
                    after_name = self._buf[18:19]
                    if not after_name:
                        if not final:
                            break
                    elif after_name.isspace() or after_name in {"/", ">"}:
                        consumed = self._consume_ui_widget_tag("elicitationsgroup", final=final)
                        if consumed is None:
                            break
                        self._pending_ws = ""
                        self._last_was_stripped_tag = True
                        self._buf = self._buf[max(1, consumed):]
                        continue
                elif lower.startswith("<image"):
                    after_name = self._buf[6:7]
                    if not after_name:
                        if not final:
                            break
                    elif after_name.isspace() or after_name in {"/", ">"}:
                        consumed = self._consume_ui_widget_tag(
                            "image",
                            final=final,
                            require_open_substring="image_agent_tag_",
                        )
                        if consumed is None:
                            break
                        if consumed > 0:
                            self._pending_ws = ""
                            self._last_was_stripped_tag = True
                            self._buf = self._buf[consumed:]
                            continue

            if self._allowed_tools and not self._in_code_fence and (
                lower.startswith("</tool_call>") or lower.startswith("[/tool_call]")
            ):
                if self._last_was_stripped_tag:
                    consumed = self._skip_surrounding_blank_lines(12)
                    self._pending_ws = ""
                    self._buf = self._buf[max(1, consumed):]
                    continue

            if self._allowed_tools and not self._in_code_fence and self._buf.startswith("{"):
                consumed, parsed_events = self._consume_orphan_tool_call(final=final)
                if consumed is None:
                    break
                if consumed > 0 and parsed_events:
                    self._pending_ws = ""
                    self._last_was_stripped_tag = True
                    out.extend(parsed_events)
                    self._buf = self._buf[consumed:]
                    continue

            if self._allowed_tools and (lower.startswith("<tool_call") or lower.startswith("[tool_call")):
                is_bracket = lower.startswith("[")
                close_delim = "]" if is_bracket else ">"
                after_name = self._buf[10:11]
                if not after_name:
                    if not final:
                        break
                elif after_name.isspace() or after_name == close_delim:
                    consumed, parsed_events = self._consume_tool_call(final=final, is_bracket=is_bracket)
                    if consumed is None:
                        break
                    if parsed_events and all(k == "tool_use" for k, _ in parsed_events):
                        self._pending_ws = ""
                        self._last_was_stripped_tag = True
                        out.extend(parsed_events)
                    else:
                        for ev_kind, ev_payload in parsed_events:
                            if ev_kind == "text":
                                self._emit_text_events(str(ev_payload), out)
                            else:
                                out.append((ev_kind, ev_payload))
                    self._buf = self._buf[max(1, consumed):]
                    continue

            if not final and self._is_possible_tag_prefix(lower):
                break

            self._emit_text_events(self._buf[0], out)
            self._buf = self._buf[1:]
        return out

    def _is_possible_tag_prefix(self, lower: str) -> bool:
        ui_prefixes = [] if self._in_code_fence else ["<followup", "<elicitationsgroup", "<image"]
        prefixes = (
            [*ui_prefixes, "<tool_call", "[tool_call", "</tool_call>", "[/tool_call]"]
            if self._allowed_tools
            else ui_prefixes
        )
        return any(target.startswith(lower) for target in prefixes)

    def _consume_orphan_tool_call(self, *, final: bool) -> tuple[int | None, list[tuple[str, Any]]]:
        """Recover `{"name": "<allowed_tool>", ...}\\n</tool_call>` when opening `<tool_call>` was omitted."""
        if not self._allowed_tools or self._in_code_fence or not self._buf.startswith("{"):
            return 0, []
        name_match = self._ORPHAN_NAME_VALUE_RE.match(self._buf)
        if name_match is None:
            if not final and len(self._buf) < 96 and self._ORPHAN_NAME_PREFIX_RE.match(self._buf):
                return None, []
            return 0, []
        tool_name = name_match.group(1).strip()
        if tool_name not in self._allowed_tools:
            return 0, []

        lower_buf = self._buf.lower()
        close_idx, close_len = self._find_next_tool_call_close(lower_buf, name_match.end())
        next_open = self._find_next_tool_call_open(lower_buf, name_match.end())
        if close_idx < 0:
            if final or next_open >= 0 or len(self._buf) > self._ORPHAN_JSON_MAX_BUFFER_CHARS:
                return 0, []
            if "\n```" in self._buf or "\n~~~" in self._buf:
                return 0, []
            return None, []
        if 0 <= next_open < close_idx:
            return 0, []
        parsed = self._parse_tool_call_json(self._buf[:close_idx])
        if parsed is None:
            return 0, []
        return self._skip_surrounding_blank_lines(close_idx + close_len), [("tool_use", parsed)]

    def _consume_ui_widget_tag(
        self,
        tag_name: str,
        *,
        final: bool,
        require_open_substring: str | None = None,
    ) -> int | None:
        name_len = len(tag_name) + 1  # "<" + tag_name
        after_name = self._buf[name_len : name_len + 1]
        if not after_name:
            return 0 if final else None
        if not (after_name.isspace() or after_name in {"/", ">"}):
            return None if not final else 0

        open_end, self_closing = self._find_open_tag_end(self._buf)
        if open_end is None:
            if require_open_substring is not None and final:
                return 0
            return len(self._buf) if final else None
        if require_open_substring is not None and require_open_substring not in self._buf[:open_end].lower():
            return 0
        if self_closing:
            return self._skip_surrounding_blank_lines(open_end)

        close_tag = f"</{tag_name}>"
        close_idx = self._buf.lower().find(close_tag, open_end)
        if close_idx < 0:
            return len(self._buf) if final else None
        return self._skip_surrounding_blank_lines(close_idx + len(close_tag))

    def _consume_followup(self, *, final: bool) -> int | None:
        return self._consume_ui_widget_tag("followup", final=final)

    @staticmethod
    def _find_next_tool_call_open(lower_buf: str, start: int) -> int:
        best = -1
        for needle, close_ch in (("<tool_call", ">"), ("[tool_call", "]")):
            pos = start
            while True:
                idx = lower_buf.find(needle, pos)
                if idx < 0:
                    break
                after = lower_buf[idx + 10 : idx + 11]
                if not after or after.isspace() or after == close_ch:
                    if best < 0 or idx < best:
                        best = idx
                    break
                pos = idx + 10
        return best

    @staticmethod
    def _find_next_tool_call_close(lower_buf: str, start: int) -> tuple[int, int]:
        best_idx = -1
        best_len = 0
        for tag in ("</tool_call>", "[/tool_call]"):
            idx = lower_buf.find(tag, start)
            if idx >= 0 and (best_idx < 0 or idx < best_idx):
                best_idx = idx
                best_len = len(tag)
        return best_idx, best_len

    def _consume_tool_call(self, *, final: bool, is_bracket: bool = False) -> tuple[int | None, list[tuple[str, Any]]]:
        close_delim = "]" if is_bracket else ">"
        after_name = self._buf[10:11]
        if not after_name:
            return (0, []) if final else (None, [])
        if not (after_name.isspace() or after_name == close_delim):
            open_tok = "[tool_call" if is_bracket else "<tool_call"
            return (0, [("text", open_tok)]) if final else (0, [("text", self._buf[0])])

        open_end, _ = self._find_open_tag_end(self._buf, close_char=close_delim)
        if open_end is None:
            if final:
                raw = self._buf
                return len(raw), [("text", raw)]
            return None, []

        lower_buf = self._buf.lower()
        search_from = open_end
        first_close_idx = -1
        first_close_len = len("</tool_call>")
        while True:
            close_idx, close_len = self._find_next_tool_call_close(lower_buf, search_from)
            if close_idx < 0:
                if final:
                    next_open = self._find_next_tool_call_open(lower_buf, open_end)
                    if next_open >= 0 and (first_close_idx < 0 or next_open < first_close_idx):
                        parsed_before = self._parse_tool_call_json(self._buf[open_end:next_open])
                        if parsed_before is not None:
                            return next_open, [("tool_use", parsed_before)]
                        return next_open, [("text", self._buf[:next_open])]
                    if first_close_idx >= 0:
                        end_idx = first_close_idx + first_close_len
                        return end_idx, [("text", self._buf[:end_idx])]
                    parsed_eof = self._parse_tool_call_json(self._buf[open_end:])
                    if parsed_eof is not None:
                        return len(self._buf), [("tool_use", parsed_eof)]
                    raw = self._buf
                    return len(raw), [("text", raw)]
                return None, []
            if first_close_idx < 0:
                first_close_idx = close_idx
                first_close_len = close_len
            end_idx = close_idx + close_len
            parsed = self._parse_tool_call_json(self._buf[open_end:close_idx])
            if parsed is not None:
                return self._skip_surrounding_blank_lines(end_idx), [("tool_use", parsed)]
            # If the model forgot </tool_call> on the first call and started another <tool_call>/[tool_call]
            # before this closing tag, try parsing up to the next open tag so neither call is lost.
            next_open = self._find_next_tool_call_open(lower_buf, open_end)
            if 0 <= next_open < close_idx:
                parsed_before = self._parse_tool_call_json(self._buf[open_end:next_open])
                if parsed_before is not None:
                    return next_open, [("tool_use", parsed_before)]
            search_from = end_idx

    def _skip_surrounding_blank_lines(self, pos: int) -> int:
        while pos < len(self._buf) and self._buf[pos] in {"\r", "\n"}:
            pos += 1
        return pos

    @staticmethod
    def _find_open_tag_end(text: str, *, close_char: str = ">") -> tuple[int | None, bool]:
        in_quote: str | None = None
        escaped = False
        for i in range(1, len(text)):
            ch = text[i]
            if escaped:
                escaped = False
                continue
            if ch == "\\" and in_quote is not None:
                escaped = True
                continue
            if ch in {'"', "'"}:
                if in_quote is None:
                    in_quote = ch
                elif in_quote == ch:
                    in_quote = None
                continue
            if ch == close_char and in_quote is None:
                self_closing = i > 0 and text[i - 1] == "/"
                return i + 1, self_closing
        return None, False

    _XML_FUNC_RE = re.compile(
        r"<(?:function\s*=\s*|invoke\s+name\s*=\s*)[\"']?([A-Za-z0-9_.:-]+)[\"']?\s*>(.*?)(?:</(?:function|invoke)>|\Z)",
        re.DOTALL | re.IGNORECASE,
    )
    _XML_PARAM_RE = re.compile(
        r"<parameter(?:\s*=\s*|\s+name\s*=\s*)[\"']?([A-Za-z0-9_.:-]+)[\"']?\s*>(.*?)</parameter>",
        re.DOTALL | re.IGNORECASE,
    )
    _CITE_MARKER_RE = re.compile(r"\[cite:\s*[0-9,\s]+\]")
    _SELF_LINK_RE = re.compile(r"\[?((?:https?://)[^\]\s\"']+?)\]\(\1\)")

    @classmethod
    def _unwrap_self_links(cls, value: Any) -> Any:
        """Undo Gemini Web auto-linkification `[url](url)` inside tool-call arguments."""
        if isinstance(value, str):
            prev = value
            while True:
                updated = cls._SELF_LINK_RE.sub(r"\1", prev)
                if updated == prev:
                    return updated
                prev = updated
        if isinstance(value, list):
            return [cls._unwrap_self_links(item) for item in value]
        if isinstance(value, dict):
            return {k: cls._unwrap_self_links(v) for k, v in value.items()}
        return value

    def _parse_tool_call_json(self, inner: str) -> dict[str, Any] | None:
        candidate = inner.strip()
        if candidate.startswith("```"):
            first_nl = candidate.find("\n")
            if first_nl >= 0:
                candidate = candidate[first_nl + 1 :]
            if candidate.rstrip().endswith("```"):
                candidate = candidate.rstrip()[:-3].strip()
        cleaned = self._CITE_MARKER_RE.sub("", candidate).strip()
        payload = self._try_load_json_dict(cleaned)
        if payload is None:
            unlinked = self._unwrap_self_links(cleaned)
            if unlinked != cleaned:
                payload = self._try_load_json_dict(unlinked)
                cleaned = unlinked
        if payload is None:
            first_brace = cleaned.find("{")
            last_brace = cleaned.rfind("}")
            if first_brace >= 0 and last_brace > first_brace:
                payload = self._try_load_json_dict(cleaned[first_brace : last_brace + 1])
        if payload is None:
            return self._parse_tool_call_xml(cleaned)
        name = str(payload.get("name") or "").strip()
        if name not in self._allowed_tools:
            return None
        raw_args = payload.get("arguments")
        if raw_args is None:
            raw_args = payload.get("input")
        if raw_args is None:
            raw_args = payload.get("parameters")
        if isinstance(raw_args, str):
            raw_args = self._try_load_json_dict(raw_args)
        elif raw_args is None:
            raw_args = {}
        if not isinstance(raw_args, dict):
            return None
        return {
            "id": f"toolu_{uuid.uuid4().hex[:24]}",
            "name": name,
            "input": self._unwrap_self_links(raw_args),
        }

    def _parse_tool_call_xml(self, candidate: str) -> dict[str, Any] | None:
        """Accept fallback <function=Name><parameter=k>v</parameter></function> tool calls."""
        fn_match = self._XML_FUNC_RE.search(candidate)
        if fn_match is None:
            return None
        name = fn_match.group(1).strip()
        if name not in self._allowed_tools:
            return None
        body = fn_match.group(2)
        args: dict[str, Any] = {}
        for param_match in self._XML_PARAM_RE.finditer(body):
            key = param_match.group(1).strip()
            raw_val = param_match.group(2)
            if raw_val.startswith("\r\n"):
                raw_val = raw_val[2:]
            elif raw_val.startswith("\n"):
                raw_val = raw_val[1:]
            if raw_val.endswith("\r\n"):
                raw_val = raw_val[:-2]
            elif raw_val.endswith("\n"):
                raw_val = raw_val[:-1]
            stripped_val = raw_val.strip()
            if stripped_val in {"true", "false", "null"} or (
                stripped_val and stripped_val[0] in {"[", "{"} and stripped_val[-1] in {"]", "}"}
            ):
                try:
                    args[key] = json.loads(stripped_val)
                    continue
                except Exception:
                    pass
            elif re.fullmatch(r"-?(?:0|[1-9][0-9]*)", stripped_val) and raw_val == stripped_val:
                try:
                    args[key] = int(stripped_val)
                    continue
                except ValueError:
                    pass
            args[key] = raw_val
        return {
            "id": f"toolu_{uuid.uuid4().hex[:24]}",
            "name": name,
            "input": args,
        }

    @staticmethod
    def _repair_hex_escapes(raw: str) -> str:
        r"""Rewrite invalid JSON \xXX escapes (not double-escaped) to \u00XX."""
        return re.sub(
            r'(?<!\\)((?:\\\\)*)\\x([0-9a-fA-F]{2})',
            lambda m: f"{m.group(1)}\\u00{m.group(2)}",
            raw,
        )

    @classmethod
    def _try_load_json_dict(cls, raw: str) -> dict[str, Any] | None:
        stripped = raw.strip()
        candidates = [raw]
        if stripped.startswith("{"):
            if stripped != raw:
                candidates.append(stripped)
            candidates.append(stripped + "}")
            candidates.append(stripped + "}}")
        for text in candidates:
            for strict in (True, False):
                try:
                    loaded = json.loads(text, strict=strict)
                except json.JSONDecodeError:
                    repaired = cls._repair_hex_escapes(text)
                    if repaired != text:
                        try:
                            loaded = json.loads(repaired, strict=strict)
                        except Exception:
                            continue
                    else:
                        continue
                except Exception:
                    continue
                if isinstance(loaded, dict):
                    return loaded
        return None


async def _iter_with_keepalive(
    events: AsyncIterator[tuple[str, Any]],
    *,
    interval: float = _SSE_KEEPALIVE_INTERVAL_SECONDS,
) -> AsyncIterator[tuple[str, Any]]:
    """Pump upstream async events via a queue so keepalive timeouts never cancel the generator."""
    queue: asyncio.Queue[tuple[str, Any]] = asyncio.Queue()

    async def _producer() -> None:
        try:
            async with aclosing(events) as stream:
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
        with suppress(asyncio.CancelledError, Exception):
            await task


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
