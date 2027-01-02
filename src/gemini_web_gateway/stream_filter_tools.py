"""Tool-call extraction, JSON repair, and fallback XML parsing for stream filtering."""

from __future__ import annotations

import json
import re
from typing import Any
import uuid

_HEX_ESCAPE_RE = re.compile(r"(?<!\\)((?:\\\\)*)\\x([0-9a-fA-F]{2})")
_INT_TOKEN_RE = re.compile(r"-?(?:0|[1-9][0-9]*)")
_XML_FUNC_RE = re.compile(
    r"<(?:function\s*=\s*|invoke\s+name\s*=\s*)[\"']?([A-Za-z0-9_.:-]+)[\"']?\s*>(.*?)(?:</(?:function|invoke)>|\Z)",
    re.DOTALL | re.IGNORECASE,
)
_XML_PARAM_RE = re.compile(
    r"<parameter(?:\s*=\s*|\s+name\s*=\s*)[\"']?([A-Za-z0-9_.:-]+)[\"']?\s*>(.*?)</parameter>",
    re.DOTALL | re.IGNORECASE,
)
_CITE_MARKER_RE = re.compile(r"\[cite:\s*[0-9,\s]+\]")
_SELF_LINK_RE = re.compile(r"(?:https?(?::/?/?)?(?=\[https?://))?\[?((?:https?://)[^\]\s\"']+?)\]\(\1\)")
_URL_LABEL_LINK_RE = re.compile(
    r"(?:https?(?::/?/?)?(?=\[https?://))?\[?((?:https?://)[^\]\s\"']+?)\]\(((?:https?://)[^\)\s\"']+?)\)"
)
_VALID_SIMPLE_JSON_ESCAPES = frozenset({'"', "\\", "/", "b", "f", "n", "r", "t"})
_HEX_DIGITS = frozenset("0123456789abcdefABCDEF")


class _ToolCallParserMixin:
    """Mixin providing tool-call JSON/XML parsing and escape-repair helpers."""

    _allowed_tools: set[str]
    _HEX_ESCAPE_RE = _HEX_ESCAPE_RE
    _INT_TOKEN_RE = _INT_TOKEN_RE
    _XML_FUNC_RE = _XML_FUNC_RE
    _XML_PARAM_RE = _XML_PARAM_RE
    _CITE_MARKER_RE = _CITE_MARKER_RE
    _SELF_LINK_RE = _SELF_LINK_RE
    _URL_LABEL_LINK_RE = _URL_LABEL_LINK_RE

    @classmethod
    def _unwrap_link_match(cls, text: str, match: re.Match[str], url_group: int) -> str:
        raw = match.group(0)
        has_own_open_bracket = match.start(1) > match.start(0) and text[match.start(1) - 1] == "["
        if not has_own_open_bracket:
            prefix = text[: match.start()]
            if prefix.rfind("[") > prefix.rfind("]"):
                return raw
        return match.group(url_group)

    @classmethod
    def _unwrap_self_links(cls, value: Any) -> Any:
        """Undo Gemini Web auto-linkification `[https://...](https://...)` inside tool-call arguments."""
        if isinstance(value, str):
            prev = value
            while True:
                current_prev = prev

                def _replace_self(match: re.Match[str], text: str = current_prev) -> str:
                    return cls._unwrap_link_match(text, match, 1)

                updated = cls._SELF_LINK_RE.sub(_replace_self, prev)

                def _replace_labeled(match: re.Match[str], text: str = updated) -> str:
                    return cls._unwrap_link_match(text, match, 2)

                updated = cls._URL_LABEL_LINK_RE.sub(_replace_labeled, updated)
                if updated == prev:
                    return updated
                prev = updated
        if isinstance(value, list):
            return [cls._unwrap_self_links(item) for item in value]
        if isinstance(value, dict):
            return {k: cls._unwrap_self_links(v) for k, v in value.items()}
        return value

    def _build_tool_use_from_dict(self, payload: dict[str, Any]) -> dict[str, Any] | None:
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

    def _has_closed_malformed_tool_call_batch(self, text: str) -> bool:
        """Detect wholly tool-style multi-block responses containing a malformed closed tool call."""
        if not text or not self._allowed_tools:
            return False
        stripped = text.strip()
        if not stripped:
            return False
        if stripped.startswith("```") or stripped.startswith("~~~"):
            return False
        lower = stripped.lower()
        if not ("<tool_call" in lower or "[tool_call" in lower):
            return False
        # Plain-text prose mentioning <tool_call> without closed blocks should not fail.
        tag_re = re.compile(r"(?:<tool_call(?:\s[^>]*)?>|[\[\s]*\[tool_call(?:\s[^\]]*)?\])(.*?)(?:</tool_call>|\[/tool_call\])", re.DOTALL | re.IGNORECASE)
        matches = list(tag_re.finditer(stripped))
        if len(matches) < 2:
            return False
        # Ensure the response is wholly tool-style (only whitespace/close tags outside matched blocks).
        residual = tag_re.sub("", stripped).strip()
        residual_lower = residual.lower()
        residual_clean = residual_lower.replace("</tool_call>", "").replace("[/tool_call]", "").replace("<stop_after_tool_use>", "").strip()
        if residual_clean:
            return False
        # Ignore if any match looks like a quoted string example.
        for m in matches:
            prefix = stripped[: m.start()].rstrip()
            if prefix.endswith(('"', "'")):
                return False
            inner = m.group(1)
            if not self._parse_tool_calls(inner):
                return True
        return False

    def _clean_tool_call_inner(self, inner: str) -> str:
        candidate = inner.strip()
        if candidate.startswith("```"):
            first_nl = candidate.find("\n")
            if first_nl >= 0:
                candidate = candidate[first_nl + 1 :]
            if candidate.rstrip().endswith("```"):
                candidate = candidate.rstrip()[:-3].strip()
        return self._CITE_MARKER_RE.sub("", candidate).strip()

    def _parse_tool_calls(self, inner: str) -> list[dict[str, Any]]:
        """Parse 1..N tool calls from `<tool_call>...</tool_call>` (single object, JSON array, or NDJSON)."""
        single = self._parse_tool_call_json(inner)
        if single is not None:
            return [single]

        cleaned = self._clean_tool_call_inner(inner)
        if not cleaned:
            return []
        candidates = [cleaned]
        unlinked = self._unwrap_self_links(cleaned)
        if unlinked != cleaned:
            candidates.append(unlinked)
        repaired_cleaned = self._repair_invalid_json_escapes(cleaned)
        if repaired_cleaned not in candidates:
            candidates.append(repaired_cleaned)
        if unlinked != cleaned:
            repaired_unlinked = self._repair_invalid_json_escapes(unlinked)
            if repaired_unlinked not in candidates:
                candidates.append(repaired_unlinked)

        for text in candidates:
            # 1. JSON array of tool calls: [{"name": ...}, {"name": ...}]
            if text.startswith("["):
                for strict in (True, False):
                    try:
                        loaded = json.loads(text, strict=strict)
                    except Exception:
                        continue
                    if isinstance(loaded, list):
                        built = [
                            item
                            for entry in loaded
                            if isinstance(entry, dict) and (item := self._build_tool_use_from_dict(entry)) is not None
                        ]
                        if built:
                            return built

            # 2. Multi-object NDJSON / concatenated objects inside one <tool_call>...</tool_call>
            first_brace = text.find("{")
            if first_brace < 0:
                continue
            for strict in (True, False):
                decoder = json.JSONDecoder(strict=strict)
                pos = first_brace
                n = len(text)
                calls: list[Any] = []
                parsed_all = True
                while pos < n:
                    while pos < n and text[pos] in " \t\r\n,;":
                        pos += 1
                    if pos >= n:
                        break
                    if text[pos] != "{":
                        parsed_all = False
                        break
                    try:
                        obj, next_pos = decoder.raw_decode(text, pos)
                    except json.JSONDecodeError:
                        parsed_all = False
                        break
                    if not isinstance(obj, dict):
                        parsed_all = False
                        break
                    built = self._build_tool_use_from_dict(obj)  # type: ignore[assignment,no-redef]
                    if built is None:
                        parsed_all = False
                        break
                    calls.append(built)
                    pos = next_pos
                if calls and parsed_all:
                    return calls
        return []

    def _parse_tool_call_json(self, inner: str) -> dict[str, Any] | None:
        cleaned = self._clean_tool_call_inner(inner)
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
        return self._build_tool_use_from_dict(payload)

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
            elif self._INT_TOKEN_RE.fullmatch(stripped_val) and raw_val == stripped_val:
                try:
                    args[key] = int(stripped_val)
                    continue
                except ValueError:
                    pass
            args[key] = raw_val
        return {
            "id": f"toolu_{uuid.uuid4().hex[:24]}",
            "name": name,
            "input": self._unwrap_self_links(args),
        }

    @classmethod
    def _repair_hex_escapes(cls, raw: str) -> str:
        r"""Rewrite invalid JSON \xXX escapes (not double-escaped) to \u00XX."""
        return cls._HEX_ESCAPE_RE.sub(
            lambda m: f"{m.group(1)}\\u00{m.group(2)}",
            raw,
        )

    @classmethod
    def _repair_invalid_json_escapes(cls, raw: str) -> str:
        r"""Repair invalid JSON escapes inside string literals while preserving valid escapes."""
        text = cls._repair_hex_escapes(raw)
        out: list[str] = []
        in_str = False
        i = 0
        n = len(text)
        while i < n:
            ch = text[i]
            if not in_str:
                out.append(ch)
                if ch == '"':
                    in_str = True
                i += 1
                continue
            if ch == '"':
                out.append(ch)
                in_str = False
                i += 1
                continue
            if ch != "\\":
                out.append(ch)
                i += 1
                continue
            if i + 1 >= n:
                out.append("\\\\")
                i += 1
                continue
            nxt = text[i + 1]
            if nxt in _VALID_SIMPLE_JSON_ESCAPES:
                out.append("\\")
                out.append(nxt)
                i += 2
                continue
            if nxt == "u" and i + 5 < n and all(text[k] in _HEX_DIGITS for k in range(i + 2, i + 6)):
                out.append(text[i : i + 6])
                i += 6
                continue
            out.append("\\\\")
            out.append(nxt)
            i += 2
        return "".join(out)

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
                    repaired = cls._repair_invalid_json_escapes(text)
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
