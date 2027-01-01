"""Generic recursive Markdown degrader for leaked PascalCase Gemini UI widgets."""

from __future__ import annotations

from dataclasses import dataclass, field
import html
import re
from typing import TYPE_CHECKING

_ATTR_RE = re.compile(r"([A-Za-z_:][A-Za-z0-9_.:-]*)\s*=\s*(?:\"([^\"]*)\"|'([^']*)')")
_PASCAL_OPEN_RE = re.compile(r"<([A-Z][A-Za-z0-9]{2,31})(?=[\s/>]|$)")
_PASCAL_CHILD_OPEN_RE = re.compile(r"<([A-Z][A-Za-z0-9]{1,31})(?=[\s/>])")
_PASCAL_CLOSE_RE = re.compile(r"</([A-Z][A-Za-z0-9]{1,31})\s*>")
_PASCAL_PREFIX_RE = re.compile(r"^<[A-Z][A-Za-z0-9]{0,31}$")
_NESTED_PASCAL_TAG_RE = re.compile(r"<[A-Z][A-Za-z0-9]*[a-z][A-Za-z0-9]*[\s/>]")
_WIDGET_MAX_BUFFER_CHARS = 65_536

# Standard HTML/SVG/media and protocol tags that must never be hijacked by the generic widget degrader.
_EXCLUDED_WIDGET_TAGS_LOWER = frozenset(
    {
        "article", "aside", "audio", "blockquote", "body", "canvas",
        "code", "details", "div", "fieldset", "figcaption", "figure",
        "footer", "form", "head", "header", "html", "iframe",
        "image", "img", "input", "label", "legend", "link",
        "main", "meta", "nav", "pre", "script", "section",
        "select", "source", "span", "stop_after_tool_use", "style", "summary",
        "svg", "table", "tbody", "textarea", "thead", "thinking",
        "title", "tool_call", "video",
    }
)


@dataclass
class _WidgetNode:
    tag: str
    attrs: dict[str, str] = field(default_factory=dict)
    children: list[_WidgetNode | str] = field(default_factory=list)


def is_possible_pascal_widget_prefix(buf: str) -> bool:
    """Return True when buf is a line-start `<` or partial PascalCase widget tag name awaiting more chunks."""
    if not buf or not buf.startswith("<"):
        return False
    if buf == "<":
        return True
    if len(buf) > 33:
        return False
    return _PASCAL_PREFIX_RE.fullmatch(buf) is not None


def _is_pascal_widget_name(tag_name: str) -> bool:
    """Accept PascalCase ASCII widget names (3..32 chars, mixed case, not HTML/SVG/protocol)."""
    if not (3 <= len(tag_name) <= 32):
        return False
    if not (tag_name[0].isupper() and tag_name.isalnum() and tag_name.isascii()):
        return False
    if not any(ch.islower() for ch in tag_name):
        return False
    return tag_name.lower() not in _EXCLUDED_WIDGET_TAGS_LOWER


def _extract_attrs(raw_attrs: str) -> dict[str, str]:
    attrs: dict[str, str] = {}
    for match in _ATTR_RE.finditer(raw_attrs):
        key = match.group(1).lower()
        val = match.group(2) if match.group(2) is not None else (match.group(3) or "")
        attrs[key] = html.unescape(val).strip()
    return attrs


def _find_open_tag_end(text: str, start: int = 0) -> tuple[int | None, bool]:
    in_quote: str | None = None
    escaped = False
    for i in range(start + 1, len(text)):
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
        if ch == ">" and in_quote is None:
            self_closing = i > start and text[i - 1] == "/"
            return i + 1, self_closing
    return None, False


def _find_matching_close_tag(text: str, tag_name: str, start: int) -> tuple[int, int]:
    """Find matching </tag_name> with depth tracking for same-name nested tags. Returns (-1, -1) if absent."""
    token_re = re.compile(rf"<(/?){re.escape(tag_name)}(?=[\s/>])")
    depth = 1
    pos = start
    while True:
        match = token_re.search(text, pos)
        if match is None:
            return -1, -1
        is_close = bool(match.group(1))
        end_idx, self_closing = _find_open_tag_end(text, match.start())
        if end_idx is None:
            return -1, -1
        if is_close:
            depth -= 1
            if depth == 0:
                return match.start(), end_idx
        elif not self_closing:
            depth += 1
        pos = end_idx


def _parse_widget_children(text: str) -> list[_WidgetNode | str]:
    """Linear-time recursive-descent parser for PascalCase Gemini widget XML fragments."""
    children: list[_WidgetNode | str] = []
    pos = 0
    length = len(text)
    while pos < length:
        lt = text.find("<", pos)
        if lt < 0:
            children.append(text[pos:])
            break
        if lt > pos:
            children.append(text[pos:lt])

        close_match = _PASCAL_CLOSE_RE.match(text, lt)
        if close_match is not None:
            pos = close_match.end()
            continue

        open_match = _PASCAL_CHILD_OPEN_RE.match(text, lt)
        if open_match is not None:
            child_tag = open_match.group(1)
            open_end, self_closing = _find_open_tag_end(text, lt)
            if open_end is None:
                # Truncated opening tag at EOF: drop broken tag fragment.
                break
            raw_attrs = text[lt + 1 + len(child_tag) : open_end - (2 if self_closing else 1)]
            attrs = _extract_attrs(raw_attrs)
            if self_closing:
                children.append(_WidgetNode(tag=child_tag, attrs=attrs))
                pos = open_end
                continue
            close_start, close_end = _find_matching_close_tag(text, child_tag, open_end)
            if close_start >= 0:
                nested = _parse_widget_children(text[open_end:close_start])
                children.append(_WidgetNode(tag=child_tag, attrs=attrs, children=nested))
                pos = close_end
                continue
            # Unclosed child tag (truncated stream or omitted closing tag): stop before next sibling of same tag.
            sib_re = re.compile(rf"<{re.escape(child_tag)}(?=[\s/>])")
            sib_match = sib_re.search(text, open_end)
            inner_end = sib_match.start() if sib_match is not None else length
            nested = _parse_widget_children(text[open_end:inner_end])
            children.append(_WidgetNode(tag=child_tag, attrs=attrs, children=nested))
            pos = inner_end
            continue

        children.append("<")
        pos = lt + 1
    return children


def _clean_widget_text(raw: str) -> str:
    if not raw or not raw.strip():
        return ""
    unescaped = html.unescape(raw).replace("\r\n", "\n").replace("\r", "\n")
    lines = [line.strip() for line in unescaped.split("\n")]
    while lines and not lines[0]:
        lines.pop(0)
    while lines and not lines[-1]:
        lines.pop()
    collapsed: list[str] = []
    blank_run = 0
    for line in lines:
        if not line:
            blank_run += 1
            if blank_run <= 1:
                collapsed.append("")
        else:
            blank_run = 0
            collapsed.append(line)
    return "\n".join(collapsed)


def _indent_lines(text: str, prefix: str) -> str:
    return "\n".join(f"{prefix}{line}" if line else "" for line in text.split("\n"))


def _node_title(attrs: dict[str, str]) -> str:
    return attrs.get("title") or attrs.get("heading") or attrs.get("header") or ""


def _node_subtitle(attrs: dict[str, str]) -> str:
    return attrs.get("subtitle") or attrs.get("description") or ""


def _format_title_header(title: str, subtitle: str) -> str:
    if title and subtitle:
        return f"**{title}** — {subtitle}"
    if title:
        return f"**{title}**"
    return subtitle


def _render_titled_body(node: _WidgetNode, *, bullet_indent: str) -> list[str]:
    parts: list[str] = []
    prose_buf: list[str] = []

    def _flush_prose() -> None:
        if not prose_buf:
            return
        cleaned = _clean_widget_text("".join(prose_buf))
        prose_buf.clear()
        if cleaned:
            parts.append(_indent_lines(cleaned, bullet_indent))

    def _collect_bullets(items: list[_WidgetNode | str]) -> None:
        nonlocal prose_buf
        for child in items:
            if isinstance(child, str):
                prose_buf.append(child)
                continue
            _flush_prose()
            c_title = _node_title(child.attrs)
            c_sub = _node_subtitle(child.attrs)
            c_label = child.attrs.get("label") or ""
            c_placeholder = child.attrs.get("placeholder") or ""
            c_value = child.attrs.get("value") or ""
            c_child_nodes = [c for c in child.children if isinstance(c, _WidgetNode)]
            c_direct_text = _clean_widget_text("".join(c for c in child.children if isinstance(c, str)))

            if not c_child_nodes and c_placeholder and not c_title:
                parts.append(f"{bullet_indent}- _{c_placeholder}_")
            elif not c_child_nodes and not c_title and (c_label or c_value or c_direct_text):
                if c_label and c_direct_text and c_direct_text != c_label:
                    parts.append(f"{bullet_indent}- **{c_label}**: {c_direct_text}")
                else:
                    text = c_label or c_direct_text or c_value
                    if text:
                        parts.append(f"{bullet_indent}- {text}")
            elif c_title:
                header = _format_title_header(c_title, c_sub)
                sub_body = _render_titled_body(child, bullet_indent=bullet_indent + "  ")
                if sub_body:
                    parts.append(f"{bullet_indent}- {header}\n" + "\n".join(sub_body))
                else:
                    parts.append(f"{bullet_indent}- {header}")
            else:
                _collect_bullets(child.children)
        _flush_prose()

    _collect_bullets(node.children)
    return parts


def _render_container_children(children: list[_WidgetNode | str]) -> list[str]:
    blocks: list[str] = []
    prose_buf: list[str] = []
    step_num = 0

    def _flush_prose() -> None:
        if not prose_buf:
            return
        cleaned = _clean_widget_text("".join(prose_buf))
        prose_buf.clear()
        if cleaned:
            blocks.append(cleaned)

    for child in children:
        if isinstance(child, str):
            prose_buf.append(child)
            continue
        _flush_prose()
        c_title = _node_title(child.attrs)
        c_sub = _node_subtitle(child.attrs)
        c_label = child.attrs.get("label") or ""
        c_placeholder = child.attrs.get("placeholder") or ""
        c_value = child.attrs.get("value") or ""
        c_child_nodes = [c for c in child.children if isinstance(c, _WidgetNode)]
        c_direct_text = _clean_widget_text("".join(c for c in child.children if isinstance(c, str)))

        if c_title:
            step_num += 1
            header = f"{step_num}. {_format_title_header(c_title, c_sub)}"
            body_lines = _render_titled_body(child, bullet_indent="   ")
            blocks.append(header + ("\n" + "\n".join(body_lines) if body_lines else ""))
        elif not c_child_nodes and c_placeholder:
            blocks.append(f"- _{c_placeholder}_")
        elif not c_child_nodes and (c_label or c_value or c_direct_text):
            if c_label and c_direct_text and c_direct_text != c_label:
                blocks.append(f"- **{c_label}**: {c_direct_text}")
            else:
                text = c_label or c_direct_text or c_value
                if text:
                    blocks.append(f"- {text}")
        else:
            nested_blocks = _render_container_children(child.children)
            if nested_blocks:
                blocks.extend(nested_blocks)
    _flush_prose()
    return blocks


def render_widget_markdown(tag_name: str, attrs: dict[str, str], inner: str) -> str:
    """Recursively degrade a PascalCase Gemini UI widget node into clean Markdown."""
    children = _parse_widget_children(inner) if inner else []
    root = _WidgetNode(tag=tag_name, attrs=attrs, children=children)
    title = _node_title(root.attrs)
    subtitle = _node_subtitle(root.attrs)
    label = root.attrs.get("label") or ""
    placeholder = root.attrs.get("placeholder") or ""
    value = root.attrs.get("value") or ""
    child_nodes = [c for c in root.children if isinstance(c, _WidgetNode)]
    direct_text = _clean_widget_text("".join(c for c in root.children if isinstance(c, str)))

    if title:
        header = _format_title_header(title, subtitle)
        if any(_node_title(c.attrs) for c in child_nodes):
            nested = _render_container_children(root.children)
            return "\n\n".join([f"### {header}", *nested]) if nested else header
        body_lines = _render_titled_body(root, bullet_indent="")
        return "\n".join([header, *body_lines]) if body_lines else header

    if not child_nodes:
        if placeholder:
            return f"- _{placeholder}_"
        if label and direct_text and direct_text != label:
            return f"- **{label}**: {direct_text}"
        if label or value:
            return f"- {label or value}"
        return direct_text

    return "\n\n".join(_render_container_children(root.children))


class _StreamWidgetConsumerMixin:
    """Line-start PascalCase Gemini UI widget consumer mixed into _StreamTagFilter."""

    if TYPE_CHECKING:
        _buf: str
        _in_code_fence: bool

        def _skip_surrounding_blank_lines(self, pos: int) -> int: ...

    def _consume_pascal_widget(self, *, final: bool) -> tuple[int | None, str]:
        """Consume a line-start PascalCase Gemini UI widget and degrade it to Markdown.

        Returns:
            (None, "") when buffering an incomplete widget across stream chunks.
            (0, "") when _buf does not qualify as a Gemini UI widget (preserve verbatim).
            (consumed > 0, rendered_md) when consumed (rendered_md == "" means strip cleanly).
        """
        if not self._buf.startswith("<"):
            return 0, ""
        open_match = _PASCAL_OPEN_RE.match(self._buf)
        if open_match is None:
            return 0, ""
        tag_name = open_match.group(1)
        if not _is_pascal_widget_name(tag_name):
            return 0, ""

        after_pos = 1 + len(tag_name)
        after_name = self._buf[after_pos : after_pos + 1]
        if not after_name:
            return (0, "") if final else (None, "")
        if not (after_name.isspace() or after_name in {"/", ">"}):
            return 0, ""

        open_end, self_closing = _find_open_tag_end(self._buf, 0)
        if open_end is None:
            if not final and len(self._buf) < 4096:
                return None, ""
            return 0, ""

        raw_attrs = self._buf[after_pos : open_end - (2 if self_closing else 1)]
        open_attrs = _extract_attrs(raw_attrs)

        if self_closing:
            if not open_attrs and tag_name.lower() != "questionnaire":
                return 0, ""
            rendered = render_widget_markdown(tag_name, open_attrs, "")
            return self._skip_surrounding_blank_lines(open_end), rendered

        close_start, close_end = _find_matching_close_tag(self._buf, tag_name, open_end)
        if close_start >= 0:
            inner = self._buf[open_end:close_start]
            has_child = _NESTED_PASCAL_TAG_RE.search(inner) is not None
            if not open_attrs and not has_child and tag_name.lower() != "questionnaire":
                return 0, ""
            rendered = render_widget_markdown(tag_name, open_attrs, inner)
            return self._skip_surrounding_blank_lines(close_end), rendered

        after_open = self._buf[open_end:]
        has_nested_child = _NESTED_PASCAL_TAG_RE.search(after_open) is not None
        if not final:
            if len(self._buf) > _WIDGET_MAX_BUFFER_CHARS:
                return 0, ""
            # Release non-widget prose like `<Notice> hello\n\nNext` immediately instead of stalling.
            if not open_attrs and not has_nested_child and ("\n\n" in after_open or len(after_open) > 512):
                return 0, ""
            return None, ""

        # Truncated at final=True: only degrade when opening tag was followed by a nested PascalCase child.
        if has_nested_child and ("\n" in after_open or after_open.lstrip(" \t").startswith("<")):
            rendered = render_widget_markdown(tag_name, open_attrs, after_open)
            return len(self._buf), rendered
        return 0, ""
