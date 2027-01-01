"""Tests for rendering leaked Gemini <Questionnaire> UI widgets to clean Markdown."""

from __future__ import annotations

from gemini_web_gateway.stream_filter import _StreamTagFilter


def _collect_text(flt: _StreamTagFilter, chunks: list[str]) -> str:
    events: list[tuple[str, object]] = []
    for chunk in chunks:
        emitted = flt.feed(chunk)
        assert isinstance(emitted, list)
        events.extend(emitted)
    events.extend(flt.finalize())
    assert all(kind == "text" for kind, _ in events)
    return "".join(str(payload) for _, payload in events)


def test_questionnaire_multi_step_renders_markdown_with_surrounding_paragraphs() -> None:
    flt = _StreamTagFilter({"Read"})
    raw = (
        "在开始实现前，请先确认以下偏好：\n\n"
        "<Questionnaire>\n"
        '  <FormStep title="选择部署架构">\n'
        "    <ChipGroup>\n"
        '      <ChipOption label="单体服务" value="monolith"/>\n'
        '      <ChipOption label="微服务" value="microservices"/>\n'
        "    </ChipGroup>\n"
        "  </FormStep>\n"
        '  <FormStep title="选择缓存与存储">\n'
        '    <ListOption label="PostgreSQL + 本地缓存"/>\n'
        '    <Option value="redis">Redis 集群</Option>\n'
        '    <Option value="sqlite"/>\n'
        '    <CustomInput placeholder="其他存储需求"/>\n'
        "  </FormStep>\n"
        "</Questionnaire>\n\n"
        "选好后我再给出方案。"
    )
    visible = _collect_text(flt, [raw])

    expected = (
        "在开始实现前，请先确认以下偏好：\n\n"
        "1. **选择部署架构**\n"
        "   - 单体服务\n"
        "   - 微服务\n\n"
        "2. **选择缓存与存储**\n"
        "   - PostgreSQL + 本地缓存\n"
        "   - Redis 集群\n"
        "   - sqlite\n"
        "   - _其他存储需求_\n\n"
        "选好后我再给出方案。"
    )
    assert visible == expected
    for raw_tag in ("<Questionnaire", "</Questionnaire", "<FormStep", "<ChipGroup", "<ChipOption", "<ListOption", "<Option", "<CustomInput"):
        assert raw_tag not in visible


def test_questionnaire_without_blank_lines_still_inserts_paragraph_breaks() -> None:
    flt = _StreamTagFilter(set())
    raw = (
        "请先选择：\n"
        '<Questionnaire><FormStep title="偏好"><Option value="redis">Redis</Option></FormStep></Questionnaire>'
        "选好后我再给出方案。"
    )
    visible = _collect_text(flt, [raw])
    assert visible == "请先选择：\n\n1. **偏好**\n   - Redis\n\n选好后我再给出方案。"


def test_questionnaire_streaming_chunk_splits_and_html_unescape() -> None:
    flt = _StreamTagFilter({"Bash"})
    chunks = [
        "请确认需求：\n\n<Quest",
        'ionnaire><FormStep title="A &amp; B &lt;部署&gt;">',
        '<ChipGroup><ChipOption label="Dev &amp; QA"/>',
        '<Option value="prod">Prod &quot;Primary&quot;</Option>',
        '<CustomInput placeholder="备注 &amp; 约束"/></ChipGroup>',
        "</FormStep></Quest",
        "ionnaire>",
        "\n\n",
        "选好后我再给出方案。",
    ]
    visible = _collect_text(flt, chunks)
    assert visible == (
        "请确认需求：\n\n"
        "1. **A & B <部署>**\n"
        "   - Dev & QA\n"
        '   - Prod "Primary"\n'
        "   - _备注 & 约束_\n\n"
        "选好后我再给出方案。"
    )
    assert "<Questionnaire" not in visible
    assert "</Questionnaire" not in visible


def test_questionnaire_self_closing_and_title_only_form_step() -> None:
    # Attributed self-closing empty widget is stripped cleanly by structural rule.
    flt_empty = _StreamTagFilter(set())
    empty_visible = _collect_text(flt_empty, ['前文。\n\n<ActionWidget id="empty"/>\n\n后文。'])
    assert "<ActionWidget" not in empty_visible
    assert "前文。" in empty_visible
    assert "后文。" in empty_visible

    # Bare unattributed <Questionnaire/> is NOT special-cased by tag name.
    flt_bare = _StreamTagFilter(set())
    bare_raw = "前文。\n\n<Questionnaire/>\n\n后文。"
    assert _collect_text(flt_bare, [bare_raw]) == bare_raw

    flt_title_only = _StreamTagFilter(set())
    title_only_raw = '<Questionnaire><FormStep title="仅标题"/></Questionnaire>'
    assert _collect_text(flt_title_only, [title_only_raw]) == "1. **仅标题**"


def test_questionnaire_inside_markdown_code_fence_preserved_verbatim() -> None:
    raw = (
        "示例 XML：\n\n"
        "```xml\n"
        "<Questionnaire>\n"
        '  <FormStep title="保留原文">\n'
        '    <ChipOption label="不渲染"/>\n'
        "  </FormStep>\n"
        "</Questionnaire>\n"
        "```\n"
    )
    for tools in (set(), {"Read"}):
        flt = _StreamTagFilter(tools)
        # Stream in small chunks to verify fence tracking across boundaries.
        chunks = [raw[i : i + 9] for i in range(0, len(raw), 9)]
        visible = _collect_text(flt, chunks)
        assert visible == raw


def test_questionnaire_truncated_unclosed_renders_cleanly_at_finalize() -> None:
    flt = _StreamTagFilter(set())
    raw = '<Questionnaire><FormStep title="未闭合"><ChipOption label="选项一"/>'
    # Before finalize(), incomplete <Questionnaire> is buffered rather than leaked raw.
    assert flt.feed(raw) == []
    final_events = flt.finalize()
    visible = "".join(str(payload) for kind, payload in final_events if kind == "text")
    assert visible == "1. **未闭合**\n   - 选项一"
    assert "<Questionnaire" not in visible
    assert "<FormStep" not in visible


def test_questionnaire_followed_by_fenced_questionnaire_preserves_fence() -> None:
    flt = _StreamTagFilter({"Read"})
    raw = (
        '<Questionnaire><FormStep title="真实问题"><ChipOption label="是"/></FormStep></Questionnaire>\n\n'
        "```xml\n"
        '<Questionnaire><FormStep title="示例"><ChipOption label="原样保留"/></FormStep></Questionnaire>\n'
        "```\n"
    )
    visible = _collect_text(flt, [raw])
    assert visible == (
        "1. **真实问题**\n"
        "   - 是\n\n"
        "```xml\n"
        '<Questionnaire><FormStep title="示例"><ChipOption label="原样保留"/></FormStep></Questionnaire>\n'
        "```\n"
    )
