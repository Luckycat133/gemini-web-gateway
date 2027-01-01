"""Tests for the general recursive PascalCase Gemini UI-widget Markdown degrader."""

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


def test_real_dsh_steps_widget_renders_numbered_markdown_with_links_and_verification() -> None:
    flt = _StreamTagFilter({"Bash", "Read"})
    raw = (
        "请按以下步骤完成排查：\n\n"
        "<Steps>\n"
        '  <Step subtitle="Google 账号设置" title="开启 Gemini Apps Activity">\n'
        "    打开 [Google 账号活动页](https://myactivity.google.com/product/gemini) 并确认保存记录已开启。\n\n"
        "    *Verification:* 刷新页面后状态显示为“已开启”。\n"
        "  </Step>\n"
        '  <Step subtitle="本地终端" title="刷新登录态 & 重试">\n'
        "    运行 `gemini-web auth refresh` 并检查输出。\n"
        "  </Step>\n"
        "</Steps>\n\n"
        "完成后告诉我结果。"
    )
    chunks = [raw[i : i + 11] for i in range(0, len(raw), 11)]
    visible = _collect_text(flt, chunks)

    expected = (
        "请按以下步骤完成排查：\n\n"
        "1. **开启 Gemini Apps Activity** — Google 账号设置\n"
        "   打开 [Google 账号活动页](https://myactivity.google.com/product/gemini) 并确认保存记录已开启。\n"
        "\n"
        "   *Verification:* 刷新页面后状态显示为“已开启”。\n\n"
        "2. **刷新登录态 & 重试** — 本地终端\n"
        "   运行 `gemini-web auth refresh` 并检查输出。\n\n"
        "完成后告诉我结果。"
    )
    assert visible == expected
    assert "<Steps" not in visible
    assert "</Steps" not in visible
    assert "<Step" not in visible
    assert "</Step" not in visible


def test_unseen_future_pascal_widgets_degrade_cleanly_without_hardcoding() -> None:
    flt = _StreamTagFilter({"Bash"})
    checklist_raw = (
        "发布前检查项：\n\n"
        "<ActionChecklist>\n"
        '  <ChecklistItem title="检查依赖" status="pending">运行 `uv sync`</ChecklistItem>\n'
        '  <ChecklistItem title="运行测试" status="pending">运行 `pytest -q`</ChecklistItem>\n'
        "</ActionChecklist>\n\n"
        "全部通过后即可打标。"
    )
    visible = _collect_text(flt, [checklist_raw])
    assert visible == (
        "发布前检查项：\n\n"
        "1. **检查依赖**\n"
        "   运行 `uv sync`\n\n"
        "2. **运行测试**\n"
        "   运行 `pytest -q`\n\n"
        "全部通过后即可打标。"
    )
    assert "<ActionChecklist" not in visible
    assert "<ChecklistItem" not in visible

    # Titled root card with child options + self-closing attributed card + empty widget
    card_flt = _StreamTagFilter(set())
    card_raw = (
        '<ComparisonCard title="方案对比" subtitle="性能与稳定性">\n'
        '  <Option label="方案 A">吞吐量更高</Option>\n'
        '  <Option label="方案 B">内存更稳</Option>\n'
        "</ComparisonCard>\n\n"
        '<ActionCard title="升级提示" subtitle="新版本可用"/>\n\n'
        '<TelemetryWidget id="empty"/>\n'
    )
    card_visible = _collect_text(card_flt, [card_raw])
    assert card_visible == (
        "**方案对比** — 性能与稳定性\n"
        "- **方案 A**: 吞吐量更高\n"
        "- **方案 B**: 内存更稳\n\n"
        "**升级提示** — 新版本可用"
    )
    for tag in ("<ComparisonCard", "<Option", "<ActionCard", "<TelemetryWidget"):
        assert tag not in card_visible


def test_negative_inline_generics_keys_html_unclosed_prose_and_code_fences_preserved() -> None:
    samples = [
        "Type signatures: Array<String>, List<MyModel>, Map<Key, Value>.",
        "请按 <Enter> 继续执行下一步。",
        "Expression check: a <B> c stays untouched.",
        "<Notice> text without close",
        "<Notice> text without close\n\nSecond paragraph remains intact.",
        "<TODO> finish docs before release",
        "<details><summary>Hi</summary>Body</details>",
        '<Image src="https://example.com/diagram.png"/>',
        "```xml\n<Steps>\n  <Step title=\"保留原文\">示例</Step>\n</Steps>\n```\n",
        "```xml\n<Questionnaire>\n  <FormStep title=\"保留\"><ChipOption label=\"A\"/></FormStep>\n</Questionnaire>\n```\n",
    ]
    for tools in (set(), {"Read", "Bash"}):
        for raw in samples:
            flt = _StreamTagFilter(tools)
            chunks = [raw[i : i + 7] for i in range(0, len(raw), 7)]
            visible = _collect_text(flt, chunks)
            assert visible == raw, f"Mismatch for tools={tools!r} raw={raw!r}: got {visible!r}"


def test_streaming_mid_tag_splits_and_truncated_finalize_for_generic_widgets() -> None:
    # Mid-open and mid-close splits for <Steps>
    flt = _StreamTagFilter({"Read"})
    chunks = [
        "步骤如下：\n\n<St",
        'eps><Step title="第一步" subtitle="准备">打开配置',
        "</Step></St",
        "eps>\n\n完成。",
    ]
    assert _collect_text(flt, chunks) == "步骤如下：\n\n1. **第一步** — 准备\n   打开配置\n\n完成。"

    # Truncated multiline widget at EOF degrades cleanly
    trunc_flt = _StreamTagFilter(set())
    trunc_raw = '<Steps>\n<Step title="第一步" subtitle="准备">打开设置页面'
    assert trunc_flt.feed(trunc_raw) == []
    final_visible = "".join(str(p) for k, p in trunc_flt.finalize() if k == "text")
    assert final_visible == "1. **第一步** — 准备\n   打开设置页面"
    assert "<Steps" not in final_visible
    assert "<Step" not in final_visible

    # Stray unclosed <Notice> at EOF without nested PascalCase child is NOT eaten
    stray_flt = _StreamTagFilter(set())
    stray_raw = "<Notice> 仅一行提示没有闭合标签"
    assert _collect_text(stray_flt, [stray_raw]) == stray_raw


def test_multilingual_generic_widgets_degrade_universally_without_language_hardcoding() -> None:
    cases = [
        # Japanese
        (
            "以下の手順を確認してください：\n\n"
            "<ActionPlan>\n"
            '  <PlanStep title="環境の確認" subtitle="ローカル端末">\n'
            "    `uv sync` を実行してください。\n"
            "  </PlanStep>\n"
            '  <PlanStep title="デプロイ先の選択">\n'
            '    <Choice label="本番環境"/>\n'
            '    <Choice value="staging">ステージング環境</Choice>\n'
            '    <InputBox placeholder="その他の要望"/>\n'
            "  </PlanStep>\n"
            "</ActionPlan>",
            "以下の手順を確認してください：\n\n"
            "1. **環境の確認** — ローカル端末\n"
            "   `uv sync` を実行してください。\n\n"
            "2. **デプロイ先の選択**\n"
            "   - 本番環境\n"
            "   - ステージング環境\n"
            "   - _その他の要望_",
        ),
        # Korean
        (
            "<WorkflowGuide>\n"
            '  <GuideStep title="의존성 설치" subtitle="터미널">\n'
            "    `pytest -q`로 검증하세요.\n"
            "  </GuideStep>\n"
            "</WorkflowGuide>",
            "1. **의존성 설치** — 터미널\n   `pytest -q`로 검증하세요.",
        ),
        # Spanish (with accented characters)
        (
            '<DecisionPanel title="Selección de arquitectura" subtitle="Evaluación rápida">\n'
            '  <Option label="Opción rápida">Menor latencia</Option>\n'
            '  <Option value="segura">Mayor aislamiento</Option>\n'
            "</DecisionPanel>",
            "**Selección de arquitectura** — Evaluación rápida\n"
            "- **Opción rápida**: Menor latencia\n"
            "- Mayor aislamiento",
        ),
        # Arabic (RTL text)
        (
            "<SetupWizard>\n"
            '  <WizardStep title="إعداد البيئة" subtitle="الخطوة الأولى">\n'
            "    تحقق من إعدادات الشبكة قبل المتابعة.\n"
            "  </WizardStep>\n"
            "</SetupWizard>",
            "1. **إعداد البيئة** — الخطوة الأولى\n   تحقق من إعدادات الشبكة قبل المتابعة.",
        ),
    ]
    for raw, expected in cases:
        flt = _StreamTagFilter({"Read"})
        chunks = [raw[i : i + 13] for i in range(0, len(raw), 13)]
        visible = _collect_text(flt, chunks)
        assert visible == expected


def test_multilingual_capability_gating_avoids_shell_false_positives_in_readonly_sessions() -> None:
    from gemini_web_gateway.refusal_detector import _is_tool_amnesia_refusal

    read_only = {"Read", "Grep", "Glob"}
    with_shell = {"Read", "Grep", "Bash"}
    with_write = {"Read", "Grep", "Edit"}

    shell_only_samples = [
        "シェルツールが利用できません。",
        "셸 도구를 사용할 수 없습니다.",
        "No puedo ejecutar comandos.",
        "Je ne peux pas exécuter les commandes.",
        "Ich kann keine Befehle ausführen.",
    ]
    for sample in shell_only_samples:
        assert _is_tool_amnesia_refusal(sample, allowed_tools=read_only) is False, sample
        assert _is_tool_amnesia_refusal(sample, allowed_tools=with_shell) is True, sample

    write_only_samples = [
        "編集ツールが利用できません。",
        "편집 도구는 제공되지 않습니다.",
        "No puedo editar los archivos locales.",
        "Je ne peux pas modifier les fichiers locaux.",
        "Ich kann keine lokalen Dateien bearbeiten.",
    ]
    for sample in write_only_samples:
        assert _is_tool_amnesia_refusal(sample, allowed_tools=read_only) is False, sample
        assert _is_tool_amnesia_refusal(sample, allowed_tools=with_write) is True, sample

    read_fs_samples = [
        "ローカルファイルの読み込みができません。",
        "파일 시스템 읽기 권한이 없습니다.",
        "No puedo leer los archivos locales.",
        "Je ne peux pas lire les fichiers locaux.",
        "Ich kann keine lokalen Dateien lesen.",
    ]
    for sample in read_fs_samples:
        assert _is_tool_amnesia_refusal(sample, allowed_tools=read_only) is True, sample
