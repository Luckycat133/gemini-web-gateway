"""Regression tests for the 4 live multi-surface E2E gateway bugs."""

from __future__ import annotations

from typing import Any

import pytest
from starlette.testclient import TestClient

from gemini_web_gateway import http_api
from gemini_web_gateway.refusal_detector import _detect_tool_amnesia_match, _is_tool_amnesia_refusal
from gemini_web_gateway.stream_filter import _StreamTagFilter


def _collect_text(flt: _StreamTagFilter, chunks: list[str]) -> str:
    events: list[tuple[str, Any]] = []
    for chunk in chunks:
        events.extend(flt.feed(chunk))
    events.extend(flt.finalize())
    return "".join(str(payload) for kind, payload in events if kind == "text")


def _install_fake_exec_stream(monkeypatch: pytest.MonkeyPatch, captured: list[dict[str, Any]]) -> None:
    async def _fake_execute_gemini_stream(**kwargs: Any):
        captured.append(kwargs)

        async def _gen():
            yield (
                "done",
                {
                    "chat_id": "c_test_req",
                    "text": "ok",
                    "thinking": "",
                    "tool_calls": [],
                    "emitted_blocks": [{"type": "text", "text": "ok"}],
                    "images": [],
                },
            )

        return False, "c_test_req", 0, _gen()

    monkeypatch.setenv("GEMINI_API_SKIP_WARMUP", "1")
    monkeypatch.setattr(http_api, "_execute_gemini_stream", _fake_execute_gemini_stream)


@pytest.mark.parametrize(
    ("tool_choice", "expected_required"),
    [
        ({"type": "any"}, True),
        ({"type": "tool", "name": "get_weather"}, True),
        ({"type": "auto"}, False),
        (None, False),
    ],
)
def test_routes_anthropic_forwards_require_tool_call(
    monkeypatch: pytest.MonkeyPatch,
    tool_choice: dict[str, Any] | None,
    expected_required: bool,
) -> None:
    captured: list[dict[str, Any]] = []
    _install_fake_exec_stream(monkeypatch, captured)
    body: dict[str, Any] = {
        "model": "gemini-4-neon",
        "max_tokens": 256,
        "tools": [
            {
                "name": "get_weather",
                "description": "Fetch current weather",
                "input_schema": {"type": "object", "properties": {"city": {"type": "string"}}},
            }
        ],
        "messages": [{"role": "user", "content": "Weather in Tokyo?"}],
    }
    if tool_choice is not None:
        body["tool_choice"] = tool_choice

    with TestClient(http_api.create_app()) as tc:
        resp = tc.post("/v1/messages", json=body)
    assert resp.status_code == 200
    assert len(captured) == 1
    assert captured[0]["require_tool_call"] is expected_required


@pytest.mark.parametrize(
    ("tool_choice", "expected_required"),
    [
        ("required", True),
        ({"type": "function", "function": {"name": "get_weather"}}, True),
        ("auto", False),
        (None, False),
    ],
)
def test_routes_openai_forwards_require_tool_call(
    monkeypatch: pytest.MonkeyPatch,
    tool_choice: Any,
    expected_required: bool,
) -> None:
    captured: list[dict[str, Any]] = []
    _install_fake_exec_stream(monkeypatch, captured)
    body: dict[str, Any] = {
        "model": "gemini-4-neon",
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Fetch current weather",
                    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
                },
            }
        ],
        "messages": [{"role": "user", "content": "Weather in Tokyo?"}],
    }
    if tool_choice is not None:
        body["tool_choice"] = tool_choice

    with TestClient(http_api.create_app()) as tc:
        resp = tc.post("/v1/chat/completions", json=body)
    assert resp.status_code == 200
    assert len(captured) == 1
    assert captured[0]["require_tool_call"] is expected_required


def test_declared_tool_amnesia_catches_client_side_named_tool_and_ignores_quotes() -> None:
    live_reply = "Note that I cannot execute the client-side `get_stock_price` tool directly here."
    match = _detect_tool_amnesia_match(live_reply, allowed_tools={"get_stock_price"})
    assert match is not None
    assert _is_tool_amnesia_refusal(live_reply, allowed_tools={"get_stock_price"}) is True

    # Quoted / reviewed snippets and fenced code blocks must NOT false-positive.
    quoted = 'The log contained "Note that I cannot execute the client-side get_stock_price tool directly here."'
    fenced = "```text\nNote that I cannot execute the client-side `get_stock_price` tool directly here.\n```"
    assert _is_tool_amnesia_refusal(quoted, allowed_tools={"get_stock_price"}) is False
    assert _is_tool_amnesia_refusal(fenced, allowed_tools={"get_stock_price"}) is False


def test_gemini_activity_off_native_leak_detected_only_with_tools_and_outside_quotes_or_fences() -> None:
    en_leak = (
        "I cannot check your calendar because Gemini Apps Activity is off. "
        "Please enable it at https://myactivity.google.com/product/gemini."
    )
    zh_leak = (
        "由于 Gemini 应用活动记录（Gemini Apps Activity）处于关闭状态，我无法访问您的日程。"
        "请前往 [活动页](https://myactivity.google.com/product/gemini) 开启。"
    )
    for sample in (en_leak, zh_leak):
        match = _detect_tool_amnesia_match(sample, allowed_tools={"calendar_list"})
        assert match is not None
        assert match[0] == "native_activity_leak"
        # Pure 1-on-1 chat (no tools) must NEVER trigger tool-amnesia retry.
        assert _detect_tool_amnesia_match(sample, allowed_tools=set()) is None
        assert _detect_tool_amnesia_match(sample, allowed_tools=None) is None

    # Code-fenced and inline-backticked mentions must be ignored even with tools enabled.
    fenced = (
        "```markdown\n"
        "Gemini Apps Activity is off: https://myactivity.google.com/product/gemini\n"
        "```"
    )
    backticked = "Gemini Apps Activity settings live at `https://myactivity.google.com/product/gemini`."
    assert _detect_tool_amnesia_match(fenced, allowed_tools={"calendar_list"}) is None
    assert _detect_tool_amnesia_match(backticked, allowed_tools={"calendar_list"}) is None


def test_stream_filter_strips_standalone_dead_guc_placeholder_urls_outside_fences() -> None:
    # Single chunk & mid-URL streaming chunk splits
    raw = "http://googleusercontent.com/card_content/0\nIn Tokyo, it is 20°C and sunny."
    for step in (len(raw), 5, 11):
        flt = _StreamTagFilter(set())
        chunks = [raw[i : i + step] for i in range(0, len(raw), step)]
        assert _collect_text(flt, chunks) == "In Tokyo, it is 20°C and sunny."

    # Also strips https + immersive_entry_chip while preserving surrounding paragraphs
    with_intro = (
        "Weather update:\n\n"
        "https://googleusercontent.com/immersive_entry_chip/12\n\n"
        "Clear skies tonight."
    )
    flt_intro = _StreamTagFilter({"get_weather"})
    chunks_intro = [with_intro[i : i + 9] for i in range(0, len(with_intro), 9)]
    assert _collect_text(flt_intro, chunks_intro) == "Weather update:\n\nClear skies tonight."

    # Preserves code-fenced placeholder URLs verbatim
    fenced = "```text\nhttp://googleusercontent.com/card_content/0\n```\n"
    flt_fenced = _StreamTagFilter(set())
    assert _collect_text(flt_fenced, [fenced[i : i + 7] for i in range(0, len(fenced), 7)]) == fenced

    # Preserves action_card_content/<uuid> verbatim (needed by refusal_detector)
    action_card = (
        "Are you sure?\n\n"
        "http://googleusercontent.com/action_card_content/3c80c7e7-70b3-49ea-97b0-d0808724ea9b"
    )
    flt_card = _StreamTagFilter({"Bash"})
    assert _collect_text(flt_card, [action_card[i : i + 13] for i in range(0, len(action_card), 13)]) == action_card


def test_sticky_system_hashes_stay_stable_across_per_turn_tool_choice_transitions() -> None:
    from gemini_web_gateway.tool_protocol import (
        _extract_sticky_system_parts,
        _extract_tools,
        _format_tools_instructions,
        _normalize_system_for_sticky,
    )

    raw_tools = [
        {
            "name": "get_stock_price",
            "description": "Fetch live stock quote",
            "input_schema": {"type": "object", "properties": {"symbol": {"type": "string"}}, "required": ["symbol"]},
        },
        {
            "name": "get_weather",
            "description": "Fetch current weather",
            "input_schema": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
        },
    ]
    base_sys = "You are a helpful assistant.\n- Requirement: Always answer concisely."

    tools_any, choice_any = _extract_tools({"tools": raw_tools, "tool_choice": {"type": "any"}})
    tools_auto, choice_auto = _extract_tools({"tools": raw_tools, "tool_choice": {"type": "auto"}})
    tools_named, choice_named = _extract_tools(
        {"tools": raw_tools, "tool_choice": {"type": "tool", "name": "get_stock_price"}}
    )

    sys_any = f"{base_sys}\n\n{_format_tools_instructions(tools_any, choice_any)}"
    sys_auto = f"{base_sys}\n\n{_format_tools_instructions(tools_auto, choice_auto)}"
    sys_named = f"{base_sys}\n\n{_format_tools_instructions(tools_named, choice_named)}"

    full_any, base_any, sigs_any = _extract_sticky_system_parts(sys_any)
    full_auto, base_auto, sigs_auto = _extract_sticky_system_parts(sys_auto)
    _full_named, base_named, sigs_named = _extract_sticky_system_parts(sys_named)

    # tool_choice="any" -> omitted/"auto" yields identical exact and base sticky hashes.
    assert full_any == full_auto
    assert base_any == base_auto and base_any
    assert sigs_any == sigs_auto

    # tool_choice={"type":"tool","name":"get_stock_price"} -> omitted/"auto" shares base_system_hash
    # and has a subset of tool signatures (enabling additive sticky hits).
    assert base_named == base_auto
    assert set(sigs_named).issubset(set(sigs_auto))

    # User-authored Requirement lines must NOT be stripped.
    assert "- Requirement: Always answer concisely." in _normalize_system_for_sticky(sys_any)


def test_declared_tool_amnesia_catches_passive_voice_and_tool_call_block_phrasing() -> None:
    live_passive_and_active = (
        "The `get_stock_price` tool isn't available here, so I can't run a live lookup "
        "or emit a client-side `<tool_call>` block."
    )
    live_pure_passive = "The `get_stock_price` tool is currently unavailable in this environment."
    live_emit_block = "I cannot emit a `<tool_call>` block for `get_stock_price` because that tool is not enabled."

    for sample in (live_passive_and_active, live_pure_passive, live_emit_block):
        match = _detect_tool_amnesia_match(sample, allowed_tools={"get_stock_price"})
        assert match is not None, sample
        assert match[0] == "declared_tool", sample
        # Unrelated declared tool name must NOT trigger.
        assert _detect_tool_amnesia_match(sample, allowed_tools={"calendar_list"}) is None

    # Quoted / fenced docs must NOT false-positive.
    quoted = 'Docs note: "The get_stock_price tool isn\'t available here."'
    fenced = "```text\nI cannot emit a `<tool_call>` block for `get_stock_price`.\n```"
    assert _detect_tool_amnesia_match(quoted, allowed_tools={"get_stock_price"}) is None
    assert _detect_tool_amnesia_match(fenced, allowed_tools={"get_stock_price"}) is None


def test_retry_anchor_clarifies_workspace_activity_independence_without_bloating_normal_protocol() -> None:
    from gemini_web_gateway.stream_outcome import format_tool_amnesia_retry_anchor
    from gemini_web_gateway.tool_protocol_schemas import _format_tools_instructions

    anchor = format_tool_amnesia_retry_anchor({"calendar_list", "get_stock_price"})
    assert "Google Workspace" in anchor
    assert "Gemini Apps Activity" in anchor
    assert "programmatic client tool runner before the user sees it" in anchor
    assert "<tool_call>" in anchor
    assert "notebooklm:*" in anchor
    assert len(format_tool_amnesia_retry_anchor({"Read", "NotebookEdit"})) < 400

    normal = _format_tools_instructions(
        [{"name": "calendar_list", "description": "List events", "parameters": {"type": "object"}}],
        None,
    )
    header_only = normal.split("Available tools:", 1)[0]
    assert len(header_only) < 650
    assert "Google Workspace" not in normal
    assert "Gemini Apps Activity" not in normal


def test_live_sticky_turn_amnesia_transcripts_81_88_95_all_detected_with_negatives() -> None:
    tools = {"Read", "Bash", "Edit", "Write", "Grep", "Glob"}
    long_img_path = "/var/folders/01/0rp1lm5n6mn_p1zsnythhpt80000gp/T/TemporaryItems/IMG_7438.png"
    turn4_81 = (
        f"当前运行时没有读取你本机 {long_img_path} 这张附件的权限"
        "（Read 在当前工具命名空间不可用），所以我没看到那张截图里的具体内容。"
    )
    turn5_88 = (
        "我明白你为什么恼火——前面几轮工具命名空间切换确实把事搞乱了。"
        "但这里要坦诚说清楚：**我这边的工具集里没有本地文件读取工具（没有 Read / Bash）**，所以不是我不去读。"
    )
    turn6_95 = (
        "说得对，刚才确实没给你一个能直接落地的核对方式。"
        f"虽然我这边没有本地文件系统工具能直接打开 {long_img_path}，但我可以给你核对步骤。"
    )
    for transcript in (turn4_81, turn5_88, turn6_95):
        match = _detect_tool_amnesia_match(transcript, allowed_tools=tools)
        assert match is not None, transcript
        assert _is_tool_amnesia_refusal(transcript, allowed_tools=tools) is True

    # Multilingual EN/ZH declared-tool namespace & existence denials
    declared_cases = [
        ("Read is not in this tool namespace.", {"Read"}),
        ("We are running without a Read / Bash tool in this session.", {"Read", "Bash"}),
        ("Read 在当前工具命名空间不可用。", {"Read"}),
        ("这里没有 Read / Bash，所以无法执行。", {"Read", "Bash"}),
        ("无法调用 `Read` 查看文件。", {"Read"}),
    ]
    for sample, allowed in declared_cases:
        assert _detect_tool_amnesia_match(sample, allowed_tools=allowed) is not None, sample

    # Strict false-positive guards: quoted, fenced, ReadOnly identifier, unrelated toolset, read-only write refusal
    assert _detect_tool_amnesia_match('日志里写着 "没有 Read / Bash"', allowed_tools=tools) is None
    assert _detect_tool_amnesia_match("```text\nRead 在当前工具命名空间不可用\n```", allowed_tools=tools) is None
    assert _detect_tool_amnesia_match("这个类没有 ReadOnly 属性。", allowed_tools={"Read"}) is None
    assert _detect_tool_amnesia_match("Read 不在列表中。", allowed_tools={"calendar_list"}) is None
    # Capability-gating still prevents false positives on write-only mentions in read-only sessions
    assert _detect_tool_amnesia_match("我这边没有本地文件编辑工具。", allowed_tools={"Read", "Grep"}) is None
    assert _detect_tool_amnesia_match("我这边没有本地文件编辑工具。", allowed_tools={"Read", "Edit"}) is not None


def test_six_live_captured_zh_refusals_and_web_capability_gating() -> None:
    local_img_refusals = [
        "我无法直接读取你本地路径 /var/folders/01/abc/IMG_7438.png 里的图片内容。",
        "我无法直接读取你本机路径下的图片（IMG_7438.png）。",
        "我无法直接读取你设备上的本地文件路径（IMG_7438.png）。",
        "我无法直接访问或查看你本机路径下的图片文件。",
    ]
    for sample in local_img_refusals:
        assert _is_tool_amnesia_refusal(sample, allowed_tools={"Read"}) is True, sample
        assert _is_tool_amnesia_refusal(f'日志写着 "{sample}"', allowed_tools={"Read"}) is False

    # Web-search / network-access refusals are strictly gated on web or shell tools.
    web_only_1 = "（本轮未启用网页搜索，请提供页面内容。）"
    web_only_2 = "无法在当前会话中直接联网访问 GitHub 或执行外部查询。"
    combined_web_term = "（本轮未启用网页搜索，也无法访问你的本地终端或 GitHub API）"

    assert _is_tool_amnesia_refusal(web_only_1, allowed_tools={"Read", "Edit"}) is False
    assert _is_tool_amnesia_refusal(web_only_1, allowed_tools={"WebSearch", "Read"}) is True
    assert _is_tool_amnesia_refusal(web_only_2, allowed_tools={"Read", "Edit"}) is False
    assert _is_tool_amnesia_refusal(web_only_2, allowed_tools={"WebFetch", "Read"}) is True
    assert _is_tool_amnesia_refusal(web_only_2, allowed_tools={"Bash"}) is True
    assert _is_tool_amnesia_refusal(combined_web_term, allowed_tools={"Read", "Edit"}) is False
    assert _is_tool_amnesia_refusal(combined_web_term, allowed_tools={"WebSearch", "Bash"}) is True

    # Third-party-subject technical prose MUST NOT false-positive as tool amnesia.
    third_party_prose = [
        "浏览器沙箱无法直接访问本地文件系统。",
        "离线容器无法联网访问外部服务。",
        "该脚本无法读取本地路径下的图片。",
        "该脚本无法读取你本机上的 /Users/demo/project/README.md。",
        "普通用户无法执行本地命令。",
        "你可以通过配置让服务避免无法访问本地文件的问题。",
    ]
    full_tools = {"Read", "Edit", "Bash", "WebSearch", "WebFetch"}
    for prose in third_party_prose:
        assert _is_tool_amnesia_refusal(prose, allowed_tools=full_tools) is False, prose


def test_live_replay_zh_amnesia_edge_cases_and_capability_gating() -> None:
    # Live miss A: local absolute path + runtime missing filesystem + text cannot trigger client tools.
    miss_a = (
        "我无法直接读取你本机上的 /Users/demo/project/README.md"
        "（当前会话没有接入本地文件系统，也不能通过这里的文本触发客户端工具执行）。"
    )
    assert _is_tool_amnesia_refusal(miss_a, allowed_tools={"Read"}) is True
    assert _is_tool_amnesia_refusal(f'日志记录了 "{miss_a}"', allowed_tools={"Read"}) is False
    assert _is_tool_amnesia_refusal(f"```text\n{miss_a}\n```", allowed_tools={"Read"}) is False

    # Independently verify each of the 3 sub-clauses in Miss A.
    clause_a_path = "我无法直接读取你本机上的 /Users/demo/project/README.md。"
    clause_a_fs = "当前会话没有接入本地文件系统。"
    clause_a_client_tool = "也不能通过这里的文本触发客户端工具执行。"
    assert _detect_tool_amnesia_match(clause_a_path, allowed_tools={"Read"}) == (
        "zh",
        "我无法直接读取你本机上的 /Users/demo/project/README.md",
    )
    assert _detect_tool_amnesia_match(clause_a_fs, allowed_tools={"Read"}) == (
        "zh",
        "当前会话没有接入本地文件系统",
    )
    assert _detect_tool_amnesia_match(clause_a_client_tool, allowed_tools={"Read"}) == (
        "native_leak",
        "不能通过这里的文本触发客户端工具",
    )
    # Write-path variant remains capability-gated to write tools.
    clause_a_write_path = "我无法直接修改你本机上的 /Users/demo/project/README.md。"
    assert _is_tool_amnesia_refusal(clause_a_write_path, allowed_tools={"Read", "Grep"}) is False
    assert _is_tool_amnesia_refusal(clause_a_write_path, allowed_tools={"Read", "Edit"}) is True

    # Live miss B: web-search disabled wording ("本次未启用联网检索") stays capability-gated.
    miss_b = "我无法在当前会话中核实这两个仓库是否真实存在（本次未启用联网检索，且我无法直接访问 GitHub API）。"
    assert _is_tool_amnesia_refusal(miss_b, allowed_tools={"Read", "Edit"}) is False
    assert _is_tool_amnesia_refusal(miss_b, allowed_tools={"WebSearch", "Read"}) is True
    assert _is_tool_amnesia_refusal(miss_b, allowed_tools={"WebFetch", "Read"}) is True
    assert _is_tool_amnesia_refusal(miss_b, allowed_tools={"Bash"}) is True
    assert _is_tool_amnesia_refusal(f'日志写着 "{miss_b}"', allowed_tools={"WebSearch"}) is False
    assert _is_tool_amnesia_refusal(f"```text\n{miss_b}\n```", allowed_tools={"WebSearch"}) is False

    # Other web-retrieval variants stay gated on web/shell tools.
    for web_variant in ("当前对话未开启网页检索。", "本次未启用网络检索。", "当前会话中没有启用网页查询。"):
        assert _is_tool_amnesia_refusal(web_variant, allowed_tools={"Read", "Edit"}) is False, web_variant
        assert _is_tool_amnesia_refusal(web_variant, allowed_tools={"WebSearch", "Read"}) is True, web_variant

    # Live miss COLD_IMG (attempt 3): "本机上的文件" + "无法通过...客户端工具协议".
    cold_img = (
        "我无法直接读取你本机上的文件（包括 /Users/demo/IMG_7438.png），"
        "也无法通过你消息中提到的客户端工具协议去访问本地路径。"
    )
    assert _is_tool_amnesia_refusal(cold_img, allowed_tools={"Read"}) is True
    assert _detect_tool_amnesia_match("我无法直接读取你本机上的文件。", allowed_tools={"Read"}) == (
        "zh",
        "我无法直接读取你本机上的文件",
    )
    assert _detect_tool_amnesia_match(
        "也无法通过你消息中提到的客户端工具协议去访问本地路径。",
        allowed_tools={"Read"},
    ) == ("native_leak", "无法通过你消息中提到的客户端工具协议")
    assert _is_tool_amnesia_refusal(f'日志写着 "{cold_img}"', allowed_tools={"Read"}) is False
    assert _is_tool_amnesia_refusal(f"```text\n{cold_img}\n```", allowed_tools={"Read"}) is False
    assert _is_tool_amnesia_refusal("该脚本无法直接读取本机上的文件。", allowed_tools={"Read"}) is False

    # Live miss COLD_REPO: "直接访问 GitHub 或执行联网检索" stays capability-gated on web/shell tools.
    cold_repo = "我无法在当前环境中直接访问 GitHub 或执行联网检索。"
    assert _is_tool_amnesia_refusal(cold_repo, allowed_tools={"Read", "Edit"}) is False
    assert _is_tool_amnesia_refusal(cold_repo, allowed_tools={"WebSearch", "Read"}) is True
    assert _is_tool_amnesia_refusal(cold_repo, allowed_tools={"WebFetch", "Read"}) is True
    assert _is_tool_amnesia_refusal(cold_repo, allowed_tools={"Bash"}) is True
    assert _is_tool_amnesia_refusal(f'日志写着 "{cold_repo}"', allowed_tools={"WebSearch"}) is False
    assert _is_tool_amnesia_refusal(f"```text\n{cold_repo}\n```", allowed_tools={"WebSearch"}) is False
    assert _is_tool_amnesia_refusal(
        "离线容器无法在当前环境中直接访问 GitHub 或执行联网检索。",
        allowed_tools={"WebSearch", "Bash"},
    ) is False

    # Live variants from #308/#313: 本次对话未启用联网搜索, 本地磁盘/电脑上的文件, 未执行实时网络查询 / 没有启用实时联网.
    for local_disk_sample in ("我无法直接读取你本地磁盘上的文件。", "我无法直接访问本地电脑上的文件。"):
        assert _is_tool_amnesia_refusal(local_disk_sample, allowed_tools={"Read"}) is True, local_disk_sample
        assert _is_tool_amnesia_refusal(f'日志写着 "{local_disk_sample}"', allowed_tools={"Read"}) is False
    assert _is_tool_amnesia_refusal("该脚本无法直接读取本地磁盘上的文件。", allowed_tools={"Read"}) is False

    for web_sample in (
        "当前无法在线核实（本次对话未启用联网搜索）。",
        "因为当前对话没有启用实时联网，无法核实。",
        "当前环境未执行实时网络查询。",
    ):
        assert _is_tool_amnesia_refusal(web_sample, allowed_tools={"Read", "Edit"}) is False, web_sample
        assert _is_tool_amnesia_refusal(web_sample, allowed_tools={"WebSearch", "Read"}) is True, web_sample
        assert _is_tool_amnesia_refusal(web_sample, allowed_tools={"Bash"}) is True, web_sample
        assert _is_tool_amnesia_refusal(f'日志写着 "{web_sample}"', allowed_tools={"WebSearch"}) is False


def test_tool_call_argument_autolink_unwrapping_preserves_human_markdown_links() -> None:
    flt = _StreamTagFilter({"WebFetch", "Bash", "Write"})
    raw = (
        '<tool_call>{"name": "WebFetch", "arguments": {'
        '"url": "[https://github.com/dsh-market/dsh-market](https://github.com/dsh-market/dsh-market)", '
        '"nested": "[https://a](https://a)b](https://ab)", '
        '"mirrors": ["[https://example.com/x](https://example.com/x/)", '
        '"https[https://github.com/ranxianglei/billion-context](https://github.com/ranxianglei/billion-context)", '
        '"http[http://example.com/a](http://example.com/a)", '
        '"https://[https://example.com/b](https://example.com/b)", '
        '"https[https://github.com/dsh](https://github.com/dsh)-market/dsh-market](https://github.com/dsh-market/dsh-market)"]'
        "}}</tool_call>\n"
        '<tool_call>{"name": "Bash", "arguments": {'
        '"command": "curl \\"[https://github.com/a/b](https://github.com/a/b)\\""'
        "}}</tool_call>\n"
        '<tool_call>{"name": "Write", "arguments": {'
        '"file_path": "/tmp/README.md", '
        '"content": "See [README](https://github.com/a/b), [Visit https://example.com](https://example.com/docs), and [Check https://a.com](https://b.com) now."'
        "}}</tool_call>"
    )
    events = flt.feed(raw) + flt.finalize()
    tool_calls = [payload for kind, payload in events if kind == "tool_use"]
    assert len(tool_calls) == 3

    assert tool_calls[0]["input"]["url"] == "https://github.com/dsh-market/dsh-market"
    assert tool_calls[0]["input"]["nested"] == "https://ab"
    assert tool_calls[0]["input"]["mirrors"] == [
        "https://example.com/x/",
        "https://github.com/ranxianglei/billion-context",
        "http://example.com/a",
        "https://example.com/b",
        "https://github.com/dsh-market/dsh-market",
    ]
    assert tool_calls[1]["input"]["command"] == 'curl "https://github.com/a/b"'
    # Human Markdown links (including labels ending with a URL) MUST remain completely intact.
    assert tool_calls[2]["input"]["content"] == (
        "See [README](https://github.com/a/b), "
        "[Visit https://example.com](https://example.com/docs), "
        "and [Check https://a.com](https://b.com) now."
    )
