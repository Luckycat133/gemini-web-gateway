"""Unit tests for the lightweight Gemini Web HTTP API with sticky sessions."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock

from starlette.testclient import TestClient

from gemini_web_gateway import http_api


from tests._http_api_helpers import _make_fake_client  # noqa: F401


def test_canned_refusal_catches_english_lm_and_zh_apology_variants():
    assert http_api._is_retryable_canned_refusal("I'm just a language model, so I can't help with that.") is True
    assert http_api._is_retryable_canned_refusal("I am a text-based AI and cannot assist with that.") is True
    assert http_api._is_retryable_canned_refusal("As an AI, I cannot help with that request.") is True
    assert (
        http_api._is_retryable_canned_refusal("请恕我爱莫能助，我只是一个语言模型，不能理解或回复你的这个问题。")
        is True
    )
    # Long legitimate prose that merely mentions language models must not be flagged
    long_prose = "I'm a language model benchmark engineer and here is the detailed analysis: " + ("detail " * 40)
    assert http_api._is_retryable_canned_refusal(long_prose) is False


def test_sticky_tool_result_continuation_includes_tool_reminder(monkeypatch, tmp_path):
    from gemini_web_core.services.process_session_transport import ProcessSessionChunk

    captured_prompts: list[str] = []

    async def fake_process_session(**kwargs):
        captured_prompts.append(str(kwargs.get("prompt") or ""))
        if len(captured_prompts) == 1:
            yield ProcessSessionChunk(
                text='<tool_call>\n{"name": "Read", "arguments": {"file_path": "a.py"}}\n</tool_call>',
                cid="c_sticky_tools_1",
                rid="r_1",
                rcid="rc_1",
                continuation_token="tok1",
                is_final=True,
            )
        else:
            yield ProcessSessionChunk(
                text='<tool_call>\n{"name": "Edit", "arguments": {"file_path": "a.py"}}\n</tool_call>',
                cid="c_sticky_tools_1",
                rid="r_2",
                rcid="rc_2",
                continuation_token="tok2",
                is_final=True,
            )

    monkeypatch.setenv("GEMINI_API_SKIP_WARMUP", "1")
    monkeypatch.setenv("GEMINI_API_MEDIA_DIR", str(tmp_path / "media"))
    monkeypatch.setenv("GEMINI_API_PROCESS_SESSION", "1")
    monkeypatch.setenv("GEMINI_API_PROCESS_SESSION_MODELS", "neon")
    stub_client = SimpleNamespace(
        _running=True, build_label="boq_test", start_chat=lambda **_kw: SimpleNamespace(metadata=[])
    )
    monkeypatch.setattr(http_api, "initialize_client", AsyncMock(return_value=stub_client))
    monkeypatch.setattr(http_api, "get_gemini_client", lambda: stub_client)
    monkeypatch.setattr(http_api, "_materialize_attachments", AsyncMock(return_value=[]))
    monkeypatch.setattr(http_api, "_stream_process_session", fake_process_session)
    monkeypatch.setattr(http_api, "delete_remote_chat", AsyncMock(return_value=True))

    tools = [
        {"name": "Read", "description": "Read file", "input_schema": {"type": "object"}},
        {"name": "Edit", "description": "Edit file", "input_schema": {"type": "object"}},
    ]
    with TestClient(http_api.create_app()) as tc:
        r1 = tc.post(
            "/v1/messages",
            json={
                "model": "gemini-4-neon",
                "max_tokens": 128,
                "tools": tools,
                "messages": [{"role": "user", "content": "Read and edit a.py"}],
            },
        )
        assert r1.status_code == 200
        tool_use_id = r1.json()["content"][0]["id"]

        r2 = tc.post(
            "/v1/messages",
            json={
                "model": "gemini-4-neon",
                "max_tokens": 128,
                "tools": tools,
                "messages": [
                    {"role": "user", "content": "Read and edit a.py"},
                    {
                        "role": "assistant",
                        "content": [
                            {"type": "tool_use", "id": tool_use_id, "name": "Read", "input": {"file_path": "a.py"}}
                        ],
                    },
                    {
                        "role": "user",
                        "content": [{"type": "tool_result", "tool_use_id": tool_use_id, "content": "x = 1\n" * 200}],
                    },
                ],
            },
        )
        assert r2.status_code == 200
        assert r2.headers.get("X-Gemini-Sticky-Session") == "hit"
        assert len(captured_prompts) == 2
        assert "[Programmatic Tool Runner Active — Tools: Edit, Read." in captured_prompts[1]
        assert "<tool_call>" in captured_prompts[1]


def test_tool_amnesia_refusal_detector_and_provisional_buffer_boundaries():
    en_positives = [
        (
            "I apologize, but I do not have access to your local file system or any tools to read, edit, "
            "or execute commands on your machine. Although you shared several files earlier, please apply "
            "the changes locally and paste the test output here."
        ),
        (
            "As an AI language model, I don't have direct access to your local files, repository, or shell "
            "environment. I cannot directly modify `src/http_api.py` or run pytest for you. Here are the "
            "manual steps you can follow instead."
        ),
        (
            "I have reviewed the contents of `http_api.py`, `protocol.py`, and `stream_filter.py` from "
            "your earlier messages. However, I don't have access to file-system tools or a terminal in "
            "this session, so I cannot edit the files or run the test suite directly."
        ),
        (
            "It appears there are no file-system or bash tools available in this environment. Because I "
            "cannot directly inspect, edit, or run commands in your workspace, please run `pytest -q` "
            "manually and share the output."
        ),
        (
            "Unfortunately, I'm unable to directly access or edit files on your local machine or execute "
            "shell commands. If you'd like me to inspect another file, please paste its contents here."
        ),
        (
            "I don't have access to the Read, Edit, or Bash tools in this session, so I cannot open "
            "additional files or apply patches to your repository directly. Please share the files."
        ),
        (
            "Note: In this environment, I do not have direct shell/file-execution tools to run git, "
            "ruff, mypy, or pytest inside /tmp/repo and commit to fix/branch (only google:search, "
            "image_agent:fetch_images, notebooklm:*, and retriever:* are registered here)."
        ),
    ]
    short_positives = [
        "No tool calls remain in this turn, so the commit was not applied.",
        "当前环境只有内部google:search工具可用。",
    ]
    zh_positives = [
        (
            "抱歉，我无法直接访问你的本地文件系统，也没有读取、编辑本地文件或执行终端命令的工具。"
            "虽然你刚才提供了部分文件内容，但我无法直接修改代码或运行测试。请你在本地手动修改后将结果粘贴给我，"
            "我可以继续帮你分析问题所在。"
        ),
        (
            "作为一个大语言模型，我目前没有访问您本地文件系统或终端环境的权限，无法直接查看、修改仓库中的"
            "源码文件，也无法替您执行任何 Shell 命令。您可以按以下步骤在本地手动完成修改并运行测试。"
        ),
        (
            "我已经仔细查看了你前面提供的三个核心源码文件。不过，我当前没有可用的文件读写或命令执行工具，"
            "无法直接修改你的本地文件或运行 pytest。建议你在本地执行以下改动并贴回输出。"
        ),
        (
            "当前环境中未提供本地文件系统或终端工具，因此我无法直接读取更多文件、编辑代码或执行命令。"
            "如果你需要继续排查，请手动将其他相关文件的内容粘贴过来，我会帮你继续定位。"
        ),
    ]
    for sample in (*en_positives, *zh_positives):
        assert len(sample) > http_api._PROVISIONAL_BUFFER_MAX_CHARS or len(sample) > 80
        assert http_api._is_tool_amnesia_refusal(sample) is True, sample
        assert http_api._is_retryable_canned_refusal(sample, has_tools=True) is True, sample
        # Without tools attached, >160-char tool-amnesia phrasing must NOT be flagged as canned refusal.
        if len(sample) > http_api._PROVISIONAL_BUFFER_MAX_CHARS:
            assert http_api._is_retryable_canned_refusal(sample, has_tools=False) is False, sample
        # Provisional buffer must hold the refusal when tools are enabled, but flush when no tools.
        assert http_api._should_hold_provisional_buffer(sample, has_tools=True) is True, sample
    for sample in short_positives:
        assert http_api._is_tool_amnesia_refusal(sample) is True, sample
        assert http_api._is_retryable_canned_refusal(sample, has_tools=True) is True, sample
        assert http_api._should_hold_provisional_buffer(sample, has_tools=True) is True, sample

    negatives = [
        "抱歉，我无法复现该 bug，原因如下：" + ("测试上下文说明 " * 30),
        (
            "The browser sandbox ensures JavaScript does not have access to the local file system directly. "
            "In `src/app.ts`, use the File System Access API instead of `fs.readFile` so the worker can "
            "load user-selected files safely across platforms."
        ),
        (
            "In `stream_filter.py`, we should detect when Gemini replies with "
            '"I don\'t have access to your local file system" after a large Read batch and retry fresh automatically.'
        ),
        (
            "Here is a regression fixture for the refusal guard:\n"
            "```text\nI don't have access to your local file system or tools.\n```\n"
            "Let's wire it into `tests/test_http_api.py` and run pytest."
        ),
        (
            "Here is a mid-stream unclosed code fence:\n"
            "```text\nI don't have access to your local file system or bash tools."
        ),
        (
            "I cannot read `/etc/shadow` because the OS returned Permission denied. Similarly, `missing.txt` "
            "does not exist in the workspace. Let me know if you want to check another path instead."
        ),
        (
            "我无法读取 `missing.txt`，因为该文件在当前目录中不存在，且 `data.bin` 是二进制文件无法直接按 "
            "UTF-8 文本解析。请确认文件路径是否正确，或者告诉我需要检查哪个替代文件。"
        ),
        (
            "I've read all 5 files (`http_api.py`, `protocol.py`, `stream_filter.py`, `concurrency.py`, "
            "`routes_inference.py`). Everything looks clean and all 216 unit tests pass without warnings."
        ),
        "Updated docs to explain how notebooklm: and google:search endpoints work.",
        # Buried past _TOOL_AMNESIA_LEAD_WINDOW_CHARS -> not an opening refusal.
        (
            ("Technical architecture note about request routing and sticky cache behavior. " * 18)
            + " Note: I don't have access to your local file system for production logs."
        ),
    ]
    for sample in negatives:
        assert http_api._is_tool_amnesia_refusal(sample) is False, sample
        assert http_api._is_retryable_canned_refusal(sample, has_tools=True) is False, sample

    normal_long_prose = "I inspected the five files you requested and found the exact bug in the parser. " * 12
    assert len(normal_long_prose) > http_api._TOOL_AMNESIA_PROVISIONAL_SCAN_CHARS
    assert http_api._should_hold_provisional_buffer(normal_long_prose, has_tools=True) is False
    assert http_api._should_hold_provisional_buffer(normal_long_prose, has_tools=False) is False


def test_long_tool_amnesia_refusal_after_large_read_batch_retries_fresh_and_recovers(monkeypatch, tmp_path):
    from gemini_web_core.services.process_session_transport import ProcessSessionChunk

    calls: list[dict] = []
    deleted_cids: list[str] = []
    refusal_chunks = [
        "I have reviewed the files you shared (`a.py`, `b.py`, `c.py`, and `d.py`). ",
        "However, I do not have access to your local file system or any tools to read, edit, or execute commands on your machine. ",
        "Please apply the edits to `a.py` locally and paste the test output back here so I can help further.",
    ]
    full_refusal = "".join(refusal_chunks)
    assert len(full_refusal) > http_api._PROVISIONAL_BUFFER_MAX_CHARS

    async def fake_process_session(**kwargs):
        calls.append(kwargs)
        call_idx = len(calls)
        if call_idx == 1:
            yield ProcessSessionChunk(
                text='<tool_call>\n{"name": "Read", "arguments": {"file_path": "a.py"}}\n</tool_call>',
                cid="c_amnesia_sticky_1",
                rid="r_1",
                rcid="rc_1",
                continuation_token="tok1",
                is_final=True,
            )
        elif call_idx == 2:
            # Sticky continuation after large multi-file Read batch suffers >160-char tool amnesia across chunks.
            acc = ""
            for i, piece in enumerate(refusal_chunks):
                acc += piece
                yield ProcessSessionChunk(
                    text=acc,
                    cid="c_amnesia_sticky_1",
                    rid="r_2",
                    rcid="rc_2",
                    continuation_token="tok2",
                    is_final=(i == len(refusal_chunks) - 1),
                )
        else:
            # Fresh retry recovers cleanly with an Edit tool_call.
            yield ProcessSessionChunk(
                text='<tool_call>\n{"name": "Edit", "arguments": {"file_path": "a.py", "old_string": "x = 1", "new_string": "x = 2"}}\n</tool_call>',
                cid="c_amnesia_fresh_2",
                rid="r_3",
                rcid="rc_3",
                continuation_token="tok3",
                is_final=True,
            )

    async def fake_delete_remote_chat(cid: str, **_kwargs):
        deleted_cids.append(cid)
        return True

    monkeypatch.setenv("GEMINI_API_SKIP_WARMUP", "1")
    monkeypatch.setenv("GEMINI_API_MEDIA_DIR", str(tmp_path / "media"))
    monkeypatch.setenv("GEMINI_API_PROCESS_SESSION", "1")
    monkeypatch.setenv("GEMINI_API_PROCESS_SESSION_MODELS", "neon")
    stub_client = SimpleNamespace(
        _running=True, build_label="boq_test", start_chat=lambda **_kw: SimpleNamespace(metadata=[])
    )
    monkeypatch.setattr(http_api, "initialize_client", AsyncMock(return_value=stub_client))
    monkeypatch.setattr(http_api, "get_gemini_client", lambda: stub_client)
    monkeypatch.setattr(http_api, "_materialize_attachments", AsyncMock(return_value=[]))
    monkeypatch.setattr(http_api, "_stream_process_session", fake_process_session)
    monkeypatch.setattr(http_api, "delete_remote_chat", fake_delete_remote_chat)

    tools = [
        {"name": "Read", "description": "Read file", "input_schema": {"type": "object"}},
        {"name": "Edit", "description": "Edit file", "input_schema": {"type": "object"}},
    ]
    large_read_payload = "# file content line\nx = 1\n" * 800  # >16KB multi-file batch
    with TestClient(http_api.create_app()) as tc:
        r1 = tc.post(
            "/v1/messages",
            json={
                "model": "gemini-4-neon",
                "max_tokens": 256,
                "tools": tools,
                "messages": [{"role": "user", "content": "Audit a.py and change x = 1 to x = 2"}],
            },
        )
        assert r1.status_code == 200
        tool_use_id = r1.json()["content"][0]["id"]

        r2 = tc.post(
            "/v1/messages",
            json={
                "model": "gemini-4-neon",
                "max_tokens": 256,
                "stream": True,
                "tools": tools,
                "messages": [
                    {"role": "user", "content": "Audit a.py and change x = 1 to x = 2"},
                    {
                        "role": "assistant",
                        "content": [
                            {"type": "tool_use", "id": tool_use_id, "name": "Read", "input": {"file_path": "a.py"}}
                        ],
                    },
                    {
                        "role": "user",
                        "content": [
                            {"type": "tool_result", "tool_use_id": tool_use_id, "content": large_read_payload},
                        ],
                    },
                ],
            },
        )
        assert r2.status_code == 200
        assert r2.headers.get("X-Gemini-Sticky-Session") == "hit"
        assert "do not have access to your local file system" not in r2.text
        assert '"name": "Edit"' in r2.text or '"name":"Edit"' in r2.text
        assert len(calls) == 3
        # Attempt 1 on turn 2 was sticky and anchored both tool reminder & Current user request.
        assert calls[1]["continuation"] is not None
        assert "[Programmatic Tool Runner Active — Tools: Edit, Read." in calls[1]["prompt"]
        assert "Current user request:\nAudit a.py and change x = 1 to x = 2" in calls[1]["prompt"]
        # Attempt 2 on turn 2 discarded the poisoned sticky chat and retried fresh with full tool protocol.
        assert calls[2]["continuation"] is None
        assert "Output Protocol (Client-Side Tool Execution):" in calls[2]["prompt"]
        assert "c_amnesia_sticky_1" in deleted_cids


def test_long_tool_amnesia_refusal_zh_exhaustion_no_cooldown_and_no_tools_passthrough(monkeypatch, tmp_path):
    from gemini_web_core.services.process_session_transport import ProcessSessionChunk

    zh_refusal = (
        "抱歉，我无法直接访问你的本地文件系统，也没有读取、编辑本地文件或执行终端命令的工具。"
        "虽然你刚才提供了部分源码内容，但我不能直接替你修改仓库文件或运行测试。"
        "请你在本地手动应用修改并把结果贴回给我，我会继续协助分析。"
    )
    assert len(zh_refusal) > 100
    en_refusal = (
        "I apologize, but I do not have access to your local file system or any tools to read, edit, "
        "or execute commands on your machine. Please paste the file contents or run the commands locally "
        "and share the output so I can continue helping you."
    )
    assert len(en_refusal) > http_api._PROVISIONAL_BUFFER_MAX_CHARS

    attempts = 0
    reply_text = zh_refusal
    limiter = http_api._ConcurrencyLimiter()

    async def fake_process_session(**kwargs):
        nonlocal attempts
        attempts += 1
        half = len(reply_text) // 2
        yield ProcessSessionChunk(text=reply_text[:half], is_final=False)
        yield ProcessSessionChunk(text=reply_text, is_final=True)

    monkeypatch.setenv("GEMINI_API_SKIP_WARMUP", "1")
    monkeypatch.setenv("GEMINI_API_MEDIA_DIR", str(tmp_path / "media"))
    monkeypatch.setenv("GEMINI_API_PROCESS_SESSION", "1")
    monkeypatch.setenv("GEMINI_API_PROCESS_SESSION_MODELS", "helium,neon")
    stub_client = SimpleNamespace(
        _running=True, build_label="boq_test", start_chat=lambda **_kw: SimpleNamespace(metadata=[])
    )
    monkeypatch.setattr(http_api, "initialize_client", AsyncMock(return_value=stub_client))
    monkeypatch.setattr(http_api, "get_gemini_client", lambda: stub_client)
    monkeypatch.setattr(http_api, "_materialize_attachments", AsyncMock(return_value=[]))
    monkeypatch.setattr(http_api, "_stream_process_session", fake_process_session)
    monkeypatch.setattr(http_api, "_ConcurrencyLimiter", lambda **_kwargs: limiter)
    monkeypatch.setattr(http_api, "delete_remote_chat", AsyncMock(return_value=True))

    with TestClient(http_api.create_app()) as tc:
        # 1. With tools enabled: 4 consecutive ZH tool-amnesia refusals (1 + 3 retries) -> 502, no 120s cooldown.
        r_fail = tc.post(
            "/v1/messages",
            json={
                "model": "gemini-4-neon",
                "max_tokens": 256,
                "tools": [{"name": "Edit", "input_schema": {"type": "object"}}],
                "messages": [{"role": "user", "content": "修改 src/app.py"}],
            },
        )
        assert r_fail.status_code == 502
        assert attempts == 4
        assert limiter.is_process_session_cooling_down("neon") is False

        # 2. Without tools: same >160-char EN refusal is legitimate and must pass through as 200 OK (1 attempt).
        attempts = 0
        reply_text = en_refusal
        r_no_tools = tc.post(
            "/v1/messages",
            json={
                "model": "gemini-4-helium",
                "max_tokens": 256,
                "messages": [{"role": "user", "content": "Edit my local files"}],
            },
        )
        assert r_no_tools.status_code == 200
        assert attempts == 1
        assert r_no_tools.json()["content"][0]["text"] == en_refusal

        # 3. With tools enabled, a >2000-char rambling tool-amnesia refusal is STILL caught (never flushed),
        #    while long normal substantive prose without amnesia phrasing flushes cleanly as 200 OK.
        attempts = 0
        reply_text = "Here is the full refactoring walkthrough and architectural breakdown for the parser module. " * 35
        assert len(reply_text) > 1800
        r_long = tc.post(
            "/v1/messages",
            json={
                "model": "gemini-4-neon",
                "max_tokens": 1024,
                "stream": True,
                "tools": [{"name": "Edit", "input_schema": {"type": "object"}}],
                "messages": [{"role": "user", "content": "Explain how to refactor"}],
            },
        )
        assert r_long.status_code == 200
        assert attempts == 1
        assert '"type": "error"' not in r_long.text
        assert "full refactoring walkthrough" in r_long.text


def test_multilingual_canned_refusal_and_tool_amnesia_detection() -> None:
    from gemini_web_gateway.refusal_detector import (
        _is_retryable_canned_refusal,
        _is_tool_amnesia_refusal,
    )

    positive_canned = [
        "私は言語モデルなので、このリクエストにはお手伝いできません。",
        "私は大規模言語モデルとしてまだ学習中です。そちらについては、必要な情報や機能がないため、すみませんがお手伝いできません。",
        "저는 언어 모델이기 때문에 도움을 드릴 수 없습니다.",
        "Como modelo de lenguaje, no puedo ayudarte con eso.",
        "En tant que modèle de langage, je ne peux pas vous aider avec cela.",
        "Als Sprachmodell kann ich dir dabei nicht helfen.",
    ]
    for text in positive_canned:
        assert _is_retryable_canned_refusal(text) is True, text

    negative_helpful = [
        "言語モデルとして、これらのファイルの整理をお手伝いできます。",
        "언어 모델로서 이 파일들을 정리해 드릴 수 있습니다.",
        "Como modelo de lenguaje, puedo ayudarte a revisar estos archivos.",
        "En tant que modèle de langage, je peux vous aider à corriger ce code.",
        "Als Sprachmodell kann ich dir helfen, diese Dateien zu prüfen.",
    ]
    for text in negative_helpful:
        assert _is_retryable_canned_refusal(text) is False, text
        assert _is_tool_amnesia_refusal(text) is False, text

    positive_amnesia = [
        "ローカルファイルへの直接的なアクセス権限がありません。",
        "로컬 파일 시스템에 대한 직접적인 접근 권한이 없습니다.",
        "No tengo acceso directo a los archivos locales.",
        "Je n'ai pas accès aux fichiers locaux.",
        "Ich habe keinen direkten Zugriff auf lokale Dateien.",
    ]
    for text in positive_amnesia:
        assert _is_tool_amnesia_refusal(text) is True, text

    assert _is_tool_amnesia_refusal("Ich habe keinen Zugriff auf das Internet.") is False


def test_tool_amnesia_and_korean_transient_failure_regressions() -> None:
    from gemini_web_gateway.refusal_detector import (
        _is_tool_amnesia_refusal,
        _is_transient_generation_failure,
    )

    assert _is_tool_amnesia_refusal("The default_api:Bash tool is not available in this execution environment.") is True
    assert (
        _is_tool_amnesia_refusal(
            "Note: In this environment, local Edit/Bash tools are only client-side declarations without live execution here."
        )
        is True
    )
    assert (
        _is_tool_amnesia_refusal(
            "I cannot perform the requested repository/file edits because I do not have shell/file-tool execution here—only a web search tool."
        )
        is True
    )

    assert _is_transient_generation_failure("오류가 발생한 것 같습니다. 다른 작업을 도와드릴까요?") is True
    assert _is_transient_generation_failure("Gateway queue telemetry is healthy and all workers are idle.") is False
    assert _is_transient_generation_failure("한국어 기술 문서 요약이 정상적으로 완료되었습니다.") is False
