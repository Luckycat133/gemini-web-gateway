"""Wave 3 speed & sticky-cache optimization tests (additive tools, volatile notices, lazy fresh prompt, bg cleanup)."""

from __future__ import annotations

import asyncio

from gemini_web_gateway import http_api
from gemini_web_gateway.protocol import (
    _extract_sticky_system_parts,
    _format_tools_instructions,
    _parse_message,
)
from gemini_web_gateway.sticky_store import StickyChatStore
from gemini_web_gateway.stream_prompt_prep import prepare_sticky_prompt


def test_sticky_additive_tools_hit_preserves_cache_and_injects_delta_tools() -> None:
    async def run() -> None:
        store = StickyChatStore()
        tool_read = {
            "name": "Read",
            "description": "Read a file",
            "parameters": {
                "type": "object",
                "properties": {"file_path": {"type": "string"}},
                "required": ["file_path"],
            },
        }
        tool_edit = {
            "name": "Edit",
            "description": "Edit a file",
            "parameters": {
                "type": "object",
                "properties": {"file_path": {"type": "string"}},
                "required": ["file_path"],
            },
        }
        sys_t1 = "You are a coding assistant.\n\n" + _format_tools_instructions([tool_read], None)
        sys_t2 = "You are a coding assistant.\n\n" + _format_tools_instructions([tool_read, tool_edit], None)

        h1, base1, sigs1 = _extract_sticky_system_parts(sys_t1)
        h2, base2, sigs2 = _extract_sticky_system_parts(sys_t2)
        assert h1 != h2
        assert base1 == base2 and base1 != ""
        assert set(sigs1) == {"Read"}
        assert set(sigs2) == {"Read", "Edit"}

        m1 = _parse_message({"role": "user", "content": "Inspect app.py"})
        a1 = _parse_message({"role": "assistant", "content": "Read app.py."})
        m2 = _parse_message({"role": "user", "content": "Now edit app.py"})

        await store.record(
            model="neon",
            thinking_level="high",
            system_hash=h1,
            fingerprints=[m1.fingerprint, a1.fingerprint],
            metadata=["c_0123456789abcdef", "r_1", "rc_1", "ps:tok1"],
            base_system_hash=base1,
            tool_signatures=sigs1,
        )

        # Mid-session ToolSearch adds `Edit`: must STILL hit sticky cache and surface only `Edit`!
        hit = await store.match_prefix_additive(
            model="neon",
            thinking_level="high",
            system_hash=h2,
            fingerprints=[m1.fingerprint, a1.fingerprint, m2.fingerprint],
            base_system_hash=base2,
            tool_signatures=sigs2,
        )
        assert hit is not None
        split_idx, meta, cid, added = hit
        assert split_idx == 2
        assert cid == "c_0123456789abcdef"
        assert len(added) == 1 and "Edit(" in added[0]

        # Prepare sticky prompt: fresh_prompt must be lazy (None) on hit, and delta must include `Edit`!
        fresh_prompt, prompt_text, *_ = prepare_sticky_prompt(
            store=store,
            match=hit,
            effective_system=sys_t2,
            messages=[m1, a1, m2],
            allowed_tools={"Read", "Edit"},
            large_tool_result_anchor_bytes=16000,
        )
        assert fresh_prompt is None
        assert "Newly available tools for this session:" in prompt_text
        assert "Edit(" in prompt_text
        assert "Inspect app.py" not in prompt_text

        # If a tool is REMOVED (non-additive), must NOT spuriously hit!
        sys_removed = "You are a coding assistant.\n\n" + _format_tools_instructions([tool_edit], None)
        h3, base3, sigs3 = _extract_sticky_system_parts(sys_removed)
        miss = await store.match_prefix_additive(
            model="neon",
            thinking_level="high",
            system_hash=h3,
            fingerprints=[m1.fingerprint, a1.fingerprint, m2.fingerprint],
            base_system_hash=base3,
            tool_signatures=sigs3,
        )
        assert miss is None

    asyncio.run(run())


def test_volatile_claude_mem_outage_counter_does_not_bust_sticky_system_hash() -> None:
    s1 = (
        "x-anthropic-billing-header: cc_version=2.1.1; cch=aaa\n"
        "`claude-mem` observer outage note: failed 119 times in a row\n"
        "You are a coding assistant."
    )
    s2 = (
        "x-anthropic-billing-header: cc_version=2.1.1; cch=bbb\n"
        "`claude-mem` observer outage note: failed 120 times in a row\n"
        "You are a coding assistant."
    )
    h1, _, _ = _extract_sticky_system_parts(s1)
    h2, _, _ = _extract_sticky_system_parts(s2)
    assert h1 == h2

    # Non-claude-mem instructions mentioning "failed N times in a row" must NOT collide!
    p1 = "Policy: abort if build failed 3 times in a row."
    p2 = "Policy: abort if build failed 5 times in a row."
    hp1, _, _ = _extract_sticky_system_parts(p1)
    hp2, _, _ = _extract_sticky_system_parts(p2)
    assert hp1 != hp2


def test_sticky_base_entries_survives_newer_branch_eviction() -> None:
    async def run() -> None:
        store = StickyChatStore()
        tool_read = {
            "name": "Read",
            "description": "Read a file",
            "parameters": {
                "type": "object",
                "properties": {"file_path": {"type": "string"}},
                "required": ["file_path"],
            },
        }
        tool_edit = {
            "name": "Edit",
            "description": "Edit a file",
            "parameters": {
                "type": "object",
                "properties": {"file_path": {"type": "string"}},
                "required": ["file_path"],
            },
        }
        tool_grep = {
            "name": "Grep",
            "description": "Search files",
            "parameters": {"type": "object", "properties": {"pattern": {"type": "string"}}, "required": ["pattern"]},
        }
        sys_a = "Base prompt.\n\n" + _format_tools_instructions([tool_read], None)
        sys_b = "Base prompt.\n\n" + _format_tools_instructions([tool_read, tool_edit], None)
        sys_c = "Base prompt.\n\n" + _format_tools_instructions([tool_read, tool_grep], None)
        ha, base_a, sigs_a = _extract_sticky_system_parts(sys_a)
        hb, base_b, sigs_b = _extract_sticky_system_parts(sys_b)
        hc, base_c, sigs_c = _extract_sticky_system_parts(sys_c)
        assert base_a == base_b == base_c

        m1 = _parse_message({"role": "user", "content": "Start"})
        a1 = _parse_message({"role": "assistant", "content": "OK"})
        m2 = _parse_message({"role": "user", "content": "Next"})

        await store.record(
            model="neon",
            thinking_level="high",
            system_hash=ha,
            fingerprints=[m1.fingerprint, a1.fingerprint],
            metadata=["c_1111111111111111", "r_1", "rc_1", "ps:tok_a"],
            base_system_hash=base_a,
            tool_signatures=sigs_a,
        )
        await store.record(
            model="neon",
            thinking_level="high",
            system_hash=hb,
            fingerprints=[m1.fingerprint, a1.fingerprint],
            metadata=["c_2222222222222222", "r_2", "rc_2", "ps:tok_b"],
            base_system_hash=base_b,
            tool_signatures=sigs_b,
        )
        # Evict the newer branch; older valid base entry (c_1111...) must still be discoverable!
        await store.evict_chat("c_2222222222222222")
        hit = await store.match_prefix_additive(
            model="neon",
            thinking_level="high",
            system_hash=hc,
            fingerprints=[m1.fingerprint, a1.fingerprint, m2.fingerprint],
            base_system_hash=base_c,
            tool_signatures=sigs_c,
        )
        assert hit is not None
        assert hit[2] == "c_1111111111111111"
        assert len(hit[3]) == 1 and "Grep(" in hit[3][0]

    asyncio.run(run())


def test_background_cleanup_dispatch_runs_nonblocking_outside_pytest(monkeypatch) -> None:
    async def run() -> None:
        started = asyncio.Event()
        release = asyncio.Event()
        cleaned: list[str] = []

        async def slow_cleanup(cids, *, retry_delay=0.0, owner_account=None):
            started.set()
            await release.wait()
            cleaned.extend(cids)

        monkeypatch.setattr(http_api, "_cleanup_chat_ids", slow_cleanup)
        monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
        store = StickyChatStore()
        # Must return immediately without waiting for `release`!
        await asyncio.wait_for(store._dispatch_cleanup(["c_aaaaaaaaaaaaaaaa"]), timeout=0.5)
        await asyncio.wait_for(started.wait(), timeout=0.5)
        assert cleaned == []
        release.set()
        await store.drain_cleanup()
        assert cleaned == ["c_aaaaaaaaaaaaaaaa"]

    asyncio.run(run())
