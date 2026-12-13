# Changelog

## 0.1.3 (2026-12-13)

- Strengthen `[Local Client Tools Bridge]` instructions to explicitly explain live `<tool_call>` text-interception execution and reinforce active tool names on long (`>= 20k` cached tokens) or spilled sticky continuations across both tool-result and follow-up user turns.
- Keep HTTP gateway prompts strictly language-agnostic by removing language-steering wording from spillover and continuation wrappers.

## 0.1.2 (2026-12-13)

- Raise default native `/v1/processSession` inline thresholds (`512 KB` context-file spillover, `700 KB` inline/processSession ceiling) to avoid unnecessary `message.txt` uploads.
- Default the gateway concurrency queue (`GEMINI_API_MAX_QUEUE`) to unbounded FIFO waiting while preserving explicit integer caps, and pace back-to-back serialized heavy-model turns.
- Preserve `[Local Client Tools Bridge]` and the latest user-authored goal inline when spilling oversized conversations to `message.txt`, and anchor sticky `[tool_result:...]` continuations of spilled chats.
- Parse XML-style `<function=...><parameter=...>...</parameter></function>` tool calls, fenced JSON, stray `[cite: N]` markers, and unclosed `<tool_call>` blocks in `_StreamTagFilter`.

## 0.1.1 (2026-12-12)

- Require Core 0.1.2 and the standalone Mac approver 0.1.1 to use the shared Task approval policy.
- Show the watcher state, configured Web approvals, conversation preference and loaded Mac approver version in `/health`.
