# gemini-web-gateway

Local Anthropic (`/v1/messages`), OpenAI Chat (`/v1/chat/completions`), and OpenAI Responses (`/v1/responses`) HTTP gateway plus Control Plane (`http://127.0.0.1:18090`) for the Gemini Web ecosystem.

## Architecture
- `routes_anthropic.py`, `routes_openai.py`, `routes_images.py`, `routes_inference.py`: Anthropic, OpenAI Chat, image generation/editing, and inference endpoints.
- `routes_responses.py` + `responses_protocol.py` + `responses_stream.py`: Responses API endpoints (`/v1/responses`, `/responses`), input/tool normalization, and SSE item state machine.
- `routes_gateway.py` + `models_catalog.py`: Control Plane (`/health`, `/v1/gateway/*`) and `/v1/models` (OpenAI list + Codex catalog when `client_version` query param is present).
- `tool_protocol.py` + `tool_protocol_media.py` + `tool_protocol_schemas.py` / `protocol.py`: Canonical message parsing (`_parse_message`), schema compaction (`_compact_schema`), media helpers, and tool instructions.
- `refusal_detector.py` + `stream_filter.py` + `stream_filter_scanner.py` + `stream_filter_tools.py` + `stream_outcome.py`: Stream tag filtering, tool-call parsing, canned refusal & `tool_amnesia` detection, and auto-retry orchestration.
- `stream_runner.py` + `stream_runner_helpers.py`, `stream_runner_events.py` + `stream_execution.py` + `stream_execution_attempts.py` + `stream_helpers.py` + `stream_policy.py` + `stream_prompt_prep.py` + `stream_retry.py` + `stream_telemetry.py`: Streaming execution pipeline, retry policy, and telemetry.
- `sticky_store.py` + `sticky_store_helpers.py` + `concurrency.py` + `concurrency_errors.py` + `concurrency_limiter.py`: Ownership-gated sticky chat pinning/cleanup, error/disconnect helpers, and per-model concurrency lanes.

## Rules
- Reuse canonical `tool_protocol._parse_message` and `_compact_schema` across all API protocols so sticky-session prefix fingerprints stay consistent with `stream_outcome.py`.
- **System injection gate**: Keep injected system prompts concise, idiomatic, and English-only; design for both agentic IDEs and plain 1-on-1 chat across all user/UI languages without single-scenario overfitting or brittle ad-hoc patches, and verify with live multi-scenario tests before reporting done.
- Keep Codex catalog compatibility on `GET /v1/models?client_version=...` (`web_search_tool_type: "text"`, `apply_patch_tool_type: "function"`, lowest `priority` on default model) and keep Responses SSE `item_id`/`call_id` 1:1 with `response.completed`.
- Cache any dynamic regexes in `refusal_detector.py` (`@lru_cache`) — it runs on every streamed chunk during provisional buffering.
- Before restarting `com.gemini-web-mcp.gateway`, check `GET /v1/gateway/queue` so live subagent/user turns are not aborted mid-stream; after deploying, verify `~/.local/share/gemini-web-mcp/current` package versions and `GET /health`.
- Verify changes with `.venv/bin/ruff check src tests && .venv/bin/python -m pytest -q` before committing.
