# Changelog

## 0.1.40 (2026-12-26)

- **Account-Scoped `/v1/quota` TTL Cache, Single-Flight Coalescing & Cooldown Shield (`routes_gateway.py`):**
  - Cache successful `/v1/quota` responses per active account (default `60s`, configurable via `GEMINI_API_QUOTA_CACHE_SECONDS`, bypassable via `?refresh=1` when not rate-limited) and coalesce concurrent polls through a single-flight lock so Studio's 15s polling reduces upstream `GET_USAGE_INFO` traffic by 75%.
  - Skip upstream quota probes completely while `ClientManager.is_rate_limited()` or `limiter.abuse_pause_remaining() > 0` (returning same-account stale cached quota or `503` with `rate_limited: true`), pass `wait_on_cooldown=False` when supported, and fall back to same-account cached quota on upstream rate-limit errors.

## 0.1.39 (2026-12-26)

- **Multi-Object `<tool_call>` Recovery (`stream_filter.py`):**
  - Parse multi-object NDJSON (`{...}\n{...}`) and JSON arrays (`[{...}, {...}]`) emitted inside a single `<tool_call>...</tool_call>` block (fixing dropped parallel `Edit`/`Read` calls) and strip leaked trailing `<STOP_AFTER_TOOL_USE>` tags right after parsed tool calls.
- **Plain-Text vs Native Function-Call Clarity (`tool_protocol.py`, `stream_outcome.py`):**
  - Clarified within compact prompt budgets that `<tool_call>` blocks must be written as plain text (one JSON object per block) and never invoked via Gemini's server-side native function-calling registry (which returns `INVALID_ARGUMENT`).
- **Native-Runtime Refusal Detection & Late Sticky Eviction (`refusal_detector.py`, `stream_runner.py`):**
  - Detect verbatim Google server `function call(s) are invalid and do not exist`, Chinese `INVALID_ARGUMENT` / `NotebookLM` + `retriever` runtime leaks, and past-tense file-editing tool unavailability; evict poisoned sticky chats when late tool amnesia appears after provisional stream flush.

## 0.1.38 (2026-12-26)

- **Real-Time TTFT Telemetry (`telemetry.py`, `stream_runner.py`, `stream_outcome.py`):**
  - Track `ttft_ms` (time-to-first-token relative to execution start) on every `RequestRecord` and expose `avg_ttft_ms` in `/v1/gateway/stats` (`totals` and `by_model`) while remaining 100% backward-compatible.
- **Anti-Overfit Structural Tool-Call Recovery (`stream_filter.py`, `refusal_detector.py`):**
  - Rolled back sentence-specific refusal regexes in `refusal_detector.py` and added streaming structural fallback recovery in `_StreamTagFilter` for standalone fenced JSON tool calls and leaked `call:default_api:<allowed_tool>{...}` calls strictly gated on `allowed_tools` without hijacking prose code blocks.
- **GEO Discoverability (`llms.txt`, `README.md`):**
  - Added root `llms.txt`, Protocol Support Matrix, and FAQ for AI search & coding agent discovery.

## 0.1.37 (2026-12-25)

- **Forced `tool_choice` Enforcement & Tier-Aware Model Discovery (`routes_responses.py`, `responses_protocol.py`, `responses_stream.py`, `routes_gateway.py`, `models_catalog.py`):**
  - Split `routes_responses.py` into focused `responses_protocol.py` + `responses_stream.py` modules, added protocol-level `require_tool_call` retry when `tool_choice` is required/named, and exposed subscription `account_tier` on `/health` with tier-filtered `/v1/models`.

## 0.1.36 (2026-12-25)

- **Codex Desktop / CLI Model Picker Discovery (`routes_gateway.py`):**
  - Return Codex's `{"models": [...]}` catalog schema (`slug`, `display_name`, `visibility: "list"`, `supported_reasoning_levels`, `context_window`, `priority`) when `client_version` is passed to `GET /v1/models` or `GET /models`, while preserving standard OpenAI `{"object": "list", "data": [...]}` for all other clients.

## 0.1.35 (2026-12-25)

- **OpenAI Responses API & Root-Path Route Aliases (`routes_responses.py`, `routes_inference.py`, `routes_openai.py`, `routes_anthropic.py`, `routes_gateway.py`, `routes_images.py`, `cli.py`):**
  - Add `POST /v1/responses` and `POST /responses` implementing OpenAI Responses API non-streaming JSON and streaming SSE (`response.created`, `response.in_progress`, reasoning summary, `response.output_text.*`, `response.function_call_arguments.*`, `response.completed`, `response.failed`) with `_iter_with_keepalive` and full `function_call` / `function_call_output` round-tripping.
  - Add root-path route aliases for `/chat/completions`, `/messages`, `/messages/count_tokens`, `/models`, `/models/{model_id:path}`, `/images/generations`, and `/images/edits`.
  - Update CLI startup banner to advertise `/v1/responses` and `/responses`.

## 0.1.34 (2026-12-21)

- **Account Abuse Circuit-Breaker & Traffic Smoothing (`concurrency.py`, `stream_runner.py`, `stream_outcome.py`, `routes_gateway.py`, `cli.py`):**
  - Add a hard circuit-breaker (`_AccountAbusePausedError` -> HTTP 503 with `Retry-After` and `x-should-retry: false`) that immediately pauses gateway traffic for 30 minutes when Google reports a non-clean `_abuse_status` (or 5 minutes after 3 consecutive upstream `403`/`429`/temporary-block responses), surfacing `account_abuse_guard` and degraded reasons on `/health`.
  - Add lightweight randomized launch jitter (150–650ms default, configurable via `GEMINI_API_REQUEST_JITTER_MS`) and adaptive soft-refusal (`canned_refusal`) jittered backoff + burst pacing without altering configured concurrency limits.
  - Set `GEMINI_API_FRESH_INIT=1` on gateway startup so the long-running daemon always performs a fresh `abuse_status` check while short-lived CLI processes reuse `gemini-web-core`'s 10-minute bootstrap cache.

## 0.1.33 (2026-12-21)

- **Slim Down Gateway Tool Prompts (`tool_protocol.py`, `stream_outcome.py`):**
  - Cut `_format_tools_instructions`, `_format_sticky_tool_reminder`, and `format_tool_amnesia_retry_anchor` prompt boilerplate by >55% (removing redundant per-turn prose while keeping the core `<tool_call>` protocol and relying on zero-token runtime guards for action-card retry, sticky eviction, and `<TemplateWidget>` filtering).

## 0.1.32 (2026-12-21)

- **Refine Anti-Extension Prompt Phrasing & Backticked `<tool_call>` Guard (`tool_protocol.py`, `stream_outcome.py`, `refusal_detector.py`):**
  - Replace ALL-CAPS prohibition phrasing in tool prompts with neutral, cooperative instructions so Gemini's prompt-injection filter does not refuse `<tool_call>` emission while still preventing `retriever:expand_tools` / NotebookLM creation.
  - Ignore inline backticked `` `<tool_call>` `` mentions in `_is_truncated_unclosed_tool_call` so refusal text discussing `<tool_call>` is not misclassified as a truncated tool call or given a `processSession` cooldown.

## 0.1.31 (2026-12-21)

- **Prevent Gemini Web Server-Side NotebookLM & Extension Leaks (`tool_protocol.py`, `refusal_detector.py`, `stream_filter.py`, `stream_outcome.py`, `stream_runner.py`):**
  - Strengthen tool bridge, sticky reminder, and tool-amnesia retry prompts to unconditionally forbid `retriever:expand_tools`, `retriever:expand_skills`, Google NotebookLM mutations, Google Workspace apps, `<TemplateWidget>`, and confirmation action cards for any purpose (clarifying that client-side `NotebookEdit` targets local `.ipynb` files via `<tool_call>`, never Google NotebookLM).
  - Detect unquoted Gemini native confirmation action-card replies (`googleusercontent.com/action_card_content/<uuid>`) as retryable native-tool drift (ignoring code fences and backticked literals) so the gateway retries fresh instead of returning broken confirmation cards or poisoning sticky sessions.
  - Evict sticky server-side chats whenever a completed reply leaks an unquoted `gemini.google.com/notebook/<uuid>` or native action card URL, and strip `<TemplateWidget>...</TemplateWidget>` UI tags outside markdown code blocks in `_StreamTagFilter`.

## 0.1.30 (2026-12-20)

- **Accurate CJK & Thinking Token Estimation (`tool_protocol.py`, `routes_anthropic.py`, `routes_openai.py`, `stream_outcome.py`, `stream_runner.py`):**
  - Weight non-ASCII/CJK characters at ~1.25 tokens/char while preserving ~4 chars/token for ASCII (`_estimate_tokens`), and include both tool names and CJK-weighted JSON arguments (`_estimate_tool_call_tokens`).
  - Include thinking/reasoning tokens in Anthropic streaming & non-streaming `usage.output_tokens`, OpenAI streaming (`include_usage=True`) & non-streaming `usage.completion_tokens` (plus `completion_tokens_details.reasoning_tokens`), and internal gateway telemetry `output_tokens_est`.

## 0.1.29 (2026-12-20)

- **Sticky Prompt-Cache & Latency Optimizations (Zero Concurrency Changes):**
  - **Additive-tool sticky matching (`sticky_store.py`, `stream_prompt_prep.py`, `stream_runner.py`):** Preserve sticky server-chat hits when clients add new tools mid-session (e.g. Claude Code `ToolSearch`), injecting only `Newly available tools for this session:` in the delta prompt while strictly missing if tools are removed or modified; track multi-branch base entries and raise per-chat checkpoints from `4` to `8`.
  - **Volatile header normalization & tool signature caching (`tool_protocol.py`, `protocol.py`):** Strip volatile `x-anthropic-billing-header` and `claude-mem` observer-outage counter lines when computing sticky hashes, and memoize `_format_tool_signature_from_json` (`lru_cache(256)`).
  - **Lazy `fresh_prompt` & non-blocking remote chat cleanup:** Skip building full multi-turn `fresh_prompt` strings on sticky hits unless `retry_fresh` fires, and dispatch remote chat cleanup via tracked background tasks (with bounded shutdown drain) instead of blocking the request hot path.
- **Refusal Hardening & Modular Stream Split:**
  - Harden `refusal_detector.py` against `claude-mem` outage echoes and `default_api:*` tool-amnesia phrases, and split `stream_helpers.py` / `stream_policy.py` into `stream_prompt_prep.py` and `stream_outcome.py`.

## 0.1.28 (2026-12-19)

- **P0 — Stop 3× repeated upstream error leaks after tool emission & harden sticky-chat eviction:**
  - In `http_api.py`, never overwrite `ps_last_text` with a post-emission transient failure frame (which previously let subsequent identical cumulative error frames bypass the guard, flip `StreamTextAccumulator` to `DELTA` mode, and leak `"I seem to be encountering an error..."` × 3 to Claude Code). Suppress all post-emission transient error frames and trailing error suffixes (`_strip_transient_generation_failure_suffix`), log a warning, and evict the poisoned sticky chat so the next turn starts fresh.
  - Extend `_is_transient_generation_failure()` to recognize 1..N repeated error phrases even when preceded by a stray orphan `</tool_call>` or an unparsed malformed `<tool_call>...</tool_call>` block, triggering confirmed-failure sticky eviction and fresh retry with accurate `retry_count`/`retry_reason` telemetry.
- **P1 — Recover orphan missing-open-tag `</tool_call>` blocks without prose/code false positives:**
  - In `_StreamTagFilter`, recover `{"name": "<allowed_tool>", ...}\n</tool_call>` when the opening `<tool_call>` tag was omitted (and strip stray duplicate closing `</tool_call>` tags immediately following a parsed tool call), while tracking markdown fenced code blocks (` ``` ` / `~~~`) so code examples and ordinary JSON prose are never altered.
- **P1 — Gateway runtime hygiene:**
  - Report `"mac_app_ax_backend": "disabled"` on `/health` when `mac_app_approvals_enabled` is `false` instead of falsely advertising `"cua-driver"`.
  - Add launchd-safe copy-truncate log rotation (`rotate_gateway_log_if_needed`, 5 MiB default cap, 2 backups, configurable via `GEMINI_API_LOG_MAX_BYTES`) at CLI startup and in the periodic sweep loop.

## 0.1.27 (2026-12-19)

- Control Plane v1.1 telemetry & observability: add optional `retry_count` and `retry_reason` fields on `RequestRecord` (`GET /v1/gateway/requests`) and `tool_amnesia_retries` / `canned_refusal_retries` counters on `GET /v1/gateway/stats` (`totals` and `by_model`), preserving full backwards compatibility.
- Align `/health` `status="degraded"` with a closed `degraded_reasons` enum (`queue_wait_high`, `request_slow`, `auth_expired`, `auth_missing`) whenever `auth_status` is not `ok`/`ready`.
- Canonicalize `_MODEL_BASE_ALIASES` (`hydrogen -> helium`, `argon -> carbon`, etc.) in `GET /v1/gateway/requests?model=...` filtering, and expose live effective `model_concurrency_limits` in `GET`/`PATCH /v1/gateway/config`.

## 0.1.26 (2026-12-19)

- Harden `gemini-web-gateway` against >160-char EN/ZH tool-amnesia refusals (e.g., model claiming local file-system/shell tools are unavailable after large multi-file `Read` batches): add `_is_tool_amnesia_refusal` (up to `1600`-char ceiling, `420`-char opening lead window, fenced/unclosed code-block stripping, and inline-quote exclusion) and `_should_hold_provisional_buffer(..., has_tools=...)` (`320`-char scan window on tool-enabled turns, unchanged `160`-char flush on non-tool turns).
- Retry confirmed tool-amnesia refusals fresh on `/v1/processSession` (up to 2 attempts, evicting the poisoned sticky chat, without triggering the `120s` per-model lane cooldown) and log `Retrying tool_amnesia fresh ...` for Studio `LogTailer` classification.
- Re-anchor `Current user request:` alongside `_format_sticky_tool_reminder` on large inline sticky `[tool_result:...]` batches (`>= 16_000` bytes), and keep `_format_sticky_tool_reminder` as fallback on spilled prompts when `tools_bridge` is empty.

## 0.1.25 (2026-12-19)

- Adapt gateway model discovery, `/v1/models`, and default routes to **Gemini 4 Helium** (`gemini-4-helium`, upstream ID `56fdd199312815e2`, localized `gemini-氦`), replacing `gemini-4-hydrogen` in-place to match live Gemini Web.
- Preserve full backwards compatibility for legacy `hydrogen` / `gemini-4-hydrogen` / `gemini-hydrogen` / `4 hydrogen` / `氢` aliases (resolved cleanly to `helium` / `gemini-4-helium`).

## 0.1.24 (2026-12-19)

- Fix sticky-turn tool amnesia on multi-turn `[tool_result:...]` continuations: always append the compact client-parser tool reminder (`_format_sticky_tool_reminder`) on sticky hits when `allowed_tools` is non-empty, preventing Gemini Web from forgetting client-side `<tool_call>` tools after large file reads or bash outputs.
- Upgrade fresh canned-refusal retries on `/v1/processSession` from 1 attempt to up to 2 attempts (`1.5s` then `2.5s` backoff, still without triggering the `120s` per-model lane cooldown), targeting the remaining double-consecutive canned refusals observed across 3,801 live requests.
- Extend `_CANNED_REFUSAL_RE` to cover short standalone English language-model/text-AI refusals and `"请恕我爱莫能助"` variants (still strictly gated by `_PROVISIONAL_BUFFER_MAX_CHARS = 160` so normal prose is unaffected).

## 0.1.23 (2026-12-19)

- Drop transient upstream error text (e.g. repeated `"I encountered an error doing what you asked. Could you try again?"`) held in the provisional buffer when Google's internal retry recovers and emits a valid `<tool_call>`, preventing corrupted assistant turn histories on `gemini-4-neon`.
- Retry confirmed canned refusals (`_is_retryable_canned_refusal`) once fresh (`1.5s` backoff) on `/v1/processSession` before returning HTTP `502`, without triggering the `120s` per-model lane cooldown on exhaustion.
- Extend `_StreamTagFilter._SELF_LINK_RE` to also unwrap half-bracketed Gemini Web URL auto-links (`http://...](http://...)`) inside tool-call arguments.

## 0.1.22 (2026-12-18)

- Fix truncated repeated Google upstream error strings (e.g. two full `"I'm having a hard time fulfilling your request..."` copies followed by a cut-off `"I'm having a hard"` tail) bypassing `_is_transient_generation_failure()` and leaking to clients.
- Harden `_StreamTagFilter` to recognize `[tool_call]`/`[/tool_call]` bracketed tags alongside `<tool_call>`/`</tool_call>` and cleanly recover consecutive tool calls even when the first `<tool_call>` omits its closing tag before the next call starts.
- Log every non-200 gateway error via `gateway_request_error` (not only requests exceeding `_SLOW_ELAPSED_WARNING_MS`) so fast upstream failures are always observable in `gemini-web-api.log`.
- Pair with `gemini-web-core 0.1.20` pre-dispatch `InitProto` / TLS connect retries.

## 0.1.21 (2026-12-18)

- Prevent repeated upstream transient error replies (e.g. `"I seem to be encountering an error. Can I try something else for you?"` repeated past `_PROVISIONAL_BUFFER_MAX_CHARS = 160`) from flushing downstream before retry detection by guarding provisional buffer flushes with `_is_transient_failure_prefix()`.
- Strengthen `_format_sticky_tool_reminder()` with the explicit client-execution honesty clarification so multi-turn agent sessions after `[tool_result]` turns stay locked into `<tool_call>` mode.
- Pair with `gemini-web-core 0.1.19` resilient `processSession` handshake retries.

## 0.1.20 (2026-12-18)

- Fix intermittent tool-calling refusals on `gemini-4-neon` (both inline `/v1/processSession` and `message.txt`-spilled sessions) by replacing bracketed `[System Instructions]` / `[Local Client Tools Bridge]` headers with natural `Session Context:` and honest top-level `Output Protocol (Client-Side Tool Execution):` framing that clarifies `<tool_call>` blocks are structured requests parsed and executed by the caller's local client rather than model-side claims of shell access.
- Inject concise client-parser tool reminders on non-spilled fresh turns and multi-turn sticky follow-ups (`split_idx >= 2`), preventing tool-protocol drift across turns.

## 0.1.19 (2026-12-18)

- Add OpenAI-compatible `POST /v1/images/edits` (supporting both `multipart/form-data` with `image`/`image[]` uploads and JSON base64/data-URL payloads, up to 10 images) routed through Gemini Web image Mode `14` (`client.image_generation_scope(...)`, **Nano Banana 3**) with `size`, `aspect_ratio`, `resolution` (`1K`/`2K`), `output_format` (`image`/`gif`), and `response_format` (`url`/`b64_json`).
- Require `gemini-web-core>=0.1.18,<0.2`.

## 0.1.18 (2026-12-18)

- Upgrade `POST /v1/images/generations` to execute inside `client.image_generation_scope(...)` (Gemini Web image Mode `14`) instead of plain text chat, mapping `size`, `aspect_ratio` (`1:1`, `9:16`, `3:4`, `4:3`, `16:9`), `resolution` (`1K`/`2K`), and `output_format` (`image`/`gif`) directly to live Web companion options while enforcing GIF mutual-exclusion rules with HTTP `400`.
- Sniff actual image bytes in `_save_generated_images()` so GIF/PNG/JPEG/WebP responses keep their true file extensions (`.gif`, `.png`, `.jpg`, `.webp`).
- Require `gemini-web-core>=0.1.17,<0.2`.

## 0.1.17 (2026-12-18)

- Remove official Gemini API model catalog exposure (`include_api_catalog`, `api_models`, and `/v1/models/{id}` official API lookup) so `gemini-web-gateway` strictly exposes reverse-engineered Gemini Web models and live account discovery only.
- Require `gemini-web-core>=0.1.16,<0.2`.

## 0.1.16 (2026-12-17)

- Add `gemini-4-auto` (`Gemini 4 Auto`, `effort_levels: ["low"]`) to advertised Gemini Web models, expand `_MODEL_BASE_ALIASES` for `auto`/`自动`/`gemini-4-auto` and Google's Dec 15, 2026 `argon`/`gemini-4-argon` -> `carbon` migration, and route `auto` cleanly over non-heavy open `/v1/processSession` slots.
- Add live model catalog discovery via `build_live_advertised_models(client)` in `GET /v1/models` and `GET /v1/models/{model_id:path}` (without triggering blocking client initialization), automatically exposing newly discovered Gemini Web models alongside canonical families.
- Expose the Dec 2026 official Gemini API catalog via `GET /v1/models?include_api_catalog=true`, `GET /v1/models/{model_id:path}` fallback (e.g., `gemini-nano-banana-3`, `lyria-4`, `gemini-decision-2`), and a new `GET /v1/gateway/catalog` endpoint returning `web_models`, `api_models`, and `deprecated_migrations`.
- Require `gemini-web-core>=0.1.15,<0.2`.

## 0.1.15 (2026-12-17)

- Fix permanent sticky-fence wedging in `StickyChatStore`: add a configurable TTL (`GEMINI_API_UNCERTAIN_FENCE_TTL_SECONDS`, default `60s`) to `_uncertain_requests` and `_uncertain_cids` so immediate SDK retries remain blocked while later user/cron turns recover cleanly instead of failing with `0ms` HTTP 502 forever, evict poisoned checkpoints on fence expiry, prune `_spilled_cids`, refcount `acquire_cid_lock()`, and emit rate-limited warning logs on fence hits.
- Fix infinite loop (100% CPU hang / OOM) in `_StreamTagFilter` on inputs like `<followup_notes>hi`, `<followup` at EOF, `<tool_call_id>123`, and `<tool_call` at EOF.
- Fix unstarted async-generator resource leak on early SSE client disconnects via `_StreamLease` so `await events.aclose()` always cancels queued tickets and releases `_HttpChatCleanupLease` even before the first `next()`.
- Fix double `GatewayTelemetry` error recording on failed non-streaming `/v1/messages` and `/v1/chat/completions` calls, and stop `slot_id > 0` from resetting the freshly refreshed client after `try_auto_refresh_auth()`.
- Harden security and input validation: restrict default CORS policy to localhost origins (`http(s)://127.0.0.1:*`, `localhost:*`, `[::1]:*`; explicit `GEMINI_API_CORS_ORIGINS="*"` still supported), reject `NaN`/`Inf` `queue_timeout_seconds` in `PATCH /v1/gateway/config`, reject lone UTF-16 surrogates with HTTP 400 (plus `surrogatepass` in `_sha256_text`), ignore boolean `max_tokens`/`max_completion_tokens`, cap base64 attachments at 50 MiB, and include `"type": "error"` on Anthropic empty-messages HTTP 400 responses.
- Require `gemini-web-core>=0.1.14,<0.2` and `gemini-auto-approver>=0.1.7,<0.2`.

## 0.1.14 (2026-12-17)

- Unlock safe higher concurrency across all Gemini 4 models on `/v1/processSession`: raise default `max_concurrency` from `2` to `6`, decouple fileless `carbon` and `neon` from the legacy `StreamGenerate` `Semaphore(1)` into independent per-model lanes (`hydrogen`: up to `max_concurrency`, `neon`: `GEMINI_API_NEON_CONCURRENCY` default `3`, `carbon`: `GEMINI_API_CARBON_CONCURRENCY` default `2`), and remove `_reinit_lock` from healthy hot-path `acquire_slot_client()` calls.
- Fix P0 permanent slot and semaphore deadlock in `_await_or_disconnect()` by releasing permits / returning slots via `on_cancel_result` if acquisition completes right as a client disconnect triggers cancellation.
- Fix P1 streaming generator / queue leaks: wrap `events` with `aclosing()` inside `_iter_with_keepalive._producer()` and cover the very first SSE `yield` with `try/finally: await events.aclose()`, make `cancel_reservation()` idempotent, and check disconnects while waiting on `StickyChatStore.request_scope()` and `acquire_cid_lock()`.
- Fix auth & sticky lifecycle bugs: allow `ProcessSessionAuthError` (HTTP `401`/`403`) to trigger one pre-emission `try_auto_refresh_auth()`, stop `ProcessSessionContinuationRejectedError` from triggering destructive auth refresh / client reset, prevent `StickyChatStore.record()` from deleting a re-recorded active `cid`, bound `_uncertain_cids`, include `queued > 0` in `register_active_request_probe`, return HTTP `400` on malformed JSON, and record pre-stream failures + accurate `wait_ms`/Anthropic error codes in `GatewayTelemetry`.
- Require `gemini-web-core>=0.1.12,<0.2` and `gemini-auto-approver>=0.1.5,<0.2`.

## 0.1.13 (2026-12-16)

- Expose live runtime controls for Web conversation auto-approval (`web_task_approvals_enabled` and `task_prefer_conversation_allow`) in `GET/PATCH /v1/gateway/config`, dynamically starting or stopping the background `watch_web_task_approvals()` task without restarting the gateway.
- Surface live `web_task_approvals` telemetry (`last_scan_at`, `active_tasks`, `approved_total`, `recent_approvals`, `last_error`, `watcher_running`) on `/health` and `/v1/gateway/stats`.
- Require `gemini-web-core>=0.1.11,<0.2` and `gemini-auto-approver>=0.1.4,<0.2`.

## 0.1.12 (2026-12-16)

- Unlock true concurrent fileless `/v1/processSession` execution for `neon` up to the configured `max_concurrency` (default `2`), keeping only `carbon`, legacy `StreamGenerate`, and file-upload lanes strictly serialized (`Semaphore(1)`) per live multi-round concurrency verification (`2x neon` and `2x neon + 1x carbon` pass cleanly once `gemini-web-core 0.1.10` fixes Chrome CORS headers and `X-Server-Token` parsing, while `2x carbon` and `4x neon` bursts still hit upstream throttling).
- Expand `_CANNED_REFUSAL_RE` to recognize `"我是一个文本 AI..."` / `"我是一个语言模型..."` variants alongside `"我只是一个语言模型..."`.
- Require `gemini-web-core>=0.1.10,<0.2`.

## 0.1.11 (2026-12-16)

- Replace Starlette `BaseHTTPMiddleware` in `_GatewayAuthMiddleware` with a pure ASGI middleware so `uvicorn` immediately propagates `http.disconnect` to `request.is_disconnected()`, making queued and non-streaming client-disconnect cancellation work live in ~1s.

## 0.1.10 (2026-12-16)

- Prevent queue starvation and ghost slot hogging under serialized heavy-model (`neon`/`carbon`) traffic:
  - Detect client disconnects (`request.is_disconnected()`) while waiting in `_ConcurrencyLimiter.slot(...)`, during retry backoffs, and during non-streaming requests (`stream=false`), immediately cancelling abandoned requests so they release the heavy-model semaphore instead of running zombie retries.
  - Cap confirmed-failure retries from 3 retries (4 attempts) to 2 retries (3 attempts) and enforce a shared total retry execution budget (`GEMINI_API_TOTAL_RETRY_BUDGET_SECONDS`, default `max(240s, upstream_timeout)`) so one failing request can no longer hold the serialized heavy-model lane for 800s+.
  - Preserve `endpoint` and `thinking_level` on retried queue tickets in `GET /v1/gateway/queue`.
- Close timeout/cancellation observability blind spots:
  - Record `asyncio.CancelledError` as `status="error"`, `error_type="client_cancelled"`, `error_code="499"` in `/v1/gateway/stats` & `/v1/gateway/requests` and emit `WARNING` logs (`gateway_request_cancelled`).
  - Emit `gateway_slow_request` `WARNING` logs whenever `wait_ms >= 60s` or `elapsed_ms >= 180s`.
  - Expose `oldest_running_ms`, `oldest_queued_ms`, and `degraded_reasons` on `/health` and `/v1/gateway/queue` (switching `/health` `status` to `"degraded"` when queued wait `>= 120s` or running turn `>= 240s`).

## 0.1.9 (2026-12-15)

- Add local Control Plane endpoints for desktop apps, dashboards, and community Web/TUI clients:
  - `GET /v1/gateway/queue`: live snapshot of currently running and queued requests with wait/elapsed timings.
  - `GET /v1/gateway/config` and `PATCH /v1/gateway/config`: dynamically inspect and adjust `max_concurrency` (`1..16`), `max_queue` (`null` for unbounded or `0..1000`), and `queue_timeout_seconds` at runtime without restarting or interrupting in-flight requests.
  - `GET /v1/gateway/stats` and `GET /v1/gateway/requests`: aggregate + per-model usage counters and a sanitized in-memory ring buffer of recent requests (zero prompt/response content).
- Include sanitized `reason=` snippets on `Retrying confirmed Chat generation failure` and `Chat retries exhausted` warning logs for faster upstream diagnostics.

## 0.1.8 (2026-12-14)

- Unwrap Gemini Web verbatim self-linkification (`[https://...](https://...)`) recursively inside parsed `<tool_call>` JSON string arguments while preserving genuine markdown links (`[Label](url)`).
- Catch repeated transient error sentences (`I seem to be encountering an error...` × N) and mid-stream truncated unclosed `<tool_call>` blocks before downstream flush so `/v1/processSession` cleanly discards and retries them instead of leaking broken `<tool_call>` text.
- Keep `[Local Client Tools Bridge]` and sticky tool reminders free of `"ignore ..."` wording so Gemini 4's prompt-injection classifier is never triggered on short prompts.

## 0.1.7 (2026-12-14)

- Handle full-candidate replacement on `/v1/processSession` cleanly before downstream emission: when upstream aborts a buffered `<tool_call>` and replaces it with a transient error (e.g. `"I seem to be encountering an error..."` repeated across frames) or a full rewrite, reset the buffered partial state instead of splicing the replacement onto the truncated `<tool_call>`, enabling automatic retry on transient errors and clean output on rewrites.
- Recognize `"I'm having a hard time fulfilling your request. Can I help you with something else instead?"` as a retryable transient generation failure.
- Clarify in `[Local Client Tools Bridge]` that text-based `<tool_call>` blocks have no call-count cap and are unaffected by built-in web/sandbox `'0 remaining tool calls'` counters.

## 0.1.6 (2026-12-14)

- Automatically recover from silent `/v1/processSession` continuation rejection (`ProcessSessionContinuationRejectedError`): evict the dead sticky session, clean up the orphaned blank chat, attempt same-account cookie refresh if needed, and transparently retry once with the full conversation history before emitting any downstream content.

## 0.1.5 (2026-12-13)

- Extend default sticky session idle TTL from 10 minutes (`600s`) to 1 hour (`3600s`) and double LRU checkpoint capacity (`128` -> `256`) so queued and interleaved multi-agent conversations keep warm sticky sessions without premature eviction.
- Record Anthropic assistant `text` / `tool_use` blocks in exact emitted order (fixing sticky cache misses on interleaved `text` + `tool_use` turns) and strip Anthropic client `x-anthropic-billing-header:` lines from system text so per-request `cch=` hashes never bust `system_hash`.
- Resolve `gemini_web_gateway.__version__` dynamically from installed package metadata so `/health` reports the actual deployed version.

## 0.1.4 (2026-12-13)

- Increase default heavy-model (`/v1/processSession` `neon`/`carbon`) pacing from `1.0s` to `2.0s` (configurable via `GEMINI_API_PS_HEAVY_PACE_SECONDS`) to give upstream WebChannel teardown clean headroom between back-to-back turns.
- Keep normal inline sticky turns free of synthetic reminder injections (attach `[Local Client Tools Bridge Active]` only when a session actually spilled to `message.txt`), tighten `[Local Client Tools Bridge]` runtime instructions, and preserve fuller multi-line tool and parameter descriptions in tool signatures (`_TOOLS_BRIDGE_INLINE_MAX_BYTES = 64000`).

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
