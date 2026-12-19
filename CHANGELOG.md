# Changelog

All notable changes to `10xgraph` (formerly `10xscale-agentflow`) are documented here.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).
This project uses [Semantic Versioning](https://semver.org/). From `1.0.0` on, the
public API is stable: breaking changes bump the **major** version and follow the
deprecation policy below.

## Deprecation policy

Starting from this release:

- A public API is never removed without first being deprecated for at least one
  minor release. Deprecated APIs emit a `DeprecationWarning` naming the
  replacement, and keep working until removal.
- Modules that move keep a back-compat shim for at least one minor release rather
  than being deleted outright. (The `agentflow.graph` / `agentflow.state` /
  `agentflow.checkpointer` moves in an earlier release shipped with no shims and
  simply started raising `ModuleNotFoundError`; that will not happen again.)
- Breaking changes are listed under a `### Breaking` heading, with the migration.

### Versioning

From `1.0.0` on, `10xgraph`, `10xgraph-api` and `10xgraph-client` are versioned together:

- **major.minor is identical across the three packages.** `10xgraph` 1.1.x works with
  `10xgraph-api` 1.1.x and `10xgraph-client` 1.1.x.
- **Patch numbers move independently.** A patch release contains only bug or security fixes.
- **Any new feature means all three packages release the next `X.Y.0` together.** A package with
  no changes of its own ships that release as "version alignment, no changes".
- **Breaking changes need a new major version (2.0)**, and the feature they change is deprecated
  for at least one minor release first.
- The deprecated `agentflow` import alias is removed in 2.0.

---

## [Unreleased]

### Fixed
- Preserve image and audio blocks in final OpenAI Chat stream messages, and image,
  audio and video blocks in final Google GenAI stream messages.
- Resuming a run directly at a ToolNode discovers pending MCP tools without a prior model step.
- OpenAI Responses streaming: the final message carries `model`, `response_id` and `finish_reason`, as the non-stream path does.
- Anthropic streaming keeps the input and cache token counts from `message_start`, and keeps `server_tool_use` blocks and server tool results in the final message.
- Gemini inline media (images, audio, video) no longer fails with a validation error: the SDK returns raw bytes, which are now base64-encoded into the media block, on stream and non-stream paths.
- `call_llm` closes the client it creates (a caller-supplied `http_client` stays open).
- `BackgroundTaskManager.wait_for_all(timeout=...)` no longer cancels the tasks on timeout, so a slow memory write is not lost.
- `sync_data` trims its own copy of the state, not the caller's.
- `JsonFormatter` logs the masked traceback from `SecretRedactionFilter`, and LLM error events redact the run's `UserCredential`.
- Buffered publishers (Kafka, Redis, RabbitMQ) no longer lose an event that arrives while the worker stops; `close` gives up after three rounds and counts the dropped events.
- `LocalFileMediaStore.delete` takes the metadata lock, so a concurrent metadata update cannot bring the sidecar back.
- `PgVectorStore` metadata filters with a NUL character or a lone surrogate raise `FilterError` instead of a database error.
- LiveAgent: tool results from `ToolResult` are unwrapped for the model, `all_tools` gets the run config, a failed reconnect clears the active client, and `on_graph_end` runs after the final save.
- `PlanActReflectAgent` runs exactly `max_iterations` cycles (it ran one more). A second `compile()` of `SwarmAgent` no longer adds an extra TOOL node.
- Evaluation: `EvalConfig.timeout` takes effect per case (default 300 s, so a longer case now fails as timed out); `evaluate_file` attaches the trajectory collector; a `UserSimulator` scenario without goals runs all its turns; JUnit output stays valid XML with control characters.
- `tenxgraph.utils.shutdown`: a delayed signal with the default handler is re-raised instead of failing, `winerror` is read safely on Linux, and unregistering signal handlers works on the event loop.
- EXACT trajectory matching now penalizes unexpected tool calls and node visits, using
  the longer sequence length as the denominator. Existing evaluation suites may receive
  lower scores: two matching steps followed by one extra step now score 2/3 instead of 1.0.
- Evaluation now honors `EvalConfig.parallel` and `EvalConfig.max_concurrency` unless
  explicitly overridden. Configurations with `parallel=True` now run cases concurrently.
- Error callbacks that return `None` no longer discard a recovery message. The last callback
  to return a `Message` determines the recovery value.
- `PgCheckpointer` message reads, lists, deletes, and metadata updates now require a
  `user_id`, the same way state writes do. A config with only `thread_id` used to run the
  query with user isolation off.
- Timestamped evaluation reports use an eight-character run suffix to avoid overwriting
  reports created in the same second.

- Preserve interrupt-after checkpoints when a consumer closes a run stream, and emit
  exactly one terminal event for every started run, including when the stream is closed early.

### Deprecated

- `ConsolePublisher` options `format`, `include_timestamp` and `indent` emit a `DeprecationWarning` when passed. They were stored but never used. Removed in 2.0.
- `create_openai_file_search_tool` emits a `DeprecationWarning`. It ignores `file_ids` and always sends an empty `vector_store_ids`, so it does not work. Build the `file_search` tool dict with your vector store ids yourself. Removed in 2.0.
- `BaseAgent.__init__` parameters `provider`, `extra_messages`, `client`, `base_url`, `trim_context` and `tools_tags` emit a `DeprecationWarning` when a direct `BaseAgent` subclass passes them. They were accepted and ignored. `Agent` is unaffected. Removed in 2.0.
- `AgentChangedEvent` emits a `DeprecationWarning` when constructed in Python. The server never emits it; the `agent_changed` wire event stays for the TypeScript client. Removed in 2.0.
- Registering a callback for `InvocationType.INPUT_VALIDATION` emits a `DeprecationWarning`. Nothing fires that type, so the callback never runs. Removed in 2.0.

---

## [1.1.0rc2] - 2026-12-08

Core no longer keeps lists of model names. Model-specific values are now set by the
developer, so a new model release needs no framework update.

### Breaking

This release breaks the deprecation policy above on purpose. The removed values chose
behavior from model lists that went stale with every new model. Keeping them for one
more minor release would have kept those lists.

- **`reasoning_config=True` no longer turns thinking on.** A bool is deprecated (see
  Deprecated): it is ignored and treated as omitted, so no reasoning parameter is sent.
  Pass `{"effort": "medium"}` (or the effort you want) where you used `True`. Where you
  used `False`, omit it, or use the provider's own "off" value, for example
  `{"thinking_budget": 0}` on Gemini 2.5 Flash.
- **Omitting `reasoning_config` now sends nothing.** Every provider applies its own model
  default:
  - OpenAI reasoning models use their default effort. On gpt-5 that is `medium`, which
    can cost more than before.
  - Gemini thinks dynamically.
  - Claude sends no `thinking`. Opus 4.7 and 4.8 then do not think, and models that
    think by default return no thinking summary.

  Pass a dict to control this.
- **`{"effort": "low" | "medium" | "high"}` is the one key that works on every
  provider.** It maps as follows:
  - OpenAI: `reasoning.effort`.
  - Anthropic: `output_config.effort` with adaptive thinking.
  - Google: `thinking_budget` 512, 8192 or 24576.

  Every other key is passed as given, for example `thinking_level` on Gemini 3 or
  `display` on Claude.
- **Claude models before 4.6 need their own `thinking` setting.** The framework no longer
  sends `budget_tokens`. Pass
  `thinking={"type": "enabled", "budget_tokens": N}` as a provider kwarg.
- **`temperature`, `top_p` and `top_k` are passed to the provider SDK as given.** The
  framework no longer keeps a list of Claude models that reject them. Leave them unset for
  models that reject them, such as OpenAI reasoning models. On Claude, the `anthropic`
  SDK 1.x has no sampling parameters, so they are dropped with a warning on every model.
- **OpenAI requests are no longer retried without `reasoning`** when the model rejects it.
  Leave `reasoning_config` unset for models that do not reason.
- **`ModelEntry.reasoning_mode` is removed.** Set `reasoning_config` on the entry instead.
  An entry's dict takes priority over the Agent's dict.
- **`web_search_tool()` and `web_fetch_tool()` no longer take `model`.** They return the
  dynamic-filtering tool versions by default. Pass `basic=True` for the older versions,
  which pre-4.6 Claude models, Vertex AI and Azure Foundry need.
- **Removed from `tenxgraph.core.graph.agent_internal`:**
  - `REASONING_DEFAULT`, `DEFAULT_REASONING_EFFORT_BY_PROVIDER` and
    `REASONING_REJECTED_MODELS`.
  - `ANTHROPIC_NO_SAMPLING_MODELS`, the `ANTHROPIC_LEGACY_*` tables and
    `ANTHROPIC_MIN_THINKING_BUDGET`.
  - `GOOGLE_LOWEST_THINKING`.
  - The helpers `reasoning_mode`, `default_reasoning_config`, `is_default_reasoning`,
    `reasoning_for`, `rejects_sampling` and `is_reasoning_rejected`.

### Added

- Skills in `session` mode take a preload list. `state.<preload_from>` can be a `str` or a `list[str]`, and each entry becomes its own system message, in order, with duplicates dropped. An entry `"<skill>"` is that skill's SKILL.md; `"<skill>/<path>"` is a text file inside the skill folder, wrapped like the `read_skill_resource` output and unable to leave the skill folder. A missing skill or file, a directory or a binary file logs a warning and is skipped; nothing raises. A single `str` works as before. Resource files are read on every call (`hot_reload` applies to SKILL.md only). `SkillsRegistry.read_file` and `read_skill_file` take `text_only=True`, which raises `SkillResourceError` for a directory or binary file instead of describing it. Example: `state.SKILL_NAME = ["fashion", "fashion/references/colors.md"]`.
- `ReactAgent`, `PlanActReflectAgent`, `StructuredOutputAgent` and `SupervisorTeamAgent` take `model_registry` and `model_config_key`, passed to their inner `Agent` instances as on `Agent`. With a registry, `model`, `plan_model`, `reflect_model` and `supervisor_model` name registry entries, and `config[model_config_key]` picks one per call. `SupervisorTeamAgent` applies it to the supervisor and respond agents only; workers keep the registry of their own `Agent`.

### Changed

- When `reasoning_config` is a dict and has no `display` key, Claude requests get
  `thinking={"type": "adaptive", "display": "summarized"}`, so the thinking summary is
  returned. A `display` you set is kept, and a `thinking` provider kwarg always takes
  priority.
- Media capabilities are set per provider, not per model name. Every OpenAI and Google
  model gets that provider's limits.
- **Behaviour change: `CompiledGraph.generate_graph()` lists a conditional edge without a `path_map` under `conditional_edges`** (`{"source": ..., "targets_known": False}`) instead of putting an edge with an empty target into `edges`, and logs a warning that suggests passing `path_map`. `edges` now holds only edges to known nodes. The result has a new `conditional_edges` key (empty when every conditional edge has targets).
- `StructuredOutputAgent` also uses the two-step Google graph (GENERATE, then FORMAT) when tools are given and any `model_registry` entry is a Google model, since a run can pick that entry per call.

### Fixed

- The media capability check no longer refuses images for OpenAI and Google models that
  were missing from the old capability table, such as gpt-5, gpt-4.1 and o4-mini.
- Gemini keeps `thinking_config` when the Agent has an `output_schema`.
- The framework no longer sets a temperature of its own:
  - `call_llm` defaulted to 0.3.
  - The eval judge passed 0.3.
  - The user simulator and `UserSimulatorConfig` defaulted to 0.7.

  These defaults returned errors on OpenAI reasoning models. A temperature is now sent only when you set one.
- `StateGraph.compile()` raises `GraphError` (`GRAPH_004`) for a static edge with an empty target. Before, it passed compile.
- The provider's raw response is stored as JSON-safe data on OpenAI, Anthropic and Gemini messages (`model_dump(mode="json")`), so saving or serializing a message with `raw` no longer fails on non-JSON values. Gemini messages now keep `raw` (it was `None`), without the HTTP envelope.
- When Gemini returns no candidates (for example a blocked prompt), the empty message keeps `raw` and the token usage, so the input tokens that were billed are still counted.

## [1.1.0rc1] - 2026-11-30

### Added

- `PhoenixPublisher`, `LangsmithPublisher` and `LogfirePublisher` take `user_id_mode` (`"raw"` default, `"hash"`, `"mask"`), like `OtelPublisher`.
- `StateGraph.compile()` and the first run refuse an id generator whose ids the checkpointer cannot store. A `PgCheckpointer` with a text `id_type` and an integer generator (Snowflake, `BigIntIDGenerator`), or an `int` or `bigint` setup with a text generator, raises a `ValueError` naming both settings and the `id_type` to pass. `compile()` checks a generator given to `StateGraph(id_generator=...)`; the first run checks the generator bound by then (the API server binds its own after compile). `BaseCheckpointer.declared_id_type` (`None` by default) is what a checkpointer declares for this.
- `MessageNotFoundError` (`tenxgraph.core.exceptions`) is what `aget_message` raises on every checkpointer when the thread has no message with that id. It is both an `IndexError` and a `ValueError`, so code that caught either keeps working.
- `ToolDenied` (`tenxgraph.core.exceptions`) blocks a tool call by policy. Raise it from a `before_invoke` callback for `InvocationType.TOOL` or `InvocationType.MCP`, or from the tool itself. The tool does not run, `on_error` recovery is skipped (it can no longer turn a block into a success), and the model gets a failed tool result `"Denied by policy: <tool>. <reason>"` instead of a generic error it would retry. The denial is logged with tool name, user id and reason (never argument values), the tool event has status `denied`, the stream chunk has status `tool_denied` and the trace span gets `tenxgraph.tool.denied`. Example: `raise ToolDenied("Deleting is turned off.")`.
- `ToolGuard` (`tenxgraph.core.graph`) is a ready-made tool policy for local and MCP tools: an allow list of name patterns, required permissions per tool checked with `Identity.can` on `config["user"]`, an optional argument check (sync or async), and `strict=True` to deny tools with a permission rule when the caller has no identity or unrestricted permissions. Tools without a rule run as before. Client tools run in the frontend and are not covered. Example: `ToolGuard(allow={"search_*", "refund"}, permissions={"refund": "tools:refund"}).register(callback_manager)`.
- Per-tool human approval: `ToolGuard(approval={"refund"})` pauses the run with `interrupt()` (reason `tool_approval`) before that tool runs, with the tool name, arguments and call id in the interrupt value. Resume with `True` or `{"approved": True}` to run it once; `None`, `False` or `{"approved": False}` returns the denied result. Parallel calls are approved one by one. Needs a checkpointer. `before_invoke` callbacks of local and MCP tools now run in the tool call's interrupt scope, so any callback can call `interrupt()`. Example: `await app.ainvoke({"resume": True}, config)`.
- Tool result fencing, on by default: the text of every tool result (local, MCP and client tools) reaches the model inside a `<tool_output_xxxxxxxx>` fence, and one system prompt line tells the model the content is data, not instructions. Text inside a result that looks like the fence's tags is escaped, so a result cannot close the fence. The suffix is derived from the message and tool call ids, so the same result gets the same fence on every turn and the prompt cache keeps working. Only the model request changes: saved messages, API responses, events and traces keep the plain output. Results the framework writes itself (handoff answers, skill tools, `ToolDenied` results) are not fenced. Turn it off with `ToolNode(fence_results=False)`.
- `QdrantStore(tenant_columns=...)` isolates memories by tenant, with the same declaration and rules as `PgVectorStore`: values come only from `config["user"]` and are stored in the payload (caller metadata cannot set them), each column gets a keyword payload index marked `is_tenant`, and every read, update, delete, forget and search is filtered by the tenant values the caller's reach picks, so reach `tenant` now works on Qdrant. Another tenant's memory behaves like a missing one. Points written before a column was declared have no value and stay invisible to reach `own` and `tenant` until you backfill them. Example: `QdrantStore(embedding=..., path="./qdrant", tenant_columns=["org_id"])`.
- `OpenAIEmbedding(base_url=...)` and `GoogleEmbedding(base_url=...)` send embedding requests to a custom endpoint, as the chat clients already can. `None` (default) keeps the provider's own endpoint.
- Tool END and ERROR events carry `data["status"]` (`"success"` or `"error"`, error when the tool raised, was denied, was not found or returned an error result) and `data["duration_ms"]` (milliseconds from the tool's START event, which includes `before_invoke` callbacks). `ToolResultEvent` (realtime) has the same two fields, `status` and `duration_ms`, measured around the whole call including a ledger replay; they default to `"success"` and `0.0`, so existing constructors keep working.
- Memory provenance and expiry. Every memory record has `origin` (`MemoryOrigin`: `user`, `agent`, `tool`, `system`; `None` means unknown) and `expires_at` (timezone-aware; a naive datetime raises `ValueError`), on `MemoryRecord` and `MemorySearchResult`. Pass them to `astore(..., origin=..., expires_at=...)` and `aupdate(...)` (an update that leaves one out keeps the stored value). The store keeps both in real fields (`PgVectorStore` columns, `QdrantStore` reserved payload keys with payload indexes, `InMemoryStore` record fields), never in metadata, so caller metadata cannot set them. The model's `user_memory_tool` remember writes origin `agent`; a direct `astore` without `origin` stores unknown. Nothing expires by default.
- Expired memories are hidden from every read (`asearch` in every strategy, `aget`, `aget_all`, preload) on `PgVectorStore`, `QdrantStore` and `InMemoryStore`. The condition is part of the query, before `LIMIT`, so `limit=k` still returns `k` live memories. `adelete`, `aforget_memory` and `aupdate` still reach expired memories; a keyed upsert (`memory_key`) sets both fields from the new write, so remembering a key again revives it.
- `BaseStore.adelete_expired(batch_size=1000, collection=None) -> int` (and sync `delete_expired`) removes expired memories over all owners and tenants. `PgVectorStore` deletes in short batches (`FOR UPDATE SKIP LOCKED`, row locks only; under RLS it reaches every tenant), `QdrantStore` deletes by filter per collection (pass `collection` when the store default is a function). Nothing schedules it: run it from a background job or call it yourself. The base implementation raises `NotImplementedError`.
- `asearch(..., origins=[...])` and `aget_all(..., origins=[...])` keep only memories of those origins; `None` in the list also keeps unknown origin. Off by default: without `origins` every origin is returned, including the model's own (`agent`) and unknown. `TRUSTED_ORIGINS` is `(USER, SYSTEM)`. `MemoryOrigin` and `TRUSTED_ORIGINS` are exported from `tenxgraph.storage.store`. On `PgVectorStore`, `filters` also accepts the `origin` (text) and `expires_at` (timestamptz) columns.
- `MemoryConfig(origins=..., ttl=...)` and the same fields on `UserMemoryConfig` / `AgentMemoryConfig` (the scope wins). `origins` is opt-in trusted-only retrieval for the preload search and the memory tools' searches, never for the dedup searches of a write. With it set, memories the model saved itself are not read back unless `MemoryOrigin.AGENT` is listed. `ttl` (a positive `timedelta`) sets `expires_at = now + ttl` on what the model remembers; the model never sets expiry. `BaseStore.supports_provenance` (`False` by default, `True` on the three built-in stores) declares support: `Agent` refuses `origins` or `ttl` on a known store without it, and the memory tools and preload refuse them on an injected store without it, since such a store would ignore them. Example: `MemoryConfig(origins=list(TRUSTED_ORIGINS), ttl=timedelta(days=90))`.
- `Agent(provider="google", http_client=...)` sends Gemini requests through your own `httpx.AsyncClient`, on the Gemini Developer API and on Vertex AI, so a client certificate (mTLS) or a proxy works for Gemini as it does for OpenAI and Anthropic. It becomes `HttpOptions.httpx_async_client`, so it must be an `httpx.AsyncClient` with google-genai 1.x/2.x; 3.x also takes an `httpx2.AsyncClient`. Another type raises a validation error when the Agent is built. The SDK does not close your client. Example: `Agent(model="gemini-2.5-flash", provider="google", base_url="https://gw:8443", http_client=httpx.AsyncClient(verify=ctx))`.
- Two timers for load tests, in the style of `pg_checkpointer.save_checkpoint.duration`: `pg_checkpointer.save_state_cache.duration` (one `PgCheckpointer` state-cache write to Redis, encode included) and `tenxgraph.publish.duration` (one event send, with a `publisher` attribute holding the publisher class name; a `CompositePublisher` is timed as a whole).

### Changed

- **Behaviour change: logging levels follow one rule.** INFO is about two lines per run (`Graph run started` and `Graph run ended` with thread id, status `completed` / `interrupted` / `stopped` / `cancelled` / `failed`, steps, last node and duration), plus setup lines with the settings in force (checkpointer, store, publishers; no DSNs) and rare events (fallback model, crash recovery, stop). The per-node, per-tool and per-load lines that were INFO are now DEBUG. DEBUG now follows a whole run: each step and node with duration, each route and why it was taken, interrupts, saves, state loads (cache, Postgres or new thread), LLM call start and end (duration, finish reason, tokens, tool calls), tool start and end (duration, status), ToolGuard decisions and MCP calls. WARNING is used when the framework fell back, retried or dropped something and went on; errors that are raised to the caller are no longer also logged at ERROR by the storage layer. Message text, tool arguments and model output appear only at DEBUG. Realtime loggers are now named `tenxgraph.realtime`.
- **Behaviour change: `ObservabilityLevel.SPANS` keeps error text out of traces.** At `spans`, a failed tool, node, LLM call or run records only `exception.type` and the status description `error`: no exception message, stack trace, `graph.error` text or interrupt reason. `run.failed` and `input.rejected` carry `error_type`. `standard` and `full` keep the message and stack trace.
- WARNING lines no longer carry model-written text. Invalid tool arguments, an unmatched supervisor reply and an empty provider response log the tool name, length, id, status or finish reason; the body is logged at DEBUG.
- **A new thread reads durable state once at run start, not twice.** `PgCheckpointer.aget_state_cache` already falls back to Postgres on a cache miss, so the run-start load no longer calls `aget_state` again when the cache read returned nothing. New `BaseCheckpointer.cache_miss_reads_durable` class attribute (`False` by default, `True` on `PgCheckpointer`); custom checkpointers are unchanged.
- **One round trip fewer each time a pooled Postgres connection is released.** Pools that `PgCheckpointer` and `PgVectorStore` build from a DSN now pass asyncpg a `reset` that sends nothing, in place of `pg_advisory_unlock_all(); CLOSE ALL; UNLISTEN *; RESET ALL` (asyncpg still rolls back an open transaction). The backends leave no session state: RLS and search values use `set_config(..., true)` inside a transaction, and the setup `ddl_session` now terminates its connection when it cannot release its advisory lock and `lock_timeout` itself (for example on a cancel). A pool you pass in keeps its own settings; pass `pool_config={"reset": None}` to get asyncpg's full reset back. The `pg_checkpoint` and `pgvector` extras now need `asyncpg>=0.30.0` (the release that added `reset`).
- `PgCheckpointer(redis_key_prefix=...)` (since 1.0) is now in the constructor docstring and tested to cover every Redis key the checkpointer writes: the state cache (`state_cache:*`) and the generic cache (`generic_cache:*`: stop requests and active-run markers). Default `""` keeps the unprefixed names. Pass the same prefix as the API's `REDIS_KEY_PREFIX` plus `":"` (for example `"prod:"`) when deployments share one Redis. The LLM slot limiter keys (`llm_slots:*`) take their own `RetryConfig(distributed_key_prefix=...)`.
- Fewer events, routed by publisher kind (a decided change for event consumers; no setting restores the old events). Each event has a tag: `all` events go to event publishers (`kind="events"`: Kafka, Redis, RabbitMQ, custom) and to observability publishers (`kind="observability"`: OTEL, Phoenix, LangSmith, Logfire); `observability` events (NODE START, LLM_CALL START/END/ERROR, node ERROR, the resume span event) go to observability publishers only. `ConsolePublisher` gets every event. `publish_event()` events are `all` by default (`EventModel(tag=...)`; the tag is never serialized). The domain name is in `metadata["event_name"]`. A 3-node run (model, tool, model) sends event publishers 7 events instead of 48: `run.started`, `node.completed` x3, `tool.started`, `tool.completed`, `run.completed`. Event publishers get `data["state"]` only on run-end events (`run.completed`, `run.failed`, `run.interrupted`, `run.stopped`), still bounded by `state_snapshot_limit`; `run.started` carries no state and no run config. Nothing is built for a tag no bound publisher takes. Old to new:
  - GRAPH START: `run.started` (`metadata["config"]` and `metadata["response_granularity"]` removed). GRAPH END: `run.completed` (time, token totals, final messages and state; not sent for a paused or stopped run). GRAPH ERROR: `run.failed` (once; the duplicates from the run loop and the recursion limit are gone).
  - NODE END: `node.completed`, once per node (not for `__start__`), with the node's new messages (not all run messages) and `next_node`. The second NODE START/END pair from the node runner is gone (it also left an OTEL node span open).
  - TOOL START/END/ERROR: `tool.started`, `tool.completed`, `tool.failed`.
  - GRAPH INTERRUPTED: `run.interrupted` (interrupt before/after, `interrupt()` with its request, client tools), `run.stopped` (stop request, or cancel with its reason), `run.recovered` (`dead_run_id`, no state). The `graph_interrupt` lifecycle event is gone.
  - Validation rejection: `input.rejected`.
  - Run-level events (`run.started`, `run.completed`, `run.failed`, `run.stopped`, `run.recovered`, `input.rejected`) have an empty `node_name` (before: `__start__` or the current node); the node is in `metadata["current_node"]` (`data["interrupted_node"]` for a stop). `run.interrupted` keeps the interrupted node. In OTEL, a node or LLM span still open when a run stops ends with status ERROR "cancelled".
  - Removed: PROGRESS events, GRAPH UPDATE events ("Graph invoked", after each node, "State Updated"), and the lifecycle events `graph_start`, `graph_end`, `graph_error`, `state_update` and `checkpoint`. A `LiveAgent` session sends `run.started` and `run.completed` (or `run.failed` / `run.stopped`) instead of `graph_start` / `graph_end`.
  - OTEL: the graph span ends on every run-end event with `tenxgraph.graph.run_status` (`completed`, `failed`, `interrupted`, `stopped`, `input_rejected`); interrupted and stopped runs no longer leave it open. Its model comes from the last LLM call, its token counts are the run totals from `run.completed`, and its completion and system prompt events come from `run.completed`. `run.recovered` is a `graph.recovered` span event; `input.rejected` is a failed span of its own. The `graph.lifecycle.*`, `graph.checkpoint` and `node.state_update` span events are gone.
- RabbitMQ, Kafka and Redis publishers send in batches, always: `publish_event` puts the event in a bounded queue (no task per event) and one worker per publisher sends every `batch_size` events (default 100) or `flush_interval_ms` (default 20), in order. RabbitMQ publishes a batch together with one wait for the confirms, Kafka calls `send()` per event and waits once (the message key is now the thread id, so a thread's events keep their order), Redis sends one pipeline without a transaction. A full queue (`queue_size`, default 2048) drops the event, counts it in `tenxgraph.publish.dropped` and warns at most every 10 s; `publish_timeout` bounds one batch. `CompiledGraph.aclose()`, sync `invoke`/`stream` and the publisher's `close()` flush the queue. `tenxgraph.publish.duration` times one batch for these publishers, and `tenxgraph.publish.batches` and `tenxgraph.publish.events` count batches and events sent. `publisher.publish(event)` still sends one event at once.
- An Agent with `http_client` refuses a `(model, provider)` fallback on another provider with a `ValueError`. Such a fallback was handed the primary's client, built for another SDK and endpoint: it failed at call time (wrong httpx flavor, or a CA that does not trust the other host), or, with Google as the fallback, the client was dropped and the request left without mTLS. A fallback on the same provider reuses the Agent's `http_client`. Give a fallback on another provider its own client with a `model_registry` entry and name the entry in `fallback_models`.
- A custom `BaseContextManager` implements one method, `trim_context`, written as `def` or `async def` (async is recommended). It is the only abstract method; the framework (agent, graph, live agent) calls it through `call_sync_or_async`, so sync versions run in a worker thread. `SummaryContextManager.trim_context` is now `async def` (it was a sync bridge over `atrim_context`); call it with `await`. `MessageContextManager.trim_context` stays sync.
- Trace backend keys are written only for that backend. A plain `OtelPublisher` now writes only `gen_ai.*` and `tenxgraph.*` attributes, no longer the OpenInference (`openinference.span.kind`, `input.value`, `llm.*`, `session.id`, `user.id`), LangSmith (`langsmith.*`) or Logfire (`logfire.msg`) keys: Phoenix users must use `PhoenixPublisher` or the `phoenix` entry of the API `observability` block. The keys come from the new `OtelPublisher.span_attributes(role, phase, name, event, attrs)` hook, which `PhoenixPublisher` (now also adding `metadata` with `thread_id` and `run_id`), `LangsmithPublisher` and `LogfirePublisher` override. The dialect functions `openinference_attributes`, `langsmith_attributes` and `logfire_attributes` (in the publisher modules) let one span carry the keys of several backends, as the API `observability` block does when it sends to several exporters.
- `PgVectorStore` schema version 3: `asetup()` adds the nullable columns `origin TEXT` and `expires_at TIMESTAMPTZ` (`ADD COLUMN IF NOT EXISTS`, no default, so no table rewrite) and the partial index `<table>_exp_idx` on `expires_at WHERE expires_at IS NOT NULL` (built concurrently on an existing table). Existing rows read as unknown origin and never expire. During a rolling deploy, 1.0 processes keep working on the v3 table but neither hide expired rows nor write `origin`.
- Name collisions from the new memory fields: an `extra_columns` (or `tenant_columns`) entry named `origin` or `expires_at` is now refused by `PgVectorStore` and `QdrantStore` setup; caller metadata keys `origin` and `expires_at` are dropped on new writes on every built-in store; on `PgVectorStore`, `filters={"origin": ...}` now matches the column instead of a metadata key; and on `QdrantStore` an existing point whose caller metadata held `origin` (for example `"user"`) now reads that value as its provenance (an unrecognized value reads as unknown). Rename such keys before upgrading if you rely on them.

- `PgCheckpointer` makes fewer Postgres round trips per save. A save on an existing thread reads and locks the thread row first and inserts it only when it is missing (one statement instead of two), the history prune `DELETE` runs in the same statement as the state `INSERT`, and messages go in one pipelined `executemany` instead of one `INSERT` per message. `aput_tool_result` and `aput_messages` check the thread row and write on one pooled connection instead of two. A 3-node run (model, tool, model) goes from 40 to 28 statements and 11 to 10 pool acquires; each save stays one connection and one transaction, with the same version check, row lock and retry. A malformed `extra_columns` value on a save to an existing thread no longer raises `ColumnValueError` (the thread row is not inserted again, and the value was never stored on it); creating a thread still raises it.
- `from tenxgraph.core.graph import StateGraph` no longer imports the provider SDKs at module load. `openai`, `google.genai`, `qdrant_client`, `fastmcp` and `mcp` are imported where they are used, so the import takes about 0.36 s instead of 2.0 s. `HAS_OPENAI`, `HAS_GOOGLE_GENAI`, `HAS_QDRANT`, `HAS_GOOGLE`, `HAS_MCP` and `HAS_FASTMCP` now check that the package is installed instead of importing it. `tenxgraph.core.graph.tool_node.deps.Client`, `Tool`, `CallToolResult` and `ContentBlock` still resolve, on first access. The `genai` and the converters' `ChatCompletion` module attributes are gone; patch `google.genai` and `openai.types.chat.ChatCompletion` instead.
- Public data classes are now pydantic models instead of dataclasses, with the same field names, defaults and keyword construction: `RetryConfig` (frozen), `MCPAuthContext` (frozen), `WorkerConfig`, `SwarmMemberConfig`, `MediaFetchPolicy` (frozen), `CallbackContext`, `GraphLifecycleContext`, `TaskMetadata`, `TokenUsage`, `ReporterOutput`, `NodeResponse` and `TempCacheEntry`. `WorkerConfig` and `SwarmMemberConfig` still take `agent` positionally; `CallbackContext` and `MCPAuthContext` now take keyword arguments only. Assigning to a frozen one raises `pydantic.ValidationError` instead of `AttributeError`. `dataclasses.asdict` and `dataclasses.replace` no longer work on them: use `model_dump` and `model_copy`. Private per-step state stays `@dataclass(slots=True)`.
- Default message ids are uuid4 strings: `DefaultIDGenerator` now returns `str(uuid4())` instead of an empty string that the framework replaced. `generate_id()` has one rule: an id you pass (`Message.text_message(message_id=...)`) wins, otherwise the `BaseIDGenerator` bound in the container makes the id (an async `generate()` is resolved), and with none bound it is a uuid4 string. Core reads only the `BaseIDGenerator` binding; `StateGraph` still binds `"generated_id"` and `"generated_id_type"` for code that injects them.
- A message's id is no longer the provider's response id (OpenAI, OpenAI Responses, Anthropic, Google). The provider id stays in `metadata["response_id"]` (Anthropic streams now set it too). Every delta message and the final message of one streamed response share one id, made at the start of the response; before, a generator such as Snowflake gave each delta a different id.
- A node may return a `dict` as a partial state update, also as `Command(update={...})`: each key sets a state field (validated against the field's type), the key `"messages"` appends a `Message` or list of messages, and an unknown field name fails the node with `NODE_001`. Same in `ainvoke` and `astream`.
- A node that returns `None` means "no change", like `Command(update=None)`, in both modes. Other unsupported return types still fail with `NODE_001`.

- `InMemoryCheckpointer` and `SqliteCheckpointer` create the thread record on the first write of a thread (state, messages or a tool result), as `PgCheckpointer` already did: the caller owns it, the name is `config["thread_name"]` (else `Thread <id>`) and the metadata `config["thread_meta"]`. A graph run now makes its thread visible to `aget_thread` and `alist_threads` without an `aput_thread` call. An existing record is never overwritten.
- `PgCheckpointer` takes the thread and message id column type from the id generator bound in InjectQ when its schema is created on first use (default string; `BigIntIDGenerator` and Snowflake give bigint), so a generator the API binds after the checkpointer is built is used. Setup now refuses existing `threads` and `messages` tables whose `thread_id` or `message_id` type differs from the generator's id type, with a `ValueError` naming the table, the column type and the fix (keep the old generator, or migrate the column).
- `QdrantStore` and `InMemoryStore` refuse a `filters` key that is `user_id` or a tenant column with the same `FilterError` as `PgVectorStore`, in search, list and forget. `QdrantStore` also raises `FilterError` for a filter value that is not a string, integer or boolean instead of dropping it and widening the result.
- `QdrantStore.asearch` clamps a negative cosine score to `0.0` instead of raising a validation error.
- `MemoryConfig` and the memory scope configs validate `limit`, `score_threshold` and `retrieval_mode` with pydantic constraints: accepted values are unchanged, the error text is pydantic's.
- Tool events (`TOOL_EXECUTION` START, END and ERROR) name the graph node that runs the tool in `node_name`, the same as `metadata["graph_node"]`; the tool name, as the model called it (the prefixed name for an MCP tool with `mcp_prefix`), stays in `data["function_name"]`. Before, `node_name` was the tool name. The `CallbackContext` of a tool, MCP or skill callback also carries the graph node in `node_name` instead of `"ToolNode"`, and the eval `PublisherCallback` tool event uses it. Consumers that read the tool name from `node_name` should read `data["function_name"]`.
- Requires injectq 0.6 (`injectq>=0.6.1,<0.7`, was `>=0.4.0,<0.6`). A run makes its graph's container current only for its own task and restores the previous one when it ends, through injectq's token API instead of setting injectq's context variable directly. `StateGraph.compile()` builds the container's resolvers, so a binding that cannot be resolved fails at compile instead of during a run. `TestContext` now restores the previously active container on exit; before, its container stayed active.
- Behaviour change: tool results now reach the model inside a fence (see Added), for OpenAI (Chat Completions and Responses), Anthropic and Google. This also applies to tool results saved before 1.1 and to client tool results. Stored messages are unchanged. When tools are present, the system prompt gets one extra line, so a prompt cache from 1.0 misses once after the upgrade. Set `ToolNode(fence_results=False)` to keep the 1.0 behaviour.
- Tool events: each tool call now sends one `TOOL_EXECUTION` start event and one end (or error) event, from the executor that runs the call. Before, a call sent about five events from two layers (the tool node and the executor, including progress and update events). The tool event `node_name` is the graph node running the tool (stream runs used to say `ToolNode`); the tool name is in `data["function_name"]`. Kafka, Redis and RabbitMQ consumers that counted the duplicate events see fewer.
- Lifecycle events (graph start, end, error, interrupt, resume, checkpoint and state update) now reach publishers on every run. Before, they were published only when a lifecycle callback hook was registered. Hooks still run first, and `CallbackManager.fire_on_*` keep their names and signatures.
- Event payloads (state and message dumps) are built only when a publisher is bound. A run with no publisher and no hooks no longer serialises the state for events.
- LLM end events are built from the converted reply for both streaming and non-streaming calls, so token counts, finish reason, model and response id follow one rule for every provider. The non-streaming LLM span now ends after the reply is converted. Non-streaming replies carry `metadata["response_id"]`. Google's finish reason is the enum name (`STOP`, was `FinishReason.STOP` on non-streaming calls), and OpenAI's is `UNKNOWN` when the provider sends none.
- `call_llm` now uses the same client and request code as `Agent`. Unknown keyword arguments are dropped with a warning instead of raising `TypeError`, and Google `llm_kwargs` that are real generation config fields (such as `temperature`) are now applied; before, they were ignored.
- `PgVectorStore` writes with an identity now require a value for every tenant column the reach picks, as `PgCheckpointer` and the multi-tenant guide already said. Before, a missing optional claim wrote NULL. Callers with no identity, or an empty value, still write NULL. The Postgres identifier rule is the same 63-character one for both backends, so a `PgCheckpointer` schema name longer than 63 characters is now refused instead of being cut by Postgres.
- `aclear_cache_value` returns `True` when a value was removed and `False` otherwise, on every checkpointer. The in-memory one returned the stored tuple, SQLite the old value and Postgres the Redis delete count.
- `aget_message` raises `MessageNotFoundError` for a missing message on every checkpointer; Postgres raised a plain `ValueError` and the others an `IndexError`.
- `aput_messages(metadata=...)` is merged into each message's metadata on every checkpointer, the message's own keys winning, and read back by `aget_message` and `alist_messages`. In-memory and SQLite dropped it.
- `PgCheckpointer` keeps a message's `parsed_content` and its own `timestamp` across a save and a read (inside the existing `meta` column, no migration); before, `parsed_content` was lost and `timestamp` was replaced by the row's creation time. `raw` is still not stored.
- Searching messages (`alist_messages(search=...)`) matches the message text only on every backend, so a query such as `text` or `type` no longer hits the block field names. On Postgres the query is a JSONB match over the text blocks and string tool results, and `%`, `_` and `\` in the query are matched literally.
- Searching threads (`alist_threads(search=...)`) matches `thread_name` only on every backend; in-memory and SQLite matched any field of the thread. `%`, `_` and `\` in the query are matched literally on Postgres, as on the others. Thread listing and search stay scoped by user and, on Postgres, by tenant.
- `aput_thread` raises `ValueError` on in-memory and Postgres, as SQLite did, when `thread_info.thread_id` differs from `config["thread_id"]`.
- `PgCheckpointer.aput_thread` no longer adds `run_id` to the caller's `thread_info.metadata`; it stores a copy.
- `aclean_thread` also removes the thread's stop request and active-run marker on every backend (they used to expire by TTL).
- `QdrantStore` result `metadata` is the caller's metadata plus `category`, `memory_type` and `memory_key`, as on `PgVectorStore`. Before, it was the whole payload, including `content`, `user_id`, `thread_id` and `timestamp`; read those from the result fields.
- `QdrantStore.aupdate(replace_metadata=True)` without a `category` keeps the stored category (and `memory_key`); before, it reset the category to `"general"`.
- `QdrantStore.aupdate` of another user's memory raises `ValueError` (not found) on every reach, as on `PgVectorStore`, so it does not reveal that the memory exists. Under reach `all` it used to raise `PermissionError`.
- `QdrantStore.aget` raises when Qdrant fails instead of logging the error and returning `None`. A missing id still returns `None`.
- `QdrantStore.aget_all` returns the newest memories first (by the `timestamp` payload field, which now gets a datetime payload index) and honours the `filters` keyword. Before, it returned scroll order and ignored `filters`.
- `qa.testing.InMemoryStore` follows the store contract like the real stores: writes need a non-blank `user_id` and stay under the caller's own id, reads are scoped by user and reach (reach `tenant` raises), collections are separate, a missing or foreign `aupdate` / `adelete` raises `ValueError`, `aforget_memory` needs an owner, `aget_all` returns newest first and honours `filters`, and `aupdate(replace_metadata=True)` keeps the category. Tests that stored memories without a `user_id` must now pass one.
- `PgCheckpointer` id types follow the setup. With a text `id_type` (the default) thread ids and message ids must be strings; with `int` or `bigint` they must be integers. A mismatch raises `ValueError` naming the expected type, before any SQL. Before, a string id for an integer table was converted to an int and an int id for a text table failed with a driver error. Pass integer thread ids to `bigint` setups (the API passes strings, so keep the default text type there). Memory and SQLite are unchanged.
- `PgCheckpointer.aget_thread` and `alist_threads` return the caller's `metadata` as it was put; the run id comes back on `ThreadInfo.run_id` only, no longer as a `run_id` key inside `metadata`.
- Every checkpointer (memory, SQLite, Postgres) refuses a write that holds the NUL character or a lone surrogate in text, in state, messages, message metadata, thread info, tool results and cache values: it raises `ValueError` before anything is stored. Before, Postgres failed with a raw driver error or a `StorageError`.
- `PgCheckpointer` stores each message with its own `timestamp` as `created_at`, so `alist_messages` returns the messages of one `aput_messages` call in timestamp order (before, they all got the same time and the order was undefined). Messages with equal timestamps keep an undefined order.
- `astore(memory_id=...)` with the id of another user's or another tenant's memory raises `ValueError` ("Memory <id> not found") on `PgVectorStore`, `QdrantStore` and `qa.testing.InMemoryStore`, the answer `aupdate` and `adelete` give, and leaves that memory unchanged. Before, `PgVectorStore` and `QdrantStore` raised `PermissionError` ("belongs to another user"). `InMemoryStore.astore` now honours `memory_id` with the same rule.
- `PgVectorStore.aupdate` compares a missing optional tenant value (a caller with no identity) as "no value", as `astore` does, so such a caller can update the memories it stored. Before, the update compared `= NULL`, matched nothing and raised "not found". `QdrantStore` already did this.
- Every store (`PgVectorStore`, `QdrantStore`, `qa.testing.InMemoryStore`) refuses an `astore` or `aupdate` whose content, metadata (keys and values, nested too), category or `memory_key` holds the NUL character or a lone surrogate: it raises `ValueError` before anything is stored. Before, Postgres failed with a raw driver error and the other stores kept the text.
- A pause by `interrupt()` or by `interrupt_before` / `interrupt_after` now sends one GRAPH_EXECUTION `INTERRUPTED` event, the `graph_interrupt` lifecycle event (as a stop does). The run's own `INTERRUPTED` event (`metadata["interrupted"]` `"Before"`, `"After"` or `"Interrupt"`, node `__start__`) is no longer sent; before, both were sent.
- The stop check before and after each node no longer reloads and validates the whole state from the cache. It reads the run's in-process stop flag, then one small cache key for a stop from another process (`ais_stop_requested`). A 3-node run on a 1,000-message thread spends 0.15 ms in stop checks instead of 130 ms (`InMemoryCheckpointer`; Postgres with Redis: 1.7 ms instead of 49 ms) and reads the state from the cache once, at the start, instead of 9 times. Behaviour change for custom checkpointers only: a stop from another process now needs the generic cache (`aput_cache_value` / `aget_cache_value`), which every built-in checkpointer has; a stop flag written only into the cached state is no longer read. The internal helper `reload_state` (`core/graph/utils/utils.py`) is removed.
- A run no longer deep-copies the whole state at each step. The state saved at a checkpoint, the `old_state` an `on_state_update` hook gets, each parallel tool call's state and the states `InMemoryCheckpointer` stores and returns are copies that own their message list and every other field (custom lists and dicts included), but share the `Message` objects. A 3-node run on a 1,000-message thread takes 18 ms instead of 374 ms (`InMemoryCheckpointer`; Postgres with Redis: 234 ms instead of 352 ms). Appending to `state.context` or changing any other field in place still never reaches a saved state, a hook's `old_state` or another tool call. Behaviour change: a message is treated as unchanged once it is in the state, so editing a `Message` object in place (its content, metadata) also changes it in those copies. Replace the message instead (`msg.model_copy(update=...)`). `InMemoryCheckpointer.aupdate_message_metadata` now stores an updated copy instead of changing the stored message object.
- Text from the model or a tool is still cleaned of NUL and lone surrogates before a save, but the check now covers the run's unsaved messages instead of the whole context at every checkpoint; the saved history is already clean. Text that reaches `state.context` another way (a node writing it straight in, a node replacing a message under its id, a lifecycle hook, old stored data) makes the checkpointer refuse the save; the save then cleans the context of the copy it writes and retries once. Checking a pydantic model for such text (`has_unstorable_text`, used by every checkpointer) dumps it to JSON once instead of walking its fields, about 2.5x faster.
- A run writes the state cache once less per node when `durable_checkpoint_every_step` is on (the default). The node-end cache write is dropped: the per-step save right after it writes the same state to the durable store and then the cache, and every path that ends the run before that save (client tools, stop, interrupt, error, cancel) saves on its own. A 3-node run with a tool (MAIN, TOOL, MAIN; 4 steps with `__start__`) now writes the cache 9 times instead of 13; durable writes are unchanged (5). The write when a node starts stays: it records the running node and the turn's user message for crash recovery and the stop endpoint. With `durable_checkpoint_every_step=False` nothing changes.
- `RedisPublisher`, `KafkaPublisher` and `RabbitMQPublisher` encode an event with `event.model_dump_json()` instead of `json.dumps(event.model_dump())`, about 40% less CPU per event. The payload parses to the same value; the bytes differ: compact separators and non-ASCII text as UTF-8 instead of `\uXXXX` escapes. A `RedisPublisher` with an `encoding` that cannot hold the text falls back to the old ASCII-escaped encoding.
- The internal handler modules `invoke_handler`, `invoke_node_handler` and `stream_node_handler` are gone: `CompiledGraph` runs one `GraphEngine`. `tenxgraph.core.graph.utils.stream_handler` keeps `is_pause_chunk` and `filter_chunk`.

### Deprecated

- `reasoning_config=True` and `reasoning_config=False` (on `Agent` and in `model_registry` entries) are deprecated and will be removed in 2.0. They emit a `DeprecationWarning` and are ignored: the value is treated as omitted, so no reasoning parameter is sent and the model uses its own default. `True` no longer turns thinking on (see Breaking); pass a dict such as `{"effort": "medium"}`.
- `BaseContextManager.atrim_context` is deprecated and emits a `DeprecationWarning`. It now returns `await call_sync_or_async(self.trim_context, state)`, is no longer abstract and is no longer called by the framework. Call `trim_context` instead. Removal in 2.0.
- `UUIDGenerator` is deprecated and will be removed in 2.0. It is now a subclass of `DefaultIDGenerator` (which makes uuid4 strings) and warns when constructed; use `DefaultIDGenerator`.
- `AsyncIDGenerator` is deprecated and will be removed in 2.0. It still works and warns when constructed. For an external or async id source, subclass `BaseIDGenerator` with your own `async def generate()`; async generators stay supported.
- The `id_type` argument of `PgCheckpointer` is deprecated and will be removed in 2.0. It is still honoured and now emits a `DeprecationWarning`; drop it and let the id type follow the id generator.
- The prebuilt tools `safe_calculator`, `fetch_url`, `create_fetch_url`, `google_web_search`, `create_google_web_search`, `vertex_ai_search`, `create_vertex_ai_search`, `file_read`, `file_write`, `file_search` and `create_file_tools` are deprecated and will be removed in 2.0. They keep working and now emit a `DeprecationWarning` when called (tools) or created (factories). The fetch and file tools are network and filesystem access, a security surface the framework should not own, and the calculator and search tools are outside the product's scope. Write your own `@tool` or use an MCP server. `create_handoff_tool`, `is_handoff_tool`, `make_agent_memory_tool` and `make_user_memory_tool` stay.
- Config fields that no code reads are deprecated and will be removed in 2.0: `MultimodalConfig.image_handling`, `MultimodalConfig.document_handling`, `MultimodalConfig.supported_doc_types`, `VADConfig.start_sensitivity`, `VADConfig.end_sensitivity`, `VADConfig.prefix_padding_ms`, `VADConfig.silence_duration_ms`, `EvalConfig.mock_mode` and `UserSimulatorConfig.thinking_enabled`. They are still accepted, but setting one to a non-default value emits a `DeprecationWarning`. The images, documents and voice detection behave as before. The `ImageHandling` and `DocumentHandling` enums stay.
- `tenxgraph.storage.media.temp_cache` (`TemporaryMediaCache`, `TempCacheEntry`) is deprecated and will be removed in 2.0. Nothing writes this cache since `fetch_and_cache` was removed before 1.0, and the API server no longer runs its cleanup at boot. Importing the module emits a `DeprecationWarning`.

### Removed

- The tracing setup helpers `setup_phoenix`, `setup_langsmith`, `setup_logfire`, `setup_otlp`, `setup_observability` (module `tenxgraph.runtime.publisher.exporters`, now deleted) and `setup_tracing` (`tenxgraph.runtime.publisher.otel_publisher`) are removed. They were never meant to be public. Pass the publisher when the graph is created instead: `StateGraph(publisher=PhoenixPublisher(project=..., level=..., user_id_mode=...))` (also `LangsmithPublisher`, `LogfirePublisher`, `OtelPublisher`, or a list for several). Each backend publisher sets up its own exporter. On the API server, the `observability` block of `10xgraph.json` keeps working unchanged. This is an exception to the deprecation policy: they are removed in a minor release without a deprecation period.
- `AnthropicBatch`, `OpenAIBatch` and `BatchResult` (`tenxgraph.core.llm`) are removed. They were an unfinished feature: standalone wrappers over the provider batch APIs that no part of the graph runtime used, and batch support will not be continued. This is an exception to the deprecation policy: they are removed in a minor release without a deprecation period. Call the provider SDK's batch API directly (`client.messages.batches` for Anthropic, `client.batches` for OpenAI).

### Fixed

- A run cancelled after a node returned, but before the engine moved to the next node (a closed `astream` at the node's reply chunk, or a cancel during the step's hooks or save), is saved at the node that follows, as a stop already was. It was saved at the finished node, so a call with no new input ran that node again and stored its output twice (a second final reply, or a second tool-call message). When nothing follows, the run is saved COMPLETED. The durable step save before the completed save is dropped, so a crash between them no longer leaves the finished node to re-run.
- `TimestampIDGenerator` now declares `IDType.BIGINT` (it declared `INTEGER`), so `PgCheckpointer` creates `BIGINT`/`BIGSERIAL` id columns for it; the ids (microseconds since the Unix epoch, 16-17 digits) are unchanged. They never fit a 32-bit `INTEGER` column, so a Postgres table created earlier with `TimestampIDGenerator` could never have held its ids. `IntIDGenerator` now returns `secrets.randbits(31)` (0 to 2,147,483,647) instead of `randbits(32)`, so every id fits the signed 32-bit `INTEGER` column it keeps; before, about half its ids overflowed it.
- The durable save after each step names the node that runs next. It named the node that had just finished, so a crash after that save with the Redis cache lost resumed at the finished node and ran it (and its tool calls) twice. In `astream`, the state in the chunk sent after each step now names the next node, matching the chunk's `data.node`. A stop or cancel that lands during that save resumes at the next node.
- Fewer round trips per run with `PgCheckpointer`: the run start writes its run marker and reads the saved state together (3 sequential round trips instead of 5 for a new thread), and a stop requested from another process is read from the cache once per step instead of before and after every node (a 3-node run reads it 4 times instead of 8, plus the existing poll during nodes longer than 1 s). A stop from another process that lands while a node runs is now reported by `run.stopped` with the next node's name; the saved state is the same as before.
- Large Gemini media (over the inline threshold) is uploaded with the Agent's own Google client, through its async API. The upload used a fresh client built from environment variables, so it ignored the Agent's `base_url`, `api_key`, Vertex settings and `http_client` (mutual TLS).
- `Agent(provider="google", api_key=...)` uses that key. The Google client ignored it and read only `GEMINI_API_KEY` / `GOOGLE_API_KEY`.
- A trace backend that is down (Phoenix, LangSmith or plain OTLP over HTTP) no longer floods the log with a retry line per batch. The first failed export logs one `tenxgraph.trace_export` WARNING naming the endpoint, further failures stay silent (the exporter's own lines move to DEBUG), and the first success after a failure logs one INFO.
- Under `astream`, the tool result of a handoff tool (`create_handoff_tool`) in a hand-built `StateGraph` is now streamed as a `tool` message chunk, as `ainvoke` already returned it.
- Node-level `before_invoke` / `after_invoke` callbacks no longer fire for the internal `__start__` and `__end__` pseudo-nodes.
- `astop` no longer mirrors the stop request into the cached state. It wrote a full state copy per stop and could overwrite a newer cached state the run had just written. The stop key is the only record, and the run reads it.

- Assistant messages from the OpenAI chat, OpenAI Responses and Google GenAI converters are stamped with the local time when they are created, not the provider's `created` time. The provider's time has whole-second precision and can be earlier than the user message that caused the reply, so `PgCheckpointer` (which orders history by the message timestamp) could list a reply before its question.
- Requires injectq 0.7 (`injectq>=0.7.0,<0.8`, was `>=0.6.1,<0.7`).
- Closing `astream` early (the consumer `break`s and the generator is closed) while a node or tool runs now saves the thread as interrupted, like a cancel, instead of leaving it `running`. The stream closes each inner generator on exit, so the running tool is cancelled and the thread is saved at once, not at garbage collection.

- ToolNode steps run through one tool runner under `ainvoke` and `astream`. A tool that raises a `BaseException` that is not an `Exception` now gets a failed tool result under `astream` too (before, the call stayed unanswered). Under `ainvoke`, a tool message returned twice in one step (same `message_id`) is kept once, as `astream` already did. Under `astream`, a tool result dict whose `messages` is a list is now recorded even without a state update, and a tool's own progress chunk (`emit`) always comes before its result chunk.
- Function and agent nodes run through one node runner under `ainvoke` and `astream`, so a node behaves the same in both:
  - `Command(state=S)` returned from a node now makes `S` the new state (a full replace; `Command(update=...)` stays the partial update), and the messages `S` adds are recorded and returned. Before, neither mode applied `S`; `astream` recorded its messages and `ainvoke` ignored them.
  - A node that returns an unsupported value (for example `42` or `None`) fails the run with `NodeError` `NODE_001` under `astream` too. Before, `astream` dropped the value and went on.
  - `Command(update=..., goto=...)` from a function node goes to `goto` under `astream` too (it followed the static edge).
  - An `on_error` callback recovers a failed node only when it returns a `Message`, under `ainvoke` too (any other value used to be taken and broke the message history later). The recovery message is also sent as a stream chunk.
  - An agent node's `after_invoke` callback gets the live state under `ainvoke` too (not a copy with the reply already appended); the reply is in `result["messages"]`.
  - `NODE_EXECUTION` events carry the status in `metadata["status"]` (and in `content` for progress and error events), and the end event carries `data["messages"]`, `data["message"]` (the last one) and its text in `content` as a string, in both modes.
  - Under `astream` with `PARTIAL` or `FULL` granularity, every node step now sends its `state` chunk when the node ends (ToolNode steps without a state update and function nodes that return a model response sent none).
- `ainvoke` and `astream` run one graph loop, so a run behaves the same in both (`ainvoke` still builds no stream chunk and makes non-streaming model calls):
  - Resuming after a client tool under `ainvoke`: the response and the saved message history (`alist_messages`) now hold the client's tool result. Before, `ainvoke` returned the earlier user message again and did not record the tool result as a run message. Every input message of a call is recorded (`ainvoke` kept only the last user message).
  - A pause for a client tool runs `on_state_update` and sends the `state_update` lifecycle event and the GRAPH_EXECUTION `UPDATE` before pausing under `ainvoke` too; the state the hook returns is the one saved.
  - A stop that arrives after a node finished runs `on_state_update` and sends the node's `UPDATE` events before the stop under `ainvoke` too.
  - A stop sends one GRAPH_EXECUTION `INTERRUPTED` event, the `graph_interrupt` lifecycle event naming the stopped node (`metadata["interrupt_type"] == "stop"`). The run's own `INTERRUPTED` event with `metadata["interrupted"] == "Stop"` is no longer sent (`astream` sent it twice).
  - The outer GRAPH_EXECUTION events are the same in both modes: `START` (with `node_name` the node the run starts at, `config`, `response_granularity` and `is_interrupted`), `UPDATE` "Graph invoked", `PROGRESS`, then `END` (with `time_taken`, token usage, `step`, `current_node`, `is_interrupted`, `total_messages`, `data["state"]` and `data["messages"]`) or `ERROR`. `astream` sent no `UPDATE`, `PROGRESS` or `ERROR` and an empty `node_name`.
  - Under `astream` the token usage on the `END` event and the final `FULL` chunk counts the run's messages after a pause or stop too (it was 0), and the final chunk carries the run's final state.
  - The GRAPH_EXECUTION `UPDATE` after each node carries the last message's text in `content` as a string under `ainvoke` too.
- MCP tools listed from a fastmcp 4 server: the tool schema is read from the MCP SDK 2 field `input_schema` instead of fastmcp's deprecated `inputSchema` shim, which raised `AttributeError` with `FASTMCP_MCP_CAMELCASE_COMPAT=false` or a client that does not install the shim. `tools_tags` filtering of MCP tools reads the tags under `meta["fastmcp"]`, where current fastmcp servers put them (the old `meta["_fastmcp"]` still works); before, a tag filter dropped every tool of such a server.
- Claude Haiku 4.5, Sonnet 4.5, Opus 4.5 and older models no longer fail with a 400 on the default reasoning config; they get budget-based thinking (`thinking` type `enabled` with `budget_tokens`, mapped from the effort), and `output_config.effort` only on Opus 4.5.
- `compile()` without `callback_manager`, on `StateGraph` and on every prebuilt agent, now gives each graph its own new `CallbackManager` instead of one shared default.
- Non-streaming Gemini calls now report their input, output, cached and reasoning tokens, the response id and the model in LLM events, traces and the `tenxgraph.llm.tokens` metric. Before, they reported 0 tokens and an empty id and model, because the readers looked for a `usage` field that Google responses do not have.
- `temperature`, `top_p` and `top_k` are now removed for Claude models that reject them also when the model id is a Bedrock cross-region id (`us.anthropic.`, `eu.anthropic.`, `global.anthropic.`) or a Vertex id with an `@date` suffix. Before, those requests failed with a 400. Every model capability check on the Anthropic path now uses one id normalizer; the id sent to the provider is unchanged.
- `call_llm` with a Claude model and `use_vertex_ai=True` now calls Claude on Vertex, as `Agent` does, instead of the direct Claude API. This also applies to LLM-as-judge eval criteria.
- Realtime (live agent) tool calls now honour `tool_timeout`, record the tool metrics and send the model the same failure text as a normal graph run. The tool runs in its own task, so audio keeps flowing while it runs, and tools still running when the session ends are cancelled.
- `PgCheckpointer` message methods (`aget_message`, `alist_messages`, `adelete_message`, `aupdate_message_metadata`) now convert a string thread id for `id_type` `int` and `bigint`, like the other methods. Before, they passed the string to an integer column.
- An MCP tool call that fails without recovery is no longer labelled "with recovery" in the tool event.
- A tool call cancelled by `tool_timeout`, a stop or a shutdown now sends its ERROR event (`data["status"]` `"error"`, `data["duration_ms"]`, `metadata["status"]` `"Tool execution cancelled"`), local and MCP tools alike. Before, only the START was sent. The cancellation itself goes on unchanged.
- An MCP tool result with `isError` set is now an error result (`ToolResultBlock.is_error`, status `failed`), so its tool event has status `"error"`. Before, it was marked a success.
- OpenInference traces now show a system prompt given as a list of message dicts; before, they showed an empty string.
- Internal: duplicated private code was merged and the largest modules were split into smaller private ones (`pg_checkpointer.py`, `pgvector_store.py`). Every public name keeps its import path.
- A node named `start` or `end` is no longer renamed to the graph's start or end node when a run resumes from a stored `current_node`.
- In-memory checkpointer: a second `aput_tool_result` for the same tool call keeps the first result, like SQLite and Postgres.
- In-memory checkpointer: message ids are compared as text, so a message stored with id `5` is found, updated and deleted by `"5"` and the other way round.
- In-memory and SQLite checkpointers: `aget_thread_owner` returns the stored owner of a thread that has state but no thread record.

### Security

- **`mask_secrets` and `SecretRedactionFilter` mask URL passwords and tracebacks.** `scheme://user:pw@host` becomes `scheme://user:***REDACTED***@host` (also `redis://:pw@host`). The filter also masks the exception text of a traceback (`exc_text`) and `stack_info`, which it left as they were.
- The media resolver no longer logs the full external URL and exception when fetching an inline image fails. It logs the URL through `redact_url` (no query string, so no signed URL signature) and the exception type.
- `sanitize_filename` now removes control characters, zero-width characters, bidirectional overrides and isolates (such as U+202E, which made `a\u202egpj.exe` display as `aexe.jpg`) and any path part, and `validate_magic_bytes` checks the full signature table the API server uses (images, PDF, ZIP and Office files, OLE, MP3, WAV, OGG, FLAC, MP4, WebM). Odd names come out differently: an empty or `..` name becomes `unnamed`, and leading dots are removed.
- Writes to `PgVectorStore` by a caller with an identity can no longer leave a picked tenant column NULL when the identity lacks that claim (see Changed).


## [1.0.0] - 2026-11-16

The first stable release of `10xgraph`, released with `10xgraph-api` 1.0.0 and `10xgraph-client` 1.0.0.
From this version on the public API is stable: no breaking change before 2.0, and every removal
follows the deprecation policy above. Compared with 1.0.0rc7 it adds `base_url` for the Google
provider, makes Claude reasoning readable by default, and fixes tool results losing keys,
reasoning parameters sent by `ReactAgent` by default, `is_new_thread` on the in-memory and SQLite
checkpointers, and threads broken by NUL characters or lone surrogates.

Upgrading from 0.x: the `agentflow` import keeps working as a deprecated alias until 2.0. See the
release candidate sections below for every change since 0.10.

### Added

- **`base_url` now works for the Google provider.** `Agent(provider="google", base_url=...)` sets `HttpOptions.base_url` on the Gemini Developer API and Vertex AI clients, so Gemini calls can go through proxies, AI gateways such as LiteLLM, self-hosted endpoints or mock servers. Without `base_url` nothing changes.

### Fixed

- **Claude reasoning is readable by default.** Current Claude models default `thinking.display` to `"omitted"`, so with `reasoning_config=True` (or unset) the `ReasoningBlock` had an empty summary and only a signature. The default now sends `display: "summarized"`; thinking cost is unchanged (only the summary text is added). An explicit `reasoning_config` dict sends `display` only when it contains a `display` key, and a `thinking` passed in `llm_kwargs` is used as given.
- **A tool's returned dict reaches the model unchanged.** The tool node removed the keys `status`, `error`, `success` and `is_error` from a dict result (also from a model or object result) before the model saw it, so data such as `{"order_id": "1042", "status": "delivered"}` arrived without `status`. The keys are now only read to set `is_error` on the result block; they stay in the content. How an error is detected is unchanged.
- **`ReactAgent` no longer sends reasoning parameters on Chat Completions unless `reasoning_config` is set.** Its default was `True`, which counted as an explicit choice, so every request to an OpenAI-compatible server carried `reasoning_effort` and `extra_body.reasoning`. Non-reasoning models on vLLM, Ollama or Groq rejected them with a 400. `ReactAgent` now defaults like `Agent`. `StructuredOutputAgent` and `PlanActReflectAgent` had the same default and are fixed the same way. `False` or `None` still disables reasoning.
- **`InMemoryCheckpointer` and `SqliteCheckpointer` report an existing thread as not new.** `aput_thread` returned `True` on every call. It now returns `True` only when the thread is created, like `PgCheckpointer`, so `meta.is_new_thread` is correct and a thread name generator no longer renames the thread on every call.
- **A lone surrogate in message text no longer breaks a thread.** Text that is not valid UTF-8 (for example `"x\ud800y"`) was accepted, then Postgres refused the checkpoint write and every later call on the thread failed with a storage error until the state was deleted. It is now refused like a NUL character, in the same three places (input, a crashed turn loaded from the cache, `PromptInjectionValidator`), with a `ValidationError` of type `invalid_character`. Emoji and other non-BMP characters are unaffected.
- **Cloud media storage: a missing object is recognised from the stdlib download fallback.** `_is_not_found` only read `exc.response.status_code`, so the 404 raised as `urllib.error.HTTPError` (`.code`) counted as a failure and a user's first upload failed. The download also prefers `httpx2`, then `httpx`, before the blocking stdlib fallback, and the `CloudMediaStore` docstring imports `cloud-storage-manager` from its real submodules.
- **A NUL or lone surrogate in model or tool output no longer breaks a thread.** The text was saved as is, Postgres refused the write, and the run's state stayed RUNNING so every later call failed in crash recovery. The text is now cleaned (NUL removed, lone surrogates replaced by `?`) where the provider response becomes messages and stream chunks (`ModelResponseConverter`) and where a tool result is built (`ToolNode`), so streamed chunks, traces and saved state never see it (a lone surrogate in a model reply used to cut the HTTP stream and fail span export). Messages are cleaned again at the save point (`sync_data`) as a safety net for custom nodes, a warning names the thread, and a thread already stuck repairs itself on its next call. Client input is still refused.
- **A NUL or lone surrogate in a caller-supplied state value no longer breaks a thread.** The partial `state` of a run input (the API's `initial_state`) was not checked like messages, so such a value reached the state cache, the Postgres checkpoint write failed, and every later run on the thread failed too. It is now refused before anything is written, with a `ValidationError` of type `invalid_character`.
- **`CloudMediaStore` deletes an owner's index object when the owner's last file is deleted.** It used to write an empty `owners/<hash>.index.json`, which stayed in the bucket for good.

## [1.0.0rc7] - 2026-11-15

The seventh release candidate of `10xgraph` 1.0, released with `10xgraph-api` 1.0.0rc7. The model can
forget a memory by key, tracing produces one trace per run with standard span names, Anthropic
errors at stream open are retried, and multi-agent graphs on Claude no longer fail on thinking
blocks.

### Changed

- **Model memory search no longer filters by the scope's `memory_type` and `category`.** `user_memory_tool` (search) and `agent_memory_tool` used to narrow every search to the scope's type (default `episodic`) and category (default `general`), so a `semantic` memory in another category was never found. They now filter only when the model passes `memory_type` or `category`. The scope's `memory_type` and `category` stay the defaults for `remember`.
- **Memory types are strict.** An unknown `memory_type` is an error, not silently `episodic`: the model-facing tools return `{"error": "unknown memory_type 'x'; use one of: ..."}` before any write or search, their schema lists the valid types as an enum, and `UserMemoryConfig` / `AgentMemoryConfig` raise a `ValidationError` for an unknown `memory_type`.
- **Preload mode searches every memory type and category and can write.** The preload search no longer filters by the scope's `memory_type` and `category` (same rule as the tool search). With user memory enabled, `retrieval_mode="preload"` now gives the model `user_memory_tool` with `remember` and `forget` only (the schema enum lists just those; another action returns an error), and the system prompt explains them. Such an Agent needs a `ToolNode`, like postload; the `RuntimeError` names the mode. `make_user_memory_tool(memory_config, actions=...)` takes the allowed actions.

- **Tracing: one trace per run, with standard span names.** The OTEL publisher names spans after the OTEL GenAI conventions: the run is `invoke_agent 10xgraph` (was `tenxgraph.graph`), an LLM call `chat {model}` (was `tenxgraph.llm`), a tool call `execute_tool {tool}` (was `tenxgraph.tool`), and a node span carries the node's name (was `tenxgraph.node`). `gen_ai.operation.name` is `invoke_agent` or `execute_tool`, and tool spans also carry `gen_ai.tool.name`, `gen_ai.tool.call.id` and `gen_ai.tool.type`. The `START` node no longer gets an empty span. A tool span is a child of the span of the graph node that ran it. Update dashboards or filters that match the old span names.
- **Library spans nest under the run's spans.** `BasePublisher.inline` (default `False`) makes `publish_event` call `publish_inline` on the caller's path instead of a background task. `OtelPublisher` sets it, so a span exists before the LLM request or MCP call it covers starts, and events are handled in order. The LLM request, each read of the model stream and each MCP list or call run with the matching span as the current OTEL span, so spans from the provider SDK, fastmcp and `mcp` appear under it.
- **Failed LLM, tool and MCP events carry the exception.** They include `error_type`, `error_message` and `error_traceback`. Secrets are masked, the run's `UserCredential` token is replaced, the message is cut to 2000 characters and the traceback keeps its last 8000. Because they can still hold paths, DSNs or SQL, `publish_event` sends `error_message` and `error_traceback` to `"observability"` publishers only; event streams (Kafka, Redis, RabbitMQ, console) get the error type. The OTEL publisher records them as an `exception` event on the span.
- **Bounded span attributes.** An LLM span's indexed `llm.input_messages.N.*` attributes keep the most recent messages that fit under the SDK attribute count limit (`input.value` still holds every message), and at most 6 output tool calls are flattened into attributes (all stay in `gen_ai.output_messages`). A tool call with no arguments shows `{}` as its input.
- **Less noise in logs.** "No existing state found to reload" is logged at debug, not warning.

### Added

- **Warning for an unsupported retrieval strategy.** `BaseStore.supported_retrieval_strategies` (default `None`, not checked) lets a store declare what `asearch` can run; `PgVectorStore` declares similarity, text and hybrid, `QdrantStore` similarity. When a `MemoryConfig` or scope `retrieval_strategy` is not supported, one warning per store class and strategy is logged at Agent setup (or on first use for a store from DI or the preload search), since every memory search would fail. It never raises.
- **`forget` action and `memory_key` on `user_memory_tool`.** `action="forget"` with a `memory_key` deletes the memories saved under that key; it is always narrowed by the key, and a missing key is an error. `remember` with a `memory_key` replaces the memory saved earlier under that key (the key is unique per collection, user, memory type and key, so the same key under two memory types is two memories, and `forget` removes it under every type). A key longer than 128 characters is an error, never truncated. A `remember` scheduled earlier in the same turn lands before the delete. The system prompt tells the model about both. The in-memory test store's `aforget_memory` now applies `memory_type` and `filters`.

### Fixed

- **Multi-agent graphs on Claude no longer fail with `Invalid signature in thinking block`.** Each Agent node replays signed thinking only from its own replies (matched by `metadata["node_name"]`). Replies from other agent nodes keep their text and tool calls but drop their thinking. Before, a second Claude agent with a different system prompt or tools got a 400 on accounts where Anthropic enforces thinking block binding. No setting is needed.
- **Anthropic errors at stream open are retried (#361).** A 429, 5xx or connection error when the stream is opened was raised in the converter, where nothing retried it. The stream context manager is now entered inside the retry loop even when no stream idle timeout is set (then with no deadline), so the existing retries apply.
- **The Anthropic stream is closed when the consumer stops early (#361).** The converter closes the stream as soon as the reader stops, not when it is garbage collected.
- **The Anthropic SDK no longer adds a second span for every request.** 10xGraph's `chat {model}` span already covers the request and its token counts, so the SDK's own span counted them twice. The Anthropic, Vertex AI and Bedrock clients are created with the SDK's traces off when the installed SDK accepts `open_telemetry`. A developer's `open_telemetry` setting or the SDK's `ANTHROPIC_OPEN_TELEMETRY*` environment variables are kept, and the SDK span then nests under ours.
- **Error logs name the error when it has no message (#358).** An exception such as `TimeoutError()` from a pool acquire made a log line end in a bare colon. The `PgVectorStore`, `QdrantStore` and `PgCheckpointer` error logs and the non-retryable LLM error warning now fall back to the exception's `repr`.

## [1.0.0rc6] - 2026-11-11

The sixth release candidate of `10xgraph` 1.0, released with `10xgraph-api` 1.0.0rc6. Tools and MCP
servers can call services as the signed-in user, the tool results ledger is cleaned up after each
completed run, and `@tool` takes the function name as the tool name.

### Breaking

- **`@tool` no longer takes `name`.** A tool's name is its Python function name: the old `name=` showed a different name to the model, but `ToolNode` routed calls by `__name__`, so calls to the renamed tool were never routed. `@tool(name=...)` and `@tool("name")` now fail. Rename the function instead. `get_tool_metadata()` no longer returns a `name` key. The scoped factory tools (`create_file_tools`, `create_fetch_url`, `create_google_web_search`, `create_vertex_ai_search`) now have function names equal to their tool names.
- **The `mcp` extra needs fastmcp 4.1.7 and mcp 2.3 or later** (was fastmcp 2.11.3 / mcp 1.30). Per-call MCP auth depends on mcp 2.x sending each request with the caller's context. `ToolNode` itself still runs on fastmcp 3.x; only `mcp_auth=` refuses it.

### Added

- **`ToolResultBlock.name`: the tool that produced the result.** Set by `ToolNode` on every result (local, MCP, skills, handoff, errors); `None` on results saved before. The provider wire format is unchanged.
- **Eval scenarios and cases can carry a run config.** `ConversationScenario.config` is merged into the run config of the simulated conversation (an explicit `config` passed to `run` wins), so tools that read `config["user"]` work in simulations. `EvalSetBuilder.add_case`, `add_multi_turn` and `add_tool_test` take `session_input=` to set the case's `SessionInput`.
- **Calling services as the user.** `UserCredential` (`tenxgraph.core.authz`) holds the caller's raw credential in `config["credential"]`: `token: SecretStr` and `scheme` (default `"Bearer"`). It is not a pydantic model, its repr is redacted, `json.dumps` and pickling raise, and copies return the same object. `get_credential(config)` reads it (raises `TypeError` for anything but a `UserCredential`), `public_config(config)` returns the config without it.
- **Local tools get the credential by name.** A tool parameter named `credential` receives the `UserCredential` (or None), whatever its annotation, and is hidden from the model. An annotation other than `UserCredential` / `UserCredential | None` logs one warning when the tool is registered. Before/after-invoke callbacks never see it in their input data.
- **`ToolNode(mcp_auth=...)`: per-call MCP headers.** An async `(MCPAuthContext) -> dict[str, str]` runs before every MCP tool listing and tool call with the run's `identity`, `credential`, `tool_name` (None for listing), `server`, `thread_id` and `run_id`. Its headers go on that request only, through `MCPCallAuth`, an `httpx2.Auth` installed on the client's streamable HTTP or SSE transport that keeps any existing transport `auth=` underneath. One shared client serves many users at once without mixing their headers. `forward_credential` forwards the caller's own token (only for a server that accepts that same token). Needs fastmcp 4; stdio and in-memory transports are refused. `ReactAgent`, `PlanActReflectAgent`, `StructuredOutputAgent` and `AudioAgent` pass `mcp_auth` through. The MCP tool list stays cached per node and shared by all users, so it must not depend on the user.
- **Tool ledger cleanup and opt-out.** After a run completes, its tool ledger rows are deleted in the background (`aclear_tool_results(config, origin_message_ids)`, on the graph's task manager, drained by `aclose()`); only rows keyed on the run's own tool-calling messages go, so a newer run on the thread keeps its rows, and `origin_message_ids=None` clears the whole thread; paused, stopped, failed and cancelled runs keep them. `aprune_tool_results(older_than)` deletes old rows of every thread; the library never calls it, so schedule it from a worker (on Postgres with `row_level_security=True` a role that does not bypass RLS deletes nothing and a warning is logged). `@tool(record_tool_result=False)` turns the ledger off for one tool and the `record_tool_result=False` kwarg of `InMemoryCheckpointer`, `SqliteCheckpointer` and `PgCheckpointer` for all of them; the checkpointer setting wins. PgCheckpointer schema v7 adds an index on `tool_executions(created_at)` (built concurrently on an existing table); SQLite adds a `created_at` column to `af_tool_executions`.

### Changed

- **`extra_messages` are filled from the state.** `{field}` in the text of an `Agent`'s `extra_messages` is filled from the agent state, the same way the system prompt is, with no flag. They are sent after the history and never saved to `state.context`, so an app can put changing context at the end of the prompt and keep the cached prefix stable. A field that is not in the state stays as written. Existing `extra_messages` that contain `{{`, `}}` or `{identifier}` text are now formatted: use `{{` and `}}` for literal braces.
- **System prompt fill is partial.** A missing state field used to send the whole prompt unfilled; now only that placeholder stays as written and the others are filled.
- **Tracing defaults to `ObservabilityLevel.FULL`.** The OTEL, Phoenix, Logfire and LangSmith publishers and the exporter config (`"level"` unset) now send message content and graph state to the trace backend by default (was `STANDARD`). Set `level=ObservabilityLevel.STANDARD` (or `"level": "standard"`) or `SPANS` to keep content out of traces.

### Fixed

- **The run config no longer leaves the run whole.** The graph start event (`metadata["config"]`), `GraphLifecycleContext.config` and the `config` in AI, tool and MCP `CallbackContext.metadata` now carry `public_config(config)`, so the credential never reaches publishers, OTEL / Phoenix / LangSmith spans or callbacks that ship their context.

- **`RabbitMQPublisher` no longer retries forever or hangs shutdown (D-07).** It uses a plain `aio_pika.connect` instead of `connect_robust`, whose own reconnect task retried every 5 seconds forever (also after the broker refused the credentials) and, when a connection attempt was cancelled, was never closed, so the process could not exit. Refused credentials are now logged once and later events are dropped without contacting the broker. After a network failure the next attempt waits `reconnect_interval` seconds (new config key, default 5), and a connection the broker closed is opened again by the next publish. `close()` no longer waits for a connection attempt in progress, and gives the broker at most `connection_timeout` seconds to confirm the close.
- **`pass_user_info_to_mcp` sends the full caller behind the API.** The API puts an `Identity` model in `config["user"]`, and the MCP path accepted only a dict, so an MCP server received just `{"user_id": ...}` and never the tenant, roles or reach. An `Identity` (any pydantic model) is now sent as its JSON dump in `meta={"user": ...}`: `user_id`, `kind`, `tenant`, `roles`, `permissions`, `reach` and the token `claims`. A dict is still sent as is, and without either, `{"user_id": config["user_id"]}`.
- **`ToolNode` works with fastmcp 4.x.** It no longer pings the MCP server before listing tools or calling one. fastmcp 4.x negotiates MCP protocol 2026-07-28 by default, which has no `ping` method, so every MCP call failed with "MCP Server not available. Ping failed." A server that is down now fails the listing (no MCP tools offered) or the call (a generic tool error), as before, without the extra round trip per call. Tested with fastmcp 3.3.1 and 4.1.7 over streamable HTTP.

## [1.0.0rc5] - 2026-11-10

The fifth release candidate of `10xgraph` 1.0, released with `10xgraph-api` 1.0.0rc5. 10xGraph is
open-source, self-hosted infrastructure for AI applications, and this release adds the core pieces
for multi-tenant applications.

### Highlights

- **Tenant isolation in storage.** Declare `tenant_columns` (and data `extra_columns`) on
  `PgCheckpointer` and `PgVectorStore`. Values come only from the verified identity and filter every
  query; native Postgres row-level security is opt-in (`row_level_security=True`). `compile()`
  checks that the checkpointer and the store declare the same tenant columns.
- **Identity with reach.** The caller is an `Identity` in `config["user"]` with reach `own`,
  `tenant` or `all`. Reads widen with reach, writes always stay with the owner, and a thread outside
  the caller's reach raises `ThreadNotFoundError` (404 in the API). This replaces the
  `config["authz"]` block.
- **Long-term memory in the same Postgres.** `PgVectorStore` (extra `pgvector`) with similarity,
  full-text and hybrid search, and safe filters on declared columns. `Mem0Store` is removed.
- **Tracing.** A Phoenix publisher (OpenInference attributes) and OTLP export, next to OpenTelemetry,
  Logfire and LangSmith (extras `phoenix`, `otlp`, `observability`).
- **Built for teams going through SOC 2 and ISO 27001 audits.** With `10xgraph-api` (roles, tenant
  isolation, audit log, JSON logs), see the control mapping:
  https://10xgraph.com/docs/production/control-mapping

Breaking changes since rc4 and the upgrade steps are in the docs:
https://10xgraph.com/docs/project/upgrade-to-1.0

## [1.0.0rc4] - 2026-10-31

The fourth release candidate of `10xgraph` 1.0, released with `10xgraph-api` 1.0.0rc4. It is the
`1.0.0rc3` code plus a required connectivity check on checkpointers.

### Breaking

- **`BaseCheckpointer.aping()` is now abstract.** A custom checkpointer must implement `async def aping(self) -> None`: return when its backends are reachable and usable, and raise when they are not (an in-process checkpointer just returns). Keep it read-only and cheap. A checkpointer without it raises `TypeError` when created.

### Added

- `InMemoryCheckpointer.aping()`, `SqliteCheckpointer.aping()` and `PgCheckpointer.aping()` check that the checkpointer is usable. `PgCheckpointer.aping()` runs `SELECT 1`, raises `RuntimeError` when the recorded schema version is below the expected one (the message names both), then pings Redis directly, so an outage is reported and the Redis circuit breaker is left unchanged.

## [1.0.0rc3] - 2026-10-30

The third release candidate of `10xgraph` 1.0, released with `10xgraph-api` 1.0.0rc3. It is the
`1.0.0rc2` code plus a required connectivity check on memory stores.

### Breaking

- **`BaseStore.aping()` is now abstract.** A custom store must implement `async def aping(self) -> None`: return when its backend is reachable and raise when it is not (an in-process store just returns). `10xgraph-api` calls it for `/health/ready` and at startup. A store without it raises `TypeError` when created.

### Added

- `QdrantStore.aping()`, `Mem0Store.aping()` and `InMemoryStore.aping()` check the store's backend is reachable.
  `10xgraph-api` uses it for `/health/ready` and its startup check.

## [1.0.0rc2] - 2026-10-30

The second release candidate of `10xgraph` 1.0, aligned with `10xgraph-api` 1.0.0rc2 and `10xgraph-client`
1.0.0-rc.2. It is the `1.0.0rc1` code plus the changes below. If you upgrade from 0.10.x, the `1.0.0rc1`
breaking list further down applies to you as well.


### Breaking

- **Behaviour change: default reasoning is the provider's lowest effort.** `reasoning_config`
  left unset or set to `True` (the `ReactAgent` default) used to mean `{"effort": "medium"}`
  everywhere (Google `thinking_budget=8192`). It now means reasoning on at each provider's lowest
  effort that still reasons, resolved per request so a fallback model on another provider gets
  its own value: OpenAI `"minimal"`, Anthropic `"low"`, Google `"low"` (`thinking_budget=512`).
  The values live in `DEFAULT_REASONING_EFFORT_BY_PROVIDER`
  (`tenxgraph/core/graph/agent_internal/constants.py`). Pass a dict such as
  `{"effort": "medium"}` to keep the old depth; `None` or `False` still turns reasoning off.
- **OpenAI: reasoning text comes back by default, and models without reasoning still work.** On
  the Responses API, when reasoning is on and no `summary` is set, the request now asks for
  `reasoning.summary: "auto"` (before, no reasoning text came back). When the reasoning came from
  the default and the model answers with a 400 that names the reasoning parameter (for example
  gpt-4o), the call is retried once without it and the model is remembered for the process, so
  later calls skip it. An explicit `reasoning_config` dict is never dropped and still raises.
- **OpenAI: a custom `base_url` switches to Chat Completions only when Responses is missing.**
  The switch used to happen after any error, so one 429 or timeout moved the agent to Chat
  Completions for good. Now only 404, 405 and 501 switch it; other errors are raised.
- **Behaviour change: `Agent` uses the OpenAI Responses API by default.** `api_style` now
  defaults to `"responses"` (it was `"chat"`), except when `base_url` is set and `api_style` is
  not passed: then it stays `"chat"`, because most OpenAI-compatible servers only speak Chat
  Completions. An explicit `api_style` always wins. Pass `api_style="chat"` to keep the old
  behaviour. This fixes `Agent(model="gpt-6-luna", tools=...)` failing with "Function tools with
  reasoning_effort are not supported ... in /v1/chat/completions". Related changes:
  - With `api_style="responses"` and a `base_url`, a server that rejects the Responses API is
    probed once; the agent then stays on Chat Completions and logs one warning (it used to retry
    Responses and fall back on every call).
  - `output_schema` now uses `responses.parse(text_format=...)` on the Responses style instead
    of switching to Chat Completions. The result is in `Message.parsed_content` as before. Streaming
    is still turned off for these calls.
  - On Chat Completions, `reasoning_effort` (and the `extra_body` reasoning for a `base_url`) is
    sent only when you pass `reasoning_config` yourself, not for the implicit
    `{"effort": "medium"}` default.
  - The chat structured-output path calls `client.chat.completions.parse`; the
    `client.beta.chat.completions.parse` it used does not exist in openai 3.x.
  - `output_type="image"` and `"audio"` always use the images and audio endpoints, whatever
    `api_style` is.
  - The `openai` extra is now `openai>=1.93.1,<4`. openai 3.x uses httpx2, so an `http_client`
    passed through `llm_kwargs` must be an `httpx2.AsyncClient` on 3.x.
- **Tool and node timeouts are off by default.** `DEFAULT_TOOL_TIMEOUT_SECONDS` and
  `DEFAULT_NODE_TIMEOUT_SECONDS` in `tenxgraph.utils.constants` are now `None` (they were 300 s
  and 900 s). A slow tool or node runs until it finishes. Set `tool_timeout` or `node_timeout`
  in the run config to get a limit; a value you set now applies to both `invoke` and `stream`
  (the stream path used to ignore it). A run timeout is a server setting: see `10xgraph-api`.
- **Tool arguments are checked against the types the tool declares.** A value that converts
  cleanly is converted (`"5"` for an `int`, a number for a `str` parameter); a value that cannot
  convert (a list for an `int`) is refused and the model gets a failed tool result. Unknown
  extra keys are still ignored. Before, `add(a: int)` ran with whatever the model sent.
- **Published events are snapshots.** Each event is copied before it is queued, so a Kafka,
  Redis, RabbitMQ or OTEL consumer sees the values at the moment of the event. Before, the run
  loop edited the one event object after it was queued, and consumers saw the last values for
  every event. Code that relied on seeing later edits no longer does.
- **`pass_user_info_to_mcp=True` sends the user info as request metadata.** It arrives in the
  MCP call's `meta` (`{"user": {...}}`), not as a `user` tool argument. A strict-schema MCP
  server no longer rejects the call, and a server that read `user` from the arguments must
  read it from the request meta. It needs a fastmcp client whose `call_tool` accepts `meta`;
  otherwise the user info is not sent and a warning is logged.
- **`LiveAgent.arun()` raises `RuntimeError` when the same instance is already running a
  session.** `CompiledGraph.arealtime()` now runs each connection on its own copy
  (`LiveAgent.new_session()`), so concurrent connections no longer cross-wire. If you call
  `arun()` yourself, give each concurrent session its own `new_session()`.
- **A stop request is saved as `StopRequestStatus.STOPPED`.** The state of a stopped thread
  used to keep `STOP_REQUESTED`, which the next run read back from the cache and stopped at
  once. Code that checks `execution_meta.stop_current_execution` for `STOP_REQUESTED` after a
  stop must also accept `STOPPED`.
- **`mem0ai` is bounded to `>=2.0,<3`.** mem0ai 1.x is no longer supported.
- **Sync entry points raise inside a running event loop.** Sync `invoke()`, `stream()` and
  `stop()`, and sync checkpointer methods such as `get_state()`, now raise `RuntimeError` naming
  the async method to use (`ainvoke`, `astream`, `astop`, `aget_state`) when called from a
  running loop. Before, they hung the loop. Call the async method from async code.
- **Removed: `Message.reasoning`.** Reasoning lives only as `ReasoningBlock`s in
  `Message.content`; read `block.summary` (plus `signature` / `redacted_data` for Anthropic) from
  the blocks with `type == "reasoning"`. A saved state that still holds a top-level `reasoning`
  string on a message loads without error, and the string is ignored (it is not turned into a
  block). The Postgres `messages.reasoning` column is dropped (see Upgrade notes), and the
  store's `has_reasoning` metadata is now true when a message has a reasoning block with text,
  details or redacted data.

### Fixed

- **A handoff no longer reads as an unfinished transfer.** The result of the handoff call now
  tells the receiving agent it is in charge: "Transferred to WEATHER. You are now WEATHER:
  answer the user's latest request yourself, and call your tools if you need them." Before, the
  bare "Transferred to WEATHER." made Gemini reply that it would transfer the user to its tool
  and stop without calling it. Applies to the ToolNode handoff and the `SwarmAgent` handoff nodes.
- **`PlanActReflectAgent`: the user sees the planner's reply, not the reflector's review.** Every
  reflector message now carries `metadata["internal"] = True` (a step message clients may show
  collapsed; the turn's answer is the last assistant message without it). The reflector prompt
  asks for a one-line verdict ending in `[DONE]` instead of a second answer. If the planner's last
  reply has no text (tool calls only), the done verdict is not marked internal because it is the
  only text answer. Routing is unchanged.
- **Streaming: clients saw the final message instead of the deltas.** The agent, function-node
  and converter paths reused one `StreamChunk` for every item and only changed its `message`.
  Because the stream is queued before it is read, every queued chunk pointed at the last item:
  readers got the complete message once per converter item (duplicate reasoning rows, usage
  counted per copy). Each item now gets its own chunk with its own metadata dict.
- **Cancel and shutdown cleanup edge cases.** `aclose()` now waits (within its drain budget,
  reported as `cleanup_tasks` in its stats) for cancel saves and run-marker releases that
  outlived their run, so the checkpointer is not released under them. The run-marker heartbeat
  re-creates a missing marker with the new `aput_cache_value_if_absent` (Redis `SET NX`, one
  SQLite statement, in-memory under its lock; the base class falls back to get-then-put), so it
  cannot overwrite a newer run's marker. The stop, interrupt and pause saves go through the same
  ordering as the final save, so a late one cannot overwrite it. `astream` keeps the run handle
  pointed at the task of the current step, so a hard cancel reaches the step that is running.
- **Eval: a failing judge model is an error, not a 0.5 score.** The LLM judge and
  `SimulationGoalsCriterion` turned any LLM failure (bad key, unsupported provider, empty or
  invalid JSON reply) into a believable score of 0.5 with the reason "No LLM provider
  available". The criterion now reports an error with the real exception message (when every
  sample of a multi-sample judge failed; a sample that succeeds still counts).
- **Gemini memory search ranks better.** `GoogleEmbedding` now sends the Gemini task type
  `RETRIEVAL_DOCUMENT` when embedding text to store and `RETRIEVAL_QUERY` when embedding a search
  query (new `BaseEmbedding.aembed_query`, which defaults to `aembed` for other providers;
  `QdrantStore.asearch` uses it). Set `GoogleEmbedding(document_task_type=...,
  query_task_type=...)` to other Gemini task types, or `None` to send none (the old behaviour).
  Vectors stored before this change stay searchable.
- **A Redis outage no longer slows every run step.** `PgCheckpointer` skips Redis for a short
  cool-down after a connection failure and takes its usual fallback (Postgres, or no cache) at
  once, so a run no longer waits for the connect timeout on each of its Redis calls. New kwarg
  `redis_breaker_cooldown` (seconds, default 5.0; 0 disables). A cache entry whose invalidation
  was skipped is deleted when Redis is reachable again, and a cached state with no version is
  no longer served once Postgres holds a newer state.

### Upgrade notes

#### Postgres schema migration (read before the rollout)

`PgCheckpointer` now creates and upgrades its schema on first use. The upgrade from 0.10.x
includes migration v4, which changes the key of the `messages` table and builds its index
under an `ACCESS EXCLUSIVE` lock. Old and new code cannot run against the same database at the
same time: once v4 has run, every message insert from a 0.10.x pod fails.

Do not roll the upgrade pod by pod. Instead:

1. Stop all old (0.10.x) pods.
2. Run the migration (start one new pod, or call `await checkpointer.asetup()`), and wait for
   it to finish.
3. Start the remaining new pods.

A rollback to 0.10.x needs a restore of the database from before the migration; the migration
is not reversible.

#### Postgres schema version 5 (drops `messages.reasoning`)

Schema version 5 drops the unused `reasoning` column from the `messages` table. The migration
runs automatically at startup (`ALTER TABLE ... DROP COLUMN IF EXISTS reasoning`). A rolling
deploy that mixes old and new versions on one database is not supported across this migration:
old pods still write the column, so once it is dropped their message inserts fail. Use the same
stop-migrate-start steps as above.

#### Dependency minimums

The extras raise these floors. A fresh install resolves them; an existing environment must be
upgraded.

- `images`: `Pillow>=13.0.0` (was 12.2.0).
- `mcp`: `mcp>=1.30.0` (was 1.13.0).
- `otel`, `langsmith`: `opentelemetry-api>=1.45.1` and `opentelemetry-sdk>=1.45.1` (were 1.20.0).
- `mem0`: `mem0ai>=2.0,<3` (was `>=0.1.117`).

Related notes:

- `PgCheckpointer` creates its schema on first use, and `10xgraph-api` calls `asetup()` at
  boot. No separate setup step is needed.
- If you ran two graphs on one checkpointer, `compile()` now logs a WARNING for the second
  one. Use one graph per container or give each graph its own checkpointer.

### Added

- **User simulator progress events.** `UserSimulator.run(..., on_event=callback)` and
  `BatchSimulator.run_batch(..., on_event=callback)` call `callback(event, data)` with
  `turn_started`, `agent_replied`, `goals_checked`, `evaluating` and `agent_error`. A callback
  that raises is logged at debug and ignored.
- **Graceful shutdown.** `await graph.aclose(grace=None, stop_timeout=None, timeout=None)` ends
  active runs in phases: new runs are refused, runs get `grace` seconds to finish, the rest
  get a stop request and save their thread as INTERRUPTED, then anything still running is
  cancelled and background tasks are drained. Defaults come from `compile(shutdown_timeout=...)`
  (50% grace, 25% stop, 25% cancel and drain). It returns the counts of runs finished, stopped
  and cancelled, and of background tasks drained or dropped.
- `GraphClosedError` (`GRAPH_CLOSED_001`): raised by `invoke`, `stream`, `ainvoke`, `astream`
  and `arealtime` once the graph is closing or closed.
- `install_shutdown_signals(graph, ...)` in `tenxgraph.utils.shutdown`: an opt-in helper that
  connects SIGTERM and SIGINT to `graph.aclose()`. Nothing installs signal handlers unless you
  call it.
- `compile(..., owns_resources=True)`: the default is unchanged. Resources (checkpointer,
  store, publisher) are now counted per holder, so `aclose()` releases one only when the last
  graph using it closes. Pass `owns_resources=False` to keep `aclose()` from closing resources
  you manage yourself.
- `ExecutionState.run_id` records which run wrote the state. A state saved by an older version
  loads with `run_id` as `None`.
- `NothingToResumeError` (`INTERRUPT_003`, a resume sent to a thread that is not paused) and
  `InterruptPendingError` (`INTERRUPT_004`, a plain new message sent to a thread paused at
  `interrupt()`). Both are also `ValueError`, so existing handlers keep working.
- `ToolNode(max_result_chars=...)`: cuts a local tool's text result and appends a marker.
  Off by default.
- `ToolNode(mcp_include=..., mcp_exclude=...)`: allow-list and deny-list of MCP tool names. A
  tool that is hidden is also refused when called.
- `create_fetch_url(allowed_hosts)`, `create_google_web_search(model)` and
  `create_vertex_ai_search(datastore, model)`: tool factories that fix the host list, model or
  datastore in code, so the model cannot choose them.
- `RetryConfig.jitter` (default `0.25`) and `RetryConfig.max_concurrent_calls` (default `None`,
  no cap): spread retries out, and optionally cap in-flight LLM requests per provider for one
  Agent.
- `TENXGRAPH_LLM_TIMEOUT` (seconds) sets the default LLM client timeout. The old
  `AGENTFLOW_LLM_TIMEOUT` still works. A `timeout=` in an Agent's `llm_kwargs` sets it per
  agent, and Google clients now honour it.
- Message metadata `stop_issue` is set to `truncated`, `context_window_exceeded`,
  `content_filter` or `malformed_tool_call` when a provider (Anthropic, Google, OpenAI) stopped
  for one of those reasons, and a warning is logged.
- `StructuredOutputAgent` marks a reply that still fails validation after the last attempt with
  `metadata["structured_output_valid"] = False` and `metadata["structured_output_error"]`.
- Opt-in publisher setting `publish_timeout` (seconds) bounds one send; a send that times out is
  logged and dropped.
- `redis_key_prefix` option on `PgCheckpointer`: a prefix for its Redis keys, so deployments
  that share one Redis do not read each other's cache. Ids in keys are percent-encoded.
- Safe default timeouts on `PgCheckpointer`: 30 s to get a pooled connection
  (`pg_acquire_timeout`), 60 s per query, 30 s per new connection, and Redis socket timeouts
  (5 s connect, 10 s read) with a 30 s health check. Override them key by key with
  `pool_config` and `redis_pool_config`.
- Public `aclear_state_cache(config)` (and sync `clear_state_cache`) on the checkpointers.
- Storage limits: `MediaConfig.max_image_pixels` (default 50,000,000) refuses oversized images
  before decoding, and the media stores accept an opt-in size cap (`MediaTooLargeError`).
- The SQLite and in-memory checkpointers now keep the tool ledger, so a run killed mid-node does
  not run finished tools again on resume. A custom checkpointer without ledger support logs one
  warning per class.
- `compile(node_aliases={old: new})`: an opt-in map for threads stored at a node that a deploy
  renamed or removed. A thread stored at `old` resumes at `new`, in `invoke` and `stream`.
- `StoredNodeMissingError` (`GRAPH_NODE_MISSING_001`): a thread stored at a node the graph no
  longer has (and no alias covers) fails with this error, naming the node and the thread. Before,
  every run on it raised a bare `KeyError`. `10xgraph-api` answers 409.
- `StateFormatVersionError` (`STATE_FORMAT_001`): raised when stored state was written by a
  newer version than the code reads, for example after a rollback. The state is left untouched.
  `10xgraph-api` answers 500 with a message that says to upgrade.
- `ReasoningBlock.signature` and `ReasoningBlock.redacted_data` (both optional): hold the
  signature of an Anthropic `thinking` block and the payload of a `redacted_thinking` block.
- `BaseMediaStore.modify_metadata(key, fn)`: reads the metadata, applies `fn` and writes the
  result as one step. The local and in-memory stores make it atomic. The cloud stores re-read
  just before the write and retry up to 5 times, which leaves a small window.
  `BaseMediaStore.list_keys_for_owner(owner_id)` lists the keys one owner stored. A custom store
  inherits a non-atomic `modify_metadata` and a `list_keys_for_owner` built on `list_keys`.
- Opt-in `stream_idle_timeout` (per agent in `llm_kwargs`, `set_default_stream_idle_timeout()`
  or `TENXGRAPH_LLM_STREAM_IDLE_TIMEOUT`; no default) and `LLMStreamIdleTimeoutError`. A stall
  before the first chunk is retried by `RetryConfig`; a stall after any chunk is not retried.
- Cloud signed-URL downloads in `CloudMediaStore` have a 10 s connect timeout and a 60 s idle
  timeout.
- More `ToolNode` MCP options, all off or unchanged by default: `mcp_prefix` (a string put in
  front of every MCP tool name the model sees, removed again before the server call, so two
  servers with the same tool name can share a graph), `mcp_max_result_chars` (cuts one MCP tool
  result and appends a marker) and `mcp_max_description_chars` (cuts a tool description). Next to
  `mcp_include` and `mcp_exclude`, which match the server's own names without the prefix.
- `await tool_node.refresh_mcp_tools()` fetches the MCP tool list again (see `mcp_cache_tools`
  under Changed).
- Connect timeouts, each bounding only the connect and never a call: `ToolNode(mcp_connect_timeout=30.0)`
  and `GeminiLiveClient(connect_timeout=30.0)`; pass `None` to wait without a limit. The
  RabbitMQ publisher's `connection_timeout` (default 10 s) now also bounds opening the channel
  and exchange, and a failed open closes the half-open connection, so the next publish retries
  on a clean connection.
- Publisher setting `state_snapshot_limit` (see Changed).
- Opt-in cross-process LLM concurrency cap on `RetryConfig`: `distributed_max_concurrent_calls`
  (default `None`, off) limits in-flight requests per provider and model across every process
  that shares one Redis, on top of `max_concurrent_calls`. It needs `distributed_redis` (an async
  client) or `distributed_redis_url`. Also `distributed_lease_seconds` (default `300.0`) and
  `distributed_key_prefix` (default `""`). It fails open: when Redis cannot be reached a WARNING
  is logged (at most every 30 s) and the call runs without a slot, so a Redis outage never blocks
  runs. A slot is released on cancel and expires with its lease after a crash.

### Changed

- **The HTML eval report is redesigned as a scorecard.** `HTMLReporter` (and
  `ReporterConfig(html=True)`) now writes one self-contained file that opens offline: a verdict
  against the pass-rate gate, headline numbers (pass rate, average score, latency, tokens) with
  deltas against the previous run, a regression line, a cases-by-criteria matrix with pass, near
  and fail marks and changed-cell markers, filters, search and sort, a detail drawer per case
  (previous and next, keyboard, `#eval_id` deep link), run-over-run bars, a cost and latency strip,
  collapsed run details, light and dark themes, a phone layout and print styles. The previous run
  is the most recent earlier JSON report of the same `eval_set_id` in the same folder (excluding
  the current run's file); without one the page says so. The gate is read from
  `report.metadata["pass_rate_threshold"]` (set by `10xgraph eval`) and is 100% ("all cases must
  pass") when absent. Report data is embedded as JSON and rendered with text escaping, and a
  Content-Security-Policy meta tag blocks network requests and any script injected through
  report content. `HTMLReporter.to_html` takes optional `baseline_dir` and `exclude`; the private
  `_render_case` helper and the `_html_render` module are removed.

- **Every converter orders blocks the same way.** A message from the OpenAI chat, OpenAI
  Responses, Google GenAI and Anthropic converters has its blocks in the order reasoning, text,
  media (image, audio, video), tool calls. This holds for a non-stream response, each streaming
  delta and the final streamed message. Before, some stream finals and OpenAI deltas put text
  ahead of reasoning. Each delta carries only its new reasoning piece as a `ReasoningBlock`, and
  the OpenAI Responses stream now emits reasoning deltas too (it used to hold them back until
  the final message).
- **A cancelled, crashed or shut-down run leaves a usable thread.** On cancel or shutdown the
  run closes unanswered tool calls (the recorded result if there is one, else a failed result
  saying the run was interrupted), marks the thread INTERRUPTED (reason `cancelled`,
  `shutdown` or `crashed`), saves it, and re-raises the cancel. A new user message then starts
  a new turn on the repaired history; a call with no new input resumes at the saved node.
- **Crash recovery on load.** If the saved state says RUNNING but no live run owns it (the
  active-run marker now expires within 60 s and is refreshed every 20 s), the next load repairs
  the thread from the cached state, marks it INTERRUPTED with reason `crashed`, saves it, logs a
  warning and counts `tenxgraph.run.recovered`.
- The stream path (`astream`, the API path) now matches `invoke`: the tool ledger (a resumed
  run does not run finished tools again), per-tool state isolation for parallel tools,
  cancel and stop handling inside a node, before and after callbacks, node events and metrics,
  and log context ids on every line. Parallel tool results are appended in call order on both
  paths.
- `stop` works without a checkpointer or Redis: the stop check also reads an in-process flag.
- Background tasks wait up to the timeout first and are cancelled only for what is left.
- A circuit breaker in the half-open state lets one trial call through at a time.
- Retries honour `Retry-After` when it is longer than the computed delay (the next fallback is
  tried if it is longer than `max_delay`), never retry a 429 that reports a spent quota or
  spend cap, and the SDK's own retries no longer multiply the attempts.
- OpenAI streaming asks for token usage (`stream_options.include_usage`), so streamed runs
  report usage for OpenAI chat and Google.
- A provider fallback uses the fallback provider's converter and credentials. It no longer
  sends one provider's `api_key` or `base_url` to another, and it no longer rewrites the
  shared Agent while other runs use it.
- `SummaryContextManager` never starts the kept context with a tool result, counts tool
  results and images in its token estimate, and bounds the summary size.
- `PgCheckpointer` uses timezone-aware timestamps everywhere (local-time stamps are no longer
  stored), and a message that is saved again updates its tool calls, role and metadata.
- Thread delete is best effort on the cache: a Redis failure after the Postgres delete no
  longer raises, the tool ledger and cache keys are removed, and a stale cache entry cannot
  bring a deleted thread back.
- Deleting a message rewrites the saved state versions and the cache too, so the message is
  gone from the next run and from the state.
- After a Redis restore from an older snapshot, the cached state is checked against Postgres
  at run start and dropped if older. Before, every active thread failed its next turn once
  with a state conflict.
- `Mem0Store` applies the owner `user_id` last and drops the reserved filter keys `user_id`,
  `agent_id`, `app_id` and `run_id` from caller `filters`, so a `filters` value cannot replace
  the owner. `Mem0Store` works with mem0ai 2.x.
- `max_tokens` for the memory preload is now applied by the Qdrant and Mem0 stores.
- `compile()` logs a WARNING when it falls back to the in-memory checkpointer, and the shared
  anonymous user (no `user_id`) is warned once per graph. Both were debug lines.
- Importing `tenxgraph` no longer needs a home directory. The home path is resolved when first
  used.
- The module-level file tools (`file_read`, `file_write`, `file_search`) still work until 2.0
  and now log a deprecation warning that names `create_file_tools`. File writes are atomic,
  and `.git-credentials` and `terraform.tfstate` are on the default deny list.
- A duplicate tool name on one `ToolNode` logs a warning when the earlier tool is replaced.
- A tool that returns a `ToolResult` keeps its message on `invoke` as it does on `stream`.
- The `message` stream chunk can carry `data` beside the message for tool results (`status`,
  `tool_name`, `args`, `tool_call_id`), at every granularity. A consumer should not assume the
  two are exclusive.
- Pause chunks (`interrupt()`, `interrupt_before`, `interrupt_after`, client tool) are passed at
  every stream granularity, and chunk timestamps are timezone-aware.
- **Anthropic thinking is stored first in the message and replayed unchanged.** Signed
  `thinking` blocks and `redacted_thinking` blocks are kept on `ReasoningBlock` (with
  `signature` or `redacted_data`) and sent back, before the text and `tool_use` blocks, on the
  next Anthropic call. Anthropic rejects a tool turn whose signed thinking was dropped or
  edited. Other providers never receive these blocks. A message saved by an earlier version has
  no signature, so its thinking is not replayed to Anthropic.
- The core checkpointer's Redis pool is capped at 50 connections, and a caller past the cap
  waits up to 5 s for a free one (`BlockingConnectionPool`, `max_connections` and `timeout` in
  the default `redis_pool_config`). Override either key through `redis_pool_config`.
- A media folder shared by several workers now contains a `.meta.lock` file, used to serialize
  sidecar updates across processes (POSIX only).
- `CloudMediaStore` keeps a per-owner index object (`{prefix}/owners/<hash>.index.json`), so
  `list_keys_for_owner` works on S3 and GCS. Files stored before this release, or stored with no
  owner, are not in the index. `10xgraph-api` uses it for `GET /v1/files`, the per-user
  quotas and release on thread delete.
- **MCP tool lists are cached per `ToolNode`** (`mcp_cache_tools=True`, the default). The
  server's tool list is fetched once and reused, which saves a connect, ping and list round trip
  on every model call. A tool added on the server later appears only after
  `await tool_node.refresh_mcp_tools()`. A failed listing is never cached. Pass
  `mcp_cache_tools=False` to list on every call as before.
- **Large `data["state"]` in published events is replaced by a summary.** When it is over the
  publisher's `state_snapshot_limit` (JSON characters, default `65536`; `0` or `None` disables),
  `data["state"]` becomes `{truncated, bytes, fields, context_count, context, context_summary,
  execution_meta}`: `context` lists the `message_id` and `role` of the last 50 messages (system
  messages kept up to 8 KiB), `context_summary` is cut to 1000 characters and `execution_meta` is
  kept if under 8 KiB. `data["messages"]` is not bounded. A queued event no longer holds the
  full state during a broker stall.
- **Realtime tool calls run once per thread.** A tool call from a live session is recorded in the
  tool ledger under the thread id, a hash of the tool name and arguments, and the provider call
  id. A new session on the same thread that re-sends an identical call gets the recorded result
  instead of running the tool again. With no thread id the key falls back to the session id, and
  a call with no provider id cannot replay.

### Fixed

- **Multi-agent handoffs no longer leave an unanswered tool call.** `SwarmAgent` routed a
  `transfer_to_<name>` call straight to the target without a tool result, so the target's
  request ended on the caller's assistant tool call: Gemini answered with an empty reply
  (`NODE_004`), OpenAI and Anthropic reject it. Each member with handoff targets now has a
  `<NAME>_HANDOFF` node (`TRIAGE -> TRIAGE_HANDOFF -> PLANNER` in the graph) that answers every
  tool call of the handoff message before the target runs: "Transferred to <target>." for the
  handoff and "Not run: control was transferred to <target>." for a second handoff call in
  the same message. The results are saved to state and the
  messages table like any node output. A handoff now takes one more graph step, which counts
  toward `recursion_limit`. `SupervisorTeamAgent` requests no longer end on an assistant turn:
  the supervisor's request (after a worker's reply) and a later worker's request (after the
  previous worker's reply) get one transient user message that is never saved. Worker nodes now
  wrap the agent you pass in (`graph.nodes[name].func.agent`).

- **Realtime (AudioAgent) sessions now save their transcripts and state.** A live
  `gemini-3.8-live` session left its thread with no messages and no state: transcripts were
  saved only on a transcription chunk marked `finished`, which Gemini Live does not send (a
  turn just ends with `turn_complete`), so the text stayed in a buffer and was dropped when the
  session ended. Now the end of each turn saves the user's and the model's text (one message
  each, plus one complete transcript event per side for the client), a barge-in keeps what the
  user said and drops only the model's cut-off reply, and the end of a session (also a client
  that disconnects mid-turn) saves what is left. The session also saves its state as the
  thread's checkpoint after each turn. A session now starts from the thread's saved state (a
  later session or text turn continues the conversation instead of overwriting it) or from a
  deep copy of the graph's state: sessions used to append to one shared state object, so
  concurrent users' transcripts could mix. Audio is still never stored.

- **A handoff no longer drops the other tool calls of its message.** OpenAI often calls a tool
  and a handoff together (`get_weather` + `transfer_to_planner`). The handoff used to answer
  the tool call "Not run", so the target had no weather and handed back: a live `gpt-6-luna`
  swarm bounced WEATHER, PLANNER, WEATHER, PLANNER. The other calls now run first (in the
  ToolNode handoff path and, through the member's `<NAME>_TOOL` node, in `SwarmAgent`), then
  control moves on and the target sees their results. A second handoff call in the same
  message still gets "Not run: control was transferred to <target>.", and that tool message
  carries `metadata["not_run"] = True` (the playground shows it as "Skipped").

- **`SupervisorTeamAgent` no longer re-dispatches workers that already answered.** The
  supervisor's request held the workers' replies as unlabelled assistant turns, followed by its
  past decisions replayed as bare `WEATHER` / `PLANNER` assistant turns; it could not tell who
  said what or that the user was answered (a live Gemini run ran WEATHER, PLANNER, WEATHER,
  PLANNER, PLANNER). Its own call now sees earlier turns as plain text and one user message
  naming each worker's reply in order ("WEATHER replied: ...") and the workers already run.
  Naming the worker that just ran again counts as `FINISH`. When the supervisor finishes before
  any worker ran (a greeting), a new `RESPOND` node answers the user, so the turn is never
  blank. `RESPOND` and `PRE_SUPERVISOR` are now reserved worker names.

- **`StructuredOutputAgent` with tools now works on Google.** Gemini cannot combine function
  calling with a JSON output schema in one request, so the prebuilt agent failed on the first
  message. On Google with tools it now runs GENERATE (tools, plain text) then a FORMAT step
  (schema, no tools) that turns the conversation into the schema; validation and REPAIR loop
  over FORMAT. OpenAI, Anthropic and Google without tools are unchanged. The `Agent` guard for
  tools plus `output_schema` on Google is unchanged.

- **`PlanActReflectAgent` no longer loops on empty replies.** The reflector's request used to end
  with the planner's assistant message (and a later planner request with the reflector's), which
  makes Gemini return an empty reply and Anthropic drop the turn. Both now get one transient user
  message at the end of the request (never saved to state), so a greeting such as "HI" ends after
  2 LLM calls. `[DONE]` is recorded in a per-turn flag and removed from the saved reply, and an
  empty reflector reply ends the turn instead of looping to `max_iterations`.
- **Empty model replies are retried once, then fail the node.** An `Agent` reply with no text, no
  tool calls and no media (reasoning alone counts as empty) is no longer saved. The call is
  repeated once, with a warning that names the node, the model and the tokens the empty call
  used; a second empty reply raises a `NodeError` (`NODE_004`). Streaming holds back the empty
  final message, so no half-built reply reaches state. Saved empty assistant replies in old
  threads are skipped when the request is built (a reasoning block with an Anthropic signature is
  kept).
- **Tool result messages carry `metadata["node_name"]`**, and so do assistant replies on the
  `ainvoke` path (they only had it when streamed), so clients can group a turn by node.
- **A cancelled run releases its thread only after its cancel save.** Under a level-triggered
  cancel (anyio, Starlette on a client disconnect) the INTERRUPTED save used to go on in the
  background while the active-run marker was already released, so a quick next run on the
  thread could race it. The waiter now waits for the save (up to 10 s) while cancelled, inside a
  shielded anyio scope when anyio is loaded, then re-raises the cancel; the marker release is
  waited for the same way. A cancel during the run's own save waits for that save instead of
  starting a second one beside it, and a run whose COMPLETED state was saved stays completed.
  The INTERRUPTED event is published after the save and carries the saved state. Detached
  cleanup is cancelled (ERROR log) after 20 s. `aend_run` clears the marker and stop request
  with a compare-and-delete in one step (new `BaseCheckpointer.aclear_cache_value_if`, atomic in
  the in-memory, SQLite and Redis caches), and the run heartbeat restores its own missing marker.
- **Evals: tool arguments in a trajectory are the ones the model sent.** The recorded args used
  to include injected parameters (`emit`, `config`, `store`, an `Inject[...]` service, ...), so
  an exact `check_args=True` trajectory failed for any tool that declared one. The collector now
  records the call's own arguments and drops every name in `INJECTABLE_PARAMS`.
- **Evals: `EvalCaseResult.expected`.** Each case result now carries what the case expected
  (`response`, `tool_calls`, `node_order`, `input`), so a JSON report shows the expectations next
  to the outcome, failures included. Older reports without the field still load.
- **Evals: `SimulationResult.duration_seconds`.** `UserSimulator.run` now times the whole
  simulation, so callers that build case results from simulations no longer report `0.0s`.
- The user simulator no longer duplicates history on a graph with a checkpointer. It sent the
  whole conversation every turn, and each resend got new message ids, so the thread grew by
  1, 1+2, 1+2+3 messages. With a checkpointer only the new user message is sent; without one
  the full history is still sent.
- The Gemini call used by evaluation (`tenxgraph.core.llm.caller`) joins the text parts itself
  instead of reading `response.text`, so the "non-text parts in the response" warning is gone.
- Async id factories (`AsyncIDGenerator`) work for `Message()` and for run and thread ids.
- Sync `invoke()` and `stream()` wait up to `shutdown_timeout` (default 30 s) for background
  events, such as publisher events, before they return. Before, that work was dropped.
- A stopped thread resumes, and later messages are no longer dropped. A stop no longer loses
  the output of the node that was running.
- Streamed runs that pause (`interrupt()`, `interrupt_before`, `interrupt_after`, client tool)
  keep the run's messages in the messages table. Before, a pause saved none of them.
- Resuming a thread paused at `interrupt()` works on `PgCheckpointer`. It failed with
  `user_id must be provided in config` on the HTTP and WebSocket routes.
- A handoff gives the target agent a tool result for the handoff call. Before, the context ended
  with an unanswered tool call, which OpenAI and Anthropic reject.
- `PlanActReflectAgent` with tools no longer sends an unanswered tool call to the reflector.
- The recursion limit is exact (it was off by one), the turn after a recursion error is no
  longer swallowed, and `astream` raises `GraphRecursionError` instead of a pydantic
  `ValidationError`.
- `invoke` no longer sends the messages of a resume twice, and a cancel that arrives while the
  run is already cancelling is no longer absorbed.
- Stream runs log the run, thread and user ids, and log context ids no longer leak from one run
  to the next.
- A stop request that fails because Redis is down is no longer lost.
- OpenAI chat streaming no longer saves a half answer as complete when the connection drops or
  a 429 arrives mid-reply; the error is raised.
- Anthropic: a `max_tokens` stop that ends in a `tool_use` block no longer runs the tool.
- Deeply nested tool arguments return a tool error instead of failing the run with
  `RecursionError`.
- Google: `output_type="audio"` works, and a bad `data:` URL no longer fails the run.
- OpenAI batch `results()` includes failed requests from the error file.
- A reranker error in `RAGAgent` no longer fails the run.
- Swarm and supervisor member names no longer have to be upper case, and a supervisor `FINISH`
  is matched as a whole word, not as a substring of a worker name.
- `@tool(name)` works as documented, bound methods are supported, and the converter handles
  `mpeg` and `x-wav` audio, `file_id` image parts and `resolve_media_refs` correctly.
- `QdrantStore` filters on `user_id` and `thread_id` equal to `0`. The in-memory tool ledger is
  scoped to the thread owner.
- `OpenAI` embeddings: `text-embedding-3-large` maps to 3072 dimensions, and
  `text-embedding-ada-002` and other common models are known.
- `SqliteCheckpointer` rolls back a failed write, and claiming a new thread and writing it are
  atomic.
- Redis `alist_cache_keys` no longer matches keys that only share a prefix, and a retry after a
  lost commit acknowledgement is no longer a `StaleStateError`.
- The cloud media store no longer reports a delete as done when only the sidecar was removed,
  and logs errors it used to hide.
- `LocalFileMediaStore` writes data and sidecar files through a temp file and a rename, so a
  crash no longer leaves a truncated file. Deleting a thread's media also removes the Google
  File API uploads recorded for it.
- Realtime: transcript saves no longer overwrite the thread's metadata and name after a
  transient read error, setup failures and cancels no longer leak a billed Gemini session, and
  tool calls with non-object arguments return an error result.
- Kafka and Redis publishers retry after a failed first start and stay closed once closed. A
  late event after close no longer reopens a connection.
- An OTEL LLM span ends on failed and streaming calls, so the span registry no longer grows.
  A streaming span ends with the stream and carries the token usage, finish reason and model
  of the final message.
- README: dropped the pre-1.0 line and corrected the stream format.
- A running LLM call renews its slot in the distributed concurrency cap
  (`distributed_max_concurrent_calls`) every third of `distributed_lease_seconds`, so a call that
  outlives the lease keeps counting against the cap. Before, a slow call lost its slot. A renewal
  error is logged and does not fail the call.
- A stalled stream is retried before its first chunk and never after it (see `stream_idle_timeout`
  under Added), so streamed output is not duplicated.
- The `END` event of an MCP tool call carries the result that `after_invoke` returned, like a
  local tool. Before, it carried the raw MCP result.
- `CloudMediaStore.get_direct_url` takes the signed URL's file extension from the stored
  metadata. The caller's `mime_type` is ignored.
- Link updates on media (`modify_metadata`) are atomic on the local and in-memory stores, so
  concurrent workers no longer lose thread links.

### Security

- Exceptions redact secret-looking keys (`api_key`, tokens, passwords) and URLs in their
  context before logging it.
- Node error events no longer carry the text of provider or other foreign exceptions. The event
  shows the exception type and says the details are in the server log; the full text is logged.
- Log lines neutralise CR and LF in model-controlled values such as tool names.
- `Mem0Store` cannot be pointed at another user by a client `filters` value (see Changed).
- Dependency floors now exclude versions with known advisories: Pillow 13.0.0, mcp 1.30.0,
  OpenTelemetry 1.45.1. See Upgrade notes.
- `PromptInjectionValidator` strict mode no longer blocks ordinary text.

## [1.0.0rc1] - 2026-10-28

First 1.0 release candidate. The public API is now stable under the versioning policy above,
and the version is aligned with `10xgraph-api` and `10xgraph-client` 1.0. This candidate is
the 0.10.3 code plus the hardening round listed below, which includes the breaking changes
here. Each bullet gives the migration; the detailed entry further down has the full text.

### Breaking

- **The graph-level memory API is removed** (`MemoryIntegration`, `create_memory_preload_node`,
  `get_memory_system_prompt`, `memory_tool`). Pass `Agent(memory=MemoryConfig(...))` instead.
  See Removed.
- **`fetch_and_cache` is removed** from `tenxgraph.storage.media.temp_cache`. Download through
  `fetch_media_url` with a `MediaFetchPolicy`. See Removed.
- **Store operations with a missing or empty `user_id` now raise `ValueError`**, on `QdrantStore`
  and `Mem0Store`. Pass a concrete `user_id`, or `system_user_id(name)` for shared data. Re-index
  records written with an empty owner. `RAGAgent` now searches as
  `system_user_id("knowledge_base")` unless `store_config` sets `user_id`, and
  `store_config_builder` output must include `user_id`. See Changed and the Q5 entry in Security.
- **Agent memory is owned by `system_user_id(agent_id)` (or `app_id`), not the current user.**
  `Agent(memory=...)` raises `ValueError` if agent memory is enabled with neither id. Memories
  written under a user by the old behaviour are not found; re-store them. See Security.
- **A `collection` in the run config no longer overrides the memory scope's collection.** Set
  `collection` on `UserMemoryConfig` / `AgentMemoryConfig`. See Security (Q6).
- **`PRELOAD` memories are no longer a system message.** They arrive as a fenced block in the
  latest user message of each request and are never saved to `state.context`.
  `Agent._build_memory_prompts` is replaced by `Agent._build_memory_block`; prompts or tests that
  look for the `[Long-term Memory Context]` system message need updating. See Security.
- **`RAGAgent` changes its context handling.** Retrieved documents go into a request-only block,
  `state.context` is no longer rewritten, and `execution_meta.internal_data["rag_docs"]` and
  `_RAG_DOCS_KEY` are gone. A custom agent passed to `RAGAgent` must accept the keyword-only
  `request_blocks` argument on `execute`, or `RAGAgent` raises `TypeError`. See Security.
- **Skill and memory text is no longer run through `str.format`.** Only your own `system_prompt`
  is interpolated, and a bad placeholder is logged instead of failing the run. Remove any
  reliance on `{placeholder}` expansion inside skill or memory text. See Security.
- **Handoffs need a registered handoff tool.** A `transfer_to_<X>` call only jumps if a tool made
  with `create_handoff_tool` is on that ToolNode; a `Command.goto` to an unknown node raises
  `GraphError` (`GRAPH_007`). `SwarmAgent` now enforces `can_handoff_to`. See Security and
  Fixed.
- **Tools hidden by `tools_tags` can no longer be called.** Calls to a tool the Agent did not
  advertise return "Tool not found". Add the tag or the tool if the call was intended. See
  Security.
- **An MCP tool with the same name as a local or remote tool raises `ValueError`.** Rename one of
  them. See Security.
- **Parallel tool calls are capped at 10 per turn by default.** Set `max_parallel_tool_calls` in
  the run config, or `TENXGRAPH_MAX_PARALLEL_TOOL_CALLS`, to change it. See Security.
- **Unexpected tool errors no longer reach the model verbatim.** The model sees
  `Tool '<name>' failed with an internal error (reference <ref>)` and the full error is logged.
  A tool that wants the model to see a message must return it as a string; a raised
  `ValueError` is no longer shown. See Security.
- **A tool call with invalid JSON arguments is answered with a tool error** instead of running
  with empty arguments. See Fixed.
- **Multi-agent loop limits are per turn.** `max_rounds`, `max_iterations` and `max_attempts`
  reset on each new turn instead of being a lifetime budget per thread. See Fixed.
- **Resume is checked.** A `resume_interrupt_id` that is not the pending interrupt's raises
  `InterruptMismatchError`, and a value that fails the interrupt's `response_schema` raises
  `ResumeValidationError`. See Security.
- **File tools refuse secret files and `file_search` stays inside the root.** `.env`, keys,
  `.ssh`, `.aws`, `.git` and similar paths are refused or skipped for any root; use
  `create_file_tools(root, deny=..., use_default_deny=False)` to change that. Prefer
  `create_file_tools(root=...)` to the run-config root, which is deprecated. See Security and
  Deprecated.
- **`fetch_url` no longer follows redirects to internal addresses or uses `HTTP_PROXY` /
  `HTTPS_PROXY`.** Fetches that relied on a proxy or on an internal redirect now fail. See
  Security.
- **Client-supplied media URLs are fetched under a `MediaFetchPolicy`.** Only `http` and `https`
  to public hosts, 20 MB, 10 s, and `image/*` and `application/pdf` by default. Audio and video
  links on Google graphs stop downloading until you allow those content types; pass
  `compile(media_policy=MediaFetchPolicy(...))`. The private `_convert_to_google_format` no
  longer downloads. See Security and Changed.
- **`CloudMediaStore` raises `ValueError` for storage keys that are not 32 lowercase hex
  characters.** Objects stored under other keys by custom code are no longer reachable through
  the store. See Security.
- **Local media and the SQLite checkpointer create owner-only files** (`0o700` folders, `0o600`
  files). Other OS users or services that read them lose access; widen the mode yourself if
  that is intended. See Security.
- **Checkpointer list methods validate paging.** `alist_messages` and `alist_threads` raise
  `ValueError` for a negative `limit` or `offset`, and an explicit `limit` is lowered to
  `MAX_LIST_LIMIT` (1000). See Security.
- **`PgCheckpointer` schema version 4 changes the messages primary key to
  `(thread_id, message_id)`**, and `aget_message` / `adelete_message` require `thread_id` in the
  config. The migration runs automatically on first setup. `aget_tool_result` is scoped to the
  thread owner. See Security and Changed.
- **Checkpointers apply the owner rule to state-cache writes**, and the in-memory checkpointer
  returns copies of state, so mutating a loaded state no longer changes the store until you save
  it. See Security and Fixed.
- **Tool metrics label unknown tools as `"unknown"`** instead of the model-invented name. See
  Security.
- **`PromptInjectionValidator` behaves differently.** Non-strict mode scans only the first
  `max_length` characters, strict mode now raises on bad base64, and text in other languages is
  no longer rejected. See Security and Fixed.
- **`QdrantStore.aforget_memory` applies `memory_type`, `category` and `filters`**, and
  `Mem0Store.aforget_memory` raises `ValueError` if any of them is passed. The `qdrant` extra
  needs `qdrant-client>=1.10.0` and a Qdrant server 1.10 or newer. See Fixed.
- **The old example folders and the `a2a_sdk` example are removed**; use the reorganised
  `examples/` folders. See Changed.

### Security

- **Tool metrics no longer label by model-invented tool names.** `tenxgraph.tool.calls`,
  `.duration`, `.timeouts` and `.errors` carried the `tool` attribute from the name the model
  wrote, before any check that such a tool exists, so a model emitting many made-up names created
  an unbounded number of series. The label is now the real name only for a tool the ToolNode can
  run (local, MCP, configured or per-run client, handoff), and `"unknown"` otherwise. The call
  still returns the usual "Tool not found" result.
- **`RedisPublisher` connection errors no longer include the Redis password.** The error text
  shows the URL through `redact_url` (userinfo, query and fragment removed), so
  `redis://:s3cret@host:6379/0` appears as `redis://host:6379/0`. `redact_url` now also keeps
  IPv6 hosts in brackets and returns `<invalid url>` for a string with no scheme or host.
- **Checkpointer list methods validate and bound paging.** `alist_messages` and `alist_threads` on
  the SQLite, in-memory and Postgres checkpointers now raise `ValueError` for a negative `limit`
  or `offset` (a negative `limit` used to drop the last row) and lower an explicit `limit` to
  `MAX_LIST_LIMIT` (1000, in `base_checkpointer`, the same cap as the API). `limit=None` or `0`
  still returns everything. SQLite applies `LIMIT`/`OFFSET` and the owner filter in SQL instead of
  loading every row (with `search`, rows are streamed and reading stops once the page is full).
- **`PgCheckpointer` tool-ledger reads are scoped to the thread owner.** `aget_tool_result`
  now applies the same owner filter as the message reads: with `enforce_user_isolation=True`
  (the default) or an `authz` scope of `owner`, a caller naming another user's thread gets no
  recorded result. With isolation off the query skips the ownership join. Writes were already
  checked.
- **`PromptInjectionValidator` no longer backtracks for minutes or hours on crafted input.**
  The `ignore` / `disregard` / `forget` / `override` patterns took polynomial time on long
  whitespace runs (CWE-1333), and `validate()` runs them on the event loop, so one message
  could block a server. They and the delimiter, `<system>` and template patterns now match in
  linear time. `max_length` is enforced before any pattern runs: non-strict mode, which used to
  scan input of any length, now scans only the first `max_length` characters.
- The `<think>`, `<reasoning>` and `<thought>` tag parsers used on model output now run in
  linear time instead of quadratic time on unclosed tags.
- **`fetch_url` no longer follows redirects to internal addresses.** It checked only the first
  host, then let urllib follow redirects anywhere, so a public page that redirected to
  `127.0.0.1` or `169.254.169.254` was fetched and returned to the model. It also resolved the
  name twice, which DNS rebinding could exploit. Every redirect hop is now checked (5 at most),
  the connection goes to the exact address that was checked, and an address must be globally
  routable, which also rejects 100.64.0.0/10 (shared address space, including Alibaba Cloud
  metadata) and the NAT64 and IPv4-compatible forms of internal addresses. `fetch_url` no
  longer uses `HTTP_PROXY` / `HTTPS_PROXY`.
- **New `create_file_tools(root)`** returns `file_read`, `file_write` and `file_search` locked to
  a directory set in code. The module-level file tools read their root from the run config
  (`file_tool_root` / `workspace_root`), so anyone who can set the run config could point them
  at any directory on the server.

- **Handoffs only go where a registered handoff tool says.** Any tool call named
  `transfer_to_<X>` used to jump the run to node `<X>`, so a model steered by prompt injection
  could skip edges and approval steps. A handoff now needs a tool made with
  `create_handoff_tool` registered on that ToolNode; other `transfer_to_*` calls are normal tool
  calls. A `Command.goto` to a name that is not a node or END raises `GraphError`
  (`GRAPH_007`) instead of a raw `KeyError`.
- **Tools hidden by `tools_tags` can no longer be called.** The Agent advertised only the tagged
  tools, but the ToolNode ran any registered name the model guessed. The Agent now records the
  advertised names on its message (`metadata["allowed_tools"]`) and other calls get the usual
  "Tool not found" error.
- **An MCP tool with the same name as a local or remote tool raises `ValueError`.** The MCP tool
  used to win silently, so calls meant for a local tool went to the MCP server.
- **Parallel tool calls are capped.** One model turn with hundreds of tool calls started them
  all at once, each with its own copy of the state (300 calls took 2.4 GB). At most
  `max_parallel_tool_calls` run at once: set it in the run config, or with the
  `TENXGRAPH_MAX_PARALLEL_TOOL_CALLS` env var; the default is 10.
- **`file_search` no longer follows symlinks out of the workspace root.** A symlink inside the
  root that pointed outside it was searched, and matching lines from the outside file were
  returned as previews. Each file is now resolved and must stay under the root, the same rule
  `file_read` applies.
- **Tool failures no longer send the raw exception text to the model.** An unexpected error in
  a local or MCP tool put its message (database URLs, file paths, SQL errors) into the tool
  result and events. The model now gets `Tool '<name>' failed with an internal error
  (reference <ref>)`, and the full error with the same reference is logged server-side.
  Argument errors, "Tool not found" and timeouts still reach the model as before. A tool that
  wants the model to see a message should return it as a string; a raised `ValueError` is no
  longer shown verbatim.
- **Memory and skill text is no longer run through `str.format`.** Skill prompts and long-term
  memory were appended to the system prompts before `{placeholder}` interpolation, so a stored
  memory such as `{execution_meta[current_node]:>200000000}` built a 200 MB prompt, `{context.x}`
  failed every turn, and `{execution_meta}` pasted internal state into the prompt. Only your own
  `system_prompt` is interpolated now; skill and memory text is added after, unchanged (new
  `convert_messages(extra_system_prompts=...)`). A bad placeholder in your own prompt is logged
  and left as is instead of failing the run.

- **The in-memory checkpointer now stores and returns copies of the state.** `aget_state` handed
  out the stored object itself, so a request that was rejected afterwards (for example a new
  message sent to a paused thread) had already merged its input into the stored state. Mutating
  a loaded state no longer changes the store until you save it. This costs one extra copy per
  state read and write.
- **Message ids are unique per thread in Postgres.** `messages.message_id` was the primary key on
  its own, so a user could claim an id that another thread needed later and make that thread's
  checkpoint fail. The key is now `(thread_id, message_id)`. The same id in two threads is
  allowed, and a re-save inside one thread still updates the message.

- **Client-supplied media URLs are no longer downloaded blindly.** On Google graphs and the
  Google File API / inline-bytes paths the server downloaded the URL a client sent, with
  `urllib` or aiohttp: `file:///app/.env`, `http://169.254.169.254/` and `http://localhost:6379`
  all worked, there was no size cap, and the Google conversion blocked the event loop. All four
  download points (`agent_internal/google.py` for images and for documents and video,
  `MediaRefResolver._fetch_external_url` and `MediaResolver._fetch_external_url`) now go through
  `fetch_media_url` and a `MediaFetchPolicy`. Only `http` and `https` are downloaded, the host
  must resolve to public addresses only (cloud metadata addresses are never reachable, not even
  with the private-host opt-in), the connection is pinned to the checked address, every
  redirect is checked again (5 at most), and a size cap (20 MB) and a timeout (10 s) always
  apply. The response Content-Type must match the policy (`image/*` and `application/pdf` by
  default). The download runs off the event loop. A refused or failed URL still becomes a
  `[Failed to load image]` / `[Failed to load media]` text part, and the warning logs the URL
  without its query string. `gs://` URLs are still passed through to Vertex AI unchanged by
  the converters; `MediaFetchPolicy.check_url` lets an API reject them unless the bucket is in
  `allowed_gcs_buckets`, because Vertex AI reads `gs://` with the server's own credentials.
  Behaviour change: audio and video links on Google graphs stop downloading until you allow
  those content types in the policy.
- **`CloudMediaStore` validates storage keys.** It now applies the rule `LocalFileMediaStore`
  already used (32 lowercase hex characters) before building any object path, including in
  `get_direct_url`, which signed whatever path a key gave it when `mime_type` was passed. A
  non-hex key raises `ValueError`. The legacy `agentflow-media` prefix keeps working for valid
  keys. An object that was stored under a non-hex key by custom code would no longer be
  reachable through the store.
- **Local media and the SQLite checkpointer create owner-only files.** `LocalFileMediaStore`
  creates directories with mode `0o700` and data and sidecar files with `0o600`. The sidecar
  holds the owner id and the original filename. `SqliteCheckpointer` creates the database
  folder with `0o700` and the database file with `0o600` before connecting; SQLite gives the
  `-wal` and `-shm` files the mode of the database file. Existing files and folders keep their
  mode. The process umask can only make the modes stricter. Other OS users or services that
  read these files (for example a web server user serving uploads) lose access. No effect on
  Windows.
- **File tools hide secret files.** `file_read`, `file_write` and `file_search`, and the tools
  from `create_file_tools(...)`, now refuse or skip `.env`, `.env.*`, `*.pem`, `*.key`,
  `*.p12`, `*.pfx`, `*key*.json`, `service_account*.json`, `id_rsa*`, `id_ed25519*`, `.netrc`,
  `.npmrc`, `.pypirc` and anything under `.ssh`, `.aws`, `.gnupg` or `.git`, for any root
  including the working-directory default. Matching uses the resolved path and ignores case,
  so symlinks, `..` and case tricks cannot reach them. Read and write return the same "path is
  not allowed" error whether or not the file exists, and search never shows hidden names or
  contents. `create_file_tools` gains `deny=` to add glob patterns and `use_default_deny=False`
  to opt out of the defaults.
- **A resume is now tied to the interrupt it answers and checked against its schema.** A
  retried or stale `{"resume": value}` used to answer whatever prompt was pending, so a double
  click could approve the second prompt of a node that calls `interrupt()` twice, and `{"x":
  "no"}` passed for a boolean schema. Resume input can now carry `resume_interrupt_id`; an id
  that is not the pending interrupt's raises `InterruptMismatchError` and records nothing. The
  value is validated against the interrupt's `response_schema` before it is recorded, and a
  failure raises `ResumeValidationError`. A `None` resume (cancel) is never validated. Both
  errors are also `ValueError`s.
- **A new run no longer erases a stop request meant for a run that is still going.** Starting a
  run cleared the thread's stop flag, so stopping run 1 and starting run 2 before run 1 noticed
  left run 1 running (a runaway tool loop could not be stopped). A stop request now records the
  run it targets, and a new run clears only a stale request.
- **`PRELOAD` memories are no longer a system message.** They were added as a
  `[Long-term Memory Context]` system message, so one poisoned memory (text a tool wrote after
  reading a web page) ran with system rank in every later thread of that user, and because it
  changed each turn it also broke provider prompt caching of the whole history. They now go
  into the latest user message of the request as a separate text part before the user's own
  text, inside a `<user_memories_xxxxxxxx>` block with a random suffix per request, a line
  saying the notes are background information and not instructions, and any `<user_memories`
  text inside a memory escaped. The block is added to the request only: it is never saved to
  `state.context`, so the next turn moves it to the newest user message. Image, video and audio
  output agents get no block. In `LiveAgent` the same fenced block stays in the session
  instruction. `Agent._build_memory_prompts` is replaced by `Agent._build_memory_block`, and
  the memory system prompts describe the new placement. The search runs once per graph
  invocation instead of once per model call: the finished block (or an empty result) is cached
  per Agent under the run's `run_id` and the latest user message, so every model call of a tool
  loop sends the identical block, and the next `invoke`/`stream` call, including a resume,
  searches again. The cache is bounded (256 entries per Agent) and is never saved to state or
  the checkpointer. Without a `run_id` (an Agent called outside a compiled graph) nothing is
  cached.
- **`RAGAgent` no longer breaks out of its context wrapper or saves retrieved documents into
  the thread.** Chunks went into an unescaped `<context>` tag, so a chunk containing
  `</context>` ended the block, and `SYNTHESIZE` replaced the user's message in
  `state.context` with the augmented text: the documents were saved, the thread grew every
  turn, and the original message's images and files, id and metadata were lost. The documents
  now go into a `<retrieved_documents_xxxxxxxx>` block (random suffix per request, a line
  saying they are reference material and not instructions, any `<retrieved_documents` text in a
  chunk escaped) that is added to the latest user message of the outgoing request only, after
  any memory block and before the user's text. `state.context` is not modified. The same helpers
  (`wrap_request_block`, `inject_request_blocks` in `utils/converter.py`) now serve memories and
  documents. `Agent.execute` and `BaseAgent.execute` take a keyword-only
  `request_blocks: list[str] | None`; a custom agent passed to `RAGAgent` must accept it
  (`RAGAgent` raises `TypeError` otherwise). Image, video and audio output agents get no block.
  The document list is no longer written to `execution_meta.internal_data["rag_docs"]` (the
  `_RAG_DOCS_KEY` constant is gone): `RAGAgent` keeps it in a bounded per-run cache (256
  entries, keyed by `run_id` and the user text), written by `RETRIEVE`, updated by `RERANK`,
  read by `SYNTHESIZE`. If the entry is missing (a restart between nodes, eviction, or no
  `run_id`), `SYNTHESIZE` retrieves and reranks again instead of answering without documents.
- **Long-term memory stores no longer fail open on an empty `user_id` (Q5).** `QdrantStore`
  dropped the user filter when `user_id` was empty, so `asearch` and `aget_all` returned every
  user's memories and `aforget_memory` with only a `thread_id` deleted across users. Every
  store operation (search, get, get_all, store, update, delete, forget) now raises `ValueError`
  ("user_id is required for memory operations; use system_user_id(name) for shared data") when the
  `user_id` is missing, `None`, empty or blank. Only the authz policy `scope="none"` still
  skips the user filter on reads. Writes and `aforget_memory` need a concrete `user_id` even
  then, so a record never has an empty owner and a forget never wipes the whole collection.
  `Mem0Store` raises the same message.
- **Shared agent memory was searched as the current user.** `agent_memory_tool` and the preload
  block merged the run's `user_id` into the agent-scope config, so shared agent memory was only
  found under the user who wrote it. Agent scope now uses a reserved shared owner,
  `system_user_id(agent_id)` (or `system_user_id(app_id)`), so one agent's shared memories are
  not mixed with another's. `Agent(memory=...)` raises `ValueError` at setup if agent memory is
  enabled with neither `agent_id` nor `app_id`.
- **A run-config `collection` can no longer override the memory scope's collection (Q6).**
  `QdrantStore` took `config["collection"]` and `_memory_scope_config` merged the run config
  last, so a `collection` in the run config replaced the developer's and was created if missing.
  The scope's own `collection` (new, see Added) now always wins. Then comes a `collection` in
  the merged config from the developer's own code, then the store default.

### Added

- `user_id_mode` (`"raw"` default, `"hash"`, `"mask"`) on `OtelPublisher`, `setup_tracing`,
  `setup_logfire`, `setup_langsmith`, and as a top-level key of the `setup_observability` config
  dict. It controls how `user_id` appears on OTEL spans (and so in Logfire and LangSmith).
  `"hash"` emits 16 hex chars of SHA-256, or of HMAC-SHA256 when the
  `TENXGRAPH_TRACE_USER_ID_KEY` env var is set (plain SHA-256 can be guessed for short ids).
  `"mask"` gives `al***42`, or `***` for ids of 4 characters or fewer. An invalid value raises
  `ValueError`. Event payloads of the Redis, RabbitMQ, Kafka and Console publishers are unchanged.
- Opt-in TLS and SASL for `KafkaPublisher`: `security_protocol`, `ssl_context` (or
  `ssl_cafile` / `ssl_certfile` / `ssl_keyfile`), `sasl_mechanism`, `sasl_plain_username`,
  `sasl_plain_password`. Each is passed to `AIOKafkaProducer` only when set; plaintext stays the
  default. Redis and RabbitMQ already encrypt with `rediss://` and `amqps://` URLs (now in their
  docstrings).

- `collection` on `UserMemoryConfig` and `AgentMemoryConfig`: a name or a function
  `(run_config) -> name`, resolved for every memory tool call and preload search. A function
  must read the authenticated identity (`cfg["user"]`, `cfg["user_id"]`), never state, for
  example `UserMemoryConfig(collection=lambda cfg: f"company_{cfg['user']['tenant_id']}")`.
  An empty name, or a function that returns anything but a non-empty string, raises `ValueError`.
- `QdrantStore(collection=...)` (and the `create_*_qdrant_store` factories) also accept a function
  `(config) -> name`, used when the config has no `collection`. With a function default,
  `asetup()` creates no collection (there is no fixed name); collections are created on first use.
- `SYSTEM_USER_PREFIX` (`"__system__"`), `system_user_id(name)` (returns `"__system__:<name>"`)
  and `is_system_user_id(user_id)`, exported from `tenxgraph.storage` and
  `tenxgraph.storage.store`: the reserved owners of shared, ownerless data (agent/app memory,
  RAG knowledge bases). Any id starting with `__system__` is reserved; the API refuses it as a
  real user's id.
- `RAGAgent(store_config_builder=...)`: an optional `(run_config) -> dict` used to build the
  `store.asearch` config for each request, so the knowledge-base search can be scoped per user
  or tenant (`lambda cfg: {"user_id": cfg["user_id"]}` with `QdrantStore`). Without it the fixed
  `store_config` is used for everyone, as before.
- `BaseCheckpointer.aupdate_message_metadata(config, message_id, metadata)` (and the sync
  `update_message_metadata`) merges keys into a stored message's metadata, replacing keys that
  already exist, and returns the updated message or `None` if the message is not in that thread.
  It applies the same owner isolation as `aget_message`. Implemented for Postgres, SQLite and
  in-memory; a custom checkpointer that does not override it raises `NotImplementedError`.
- **`MediaFetchPolicy`, `MediaURLError` and `fetch_media_url`**, exported from
  `tenxgraph.storage.media`. `MediaFetchPolicy` (frozen dataclass: `enabled`, `allowed_schemes`,
  `allowed_hosts` with `*.example.com` wildcards, `allow_private_for_allowed_hosts`,
  `allowed_content_types`, `max_bytes`, `timeout`, `allowed_gcs_buckets`) has `check_url(url)`,
  which needs no network and raises `MediaURLError` for a disabled policy, a scheme or host that
  is not allowed, an IP literal that is not public, or a `gs://` bucket that is not listed.
  `await fetch_media_url(url, policy=None)` runs that check, downloads safely and returns
  `(bytes, mime)`.
- `StateGraph.compile(media_policy=...)` (and the same argument on the `compile()` of the
  prebuilt agents) sets the policy; it is bound in the dependency container next to the media
  store. `CompiledGraph.media_policy` is a read-only property that returns it, or the default
  `MediaFetchPolicy()` when none was set, so an API can call `compiled.media_policy.check_url(url)`
  on client input.
- `BaseMediaStore.update_metadata(storage_key, updates)` shallow-merges `updates` into the
  stored metadata (a value of `None` removes the key) and returns `False` when the object does
  not exist. Implemented for `LocalFileMediaStore` (atomic sidecar rewrite, mode `0o600`),
  `InMemoryMediaStore` and `CloudMediaStore`; a custom store that does not override it raises
  `NotImplementedError`.
- `tenxgraph.utils.safe_http`: the checked HTTP client behind `fetch_url` and `fetch_media_url`
  (public-address check including NAT64 and IPv4-compatible forms, address pinning, manual
  redirect loop with a check on every hop, body cap, optional deadline, no proxy variables).
- New scope constant `CHECKPOINT_IMPORT` (`"checkpointer:import"`), included in `ALL_SCOPES`.
- `InterruptMismatchError` (`INTERRUPT_001`) and `ResumeValidationError` (`INTERRUPT_002`) in
  `tenxgraph.core.exceptions`, and the optional `resume_interrupt_id` resume input key
  (`RESUME_INTERRUPT_ID_KEY` in `tenxgraph.utils.interrupt`). `response_schema` is a JSON Schema
  dict; the resume check supports `type`, `enum`, `properties`, `required` and `items` and
  ignores other keywords (`validate_against_schema`).
- `BaseCheckpointer.abegin_run`, `aend_run` and `aget_active_run`: the checkpointer tracks the
  active run id per thread (generic cache namespace `active_run`, same TTL as the stop flag), so
  it works on every backend with no schema change. `arequest_stop` stores the targeted run id and
  `ais_stop_requested` only reports a request that targets the config's `run_id` (a config with
  no `run_id`, or an old untargeted flag, still matches). Existing method signatures are
  unchanged.

### Changed

- **Behaviour change:** store calls with an empty `user_id` used to work and now raise.
  `RAGAgent` searches as `system_user_id("knowledge_base")` unless `store_config` sets
  `user_id` (index the knowledge base with
  `config={"user_id": system_user_id("knowledge_base")}`); `store_config_builder` output is
  used as is and must include `user_id`. Records written with an empty owner before this
  change are not found by any user-scoped read; re-index them under the intended owner.
- Postgres schema version 4 changes the messages primary key. The migration runs automatically
  the first time the checkpointer sets up its schema, under the existing advisory lock.
  `aget_message` and `adelete_message` on `PgCheckpointer` now require `thread_id` in the config
  (they used to match on `message_id` alone when it was missing).
- The Google message conversion (`_convert_to_google_format`) no longer downloads anything
  itself. The async callers fetch external media first (`_prefetch_google_media`) and pass it
  in; an external URL that was not fetched becomes a `[Failed to load ...]` text part.
- `fetch_url` now runs on `tenxgraph.utils.safe_http`; its behaviour and messages are unchanged.
- **Examples rewritten.** `examples/` is reorganised by feature, uses `tenxgraph` imports and
  10xGraph naming throughout, and builds on the prebuilt agents instead of repeating the
  hand-wired ReAct loop. Every folder has a README with docs-site frontmatter, and
  `examples/README.md` is the index. Model strings are written in each file and rotate across
  OpenAI, Google Gemini, Anthropic and DeepSeek (OpenAI-compatible `base_url`); multi-agent
  examples use a different company per agent. Folders:
  - Getting started: `quickstart`, `graph_basics`, `streaming`.
  - Tools and integrations: `tools`, `mcp` (local server, GitHub, Xquik), `providers`,
    `dependency_injection`.
  - Production: `graceful_shutdown`, `resilience`, `human_in_the_loop`, `persistence`,
    `context_management`, `callbacks`, `observability`.
  - Memory and knowledge: `long_term_memory`, `rag`.
  - Agent patterns: `structured_output`, `multi_agent`, `skills`.
  - Multimodal and realtime: `multimodal`, `realtime_audio`.
  - Quality: `testing`, `evaluation`.
  - Deployment: `serving`.
  - Use cases (SDK only): `use_cases/customer_support`, `use_cases/research_assistant`.
  - Full-stack apps: `apps/rag_assistant` (ReAct + RAG, API server, web UI, Docker Compose) and
    `apps/copilotkit_agui` (CopilotKit frontend over AG-UI).

  The old `a2a_sdk` example is removed (A2A is disabled in this release), and the old per-topic
  folders (`react`, `react_stream`, `react-mcp`, `github-mcp`, `xquik-mcp`, `swarm`,
  `supervisor_team`, `handoff`, `plan_act_reflect`, `memory`, `checkpointer`, ...) are merged
  into the folders above.

### Deprecated

- Setting the file tool root through the run config (`file_tool_root` / `workspace_root`)
  now emits a `DeprecationWarning` and will be removed in 2.0. Use `create_file_tools(root=...)`.

### Removed

- **The graph-level memory API.** Memory is now configured only on the Agent
  (`Agent(memory=MemoryConfig(...))`, `UserMemoryConfig`, `AgentMemoryConfig`,
  `user_memory_tool`, `agent_memory_tool`). Removed with no deprecation period:
  `MemoryIntegration` (`wire`, `preload_node`, `tools`, `system_prompt`),
  `create_memory_preload_node`, `get_memory_system_prompt` and the `memory_tool` function, from
  `tenxgraph.storage`, `tenxgraph.storage.store`, `tenxgraph.prebuilt` and
  `tenxgraph.prebuilt.tools`. Migration: pass `memory=MemoryConfig(retrieval_mode="preload" |
  "postload", user_memory=UserMemoryConfig(...))` to `Agent` instead of wiring a preload node
  and a `ToolNode([memory_tool])`.
- `tenxgraph.storage.media.temp_cache.fetch_and_cache` and its private helpers. Nothing called
  it, and it downloaded any URL with aiohttp and no checks. `TemporaryMediaCache` and
  `TempCacheEntry` stay.

### Fixed

- **`QdrantStore` search and list work on current qdrant-client (B15).** `asearch` and `aget_all`
  called `AsyncQdrantClient.search()`, which qdrant-client 1.18 no longer has, so both raised
  `AttributeError` (and `aget_all` passed an empty vector). `asearch` now uses `query_points` and
  `aget_all` uses `scroll` with the same user filter. The `qdrant` extra now requires
  `qdrant-client>=1.10.0`, and a Qdrant server must be 1.10 or newer.
- **`aforget_memory` no longer widens a narrow forget.** `QdrantStore` ignored `memory_type`,
  `category` and `filters` and deleted every memory of the user; it now applies them (AND,
  with the user and thread), and raises `ValueError` for a filter value it cannot match
  exactly instead of skipping it. `Mem0Store` can only delete by user, so it raises
  `ValueError` when any of the three is passed. A forget without them still deletes all of
  the user's memories.
- **`aput_state_cache` follows the owner rule in `SqliteCheckpointer` and
  `InMemoryCheckpointer`.** With owner isolation on, a cache write from another user was
  accepted, and a write to a thread nobody owned yet planted state the first real user then
  read. Now a non-owner's write is dropped and the first writer of a thread becomes its
  owner, as `aput_state` already did. Postgres was not affected (its cache key includes the
  user).
- **A tool call with cut-off, empty or non-object arguments no longer fails the node.** The
  OpenAI converter called `json.loads` on the model's arguments with no guard, so a call truncated
  at `max_tokens` (`{"a": `) raised and killed the run. All converters (OpenAI chat, OpenAI
  Responses, Anthropic, Google) now share `parse_tool_arguments`
  (`tenxgraph.runtime.adapters.llm.tool_arguments`): empty means no arguments, a JSON object is
  used, anything else is invalid. An invalid call keeps its raw argument string in `tools_calls`,
  and the ToolNode (invoke and stream) answers it with the tool error "Tool call arguments were
  not valid JSON (they may have been cut off). Call the tool again with a complete JSON object."
  instead of running the tool with empty arguments, so the model can retry. Previously the Anthropic
  converter replaced bad streamed input with `{}` and ran the tool, and the stream handler did not
  catch bad arguments at all. History sent back to Anthropic and Google uses `{}` for such a call.
- **Multi-agent loop limits are per turn, not per thread.** `SupervisorTeamAgent(max_rounds=...)`,
  `PlanActReflectAgent(max_iterations=...)` and `StructuredOutputAgent(max_attempts=...)` kept
  their counters in the checkpointed `execution_meta.internal_data` and never reset them, so
  with `max_rounds=2` turn 3 of a thread ended at once. The counters now clear when a new turn
  starts on a finished thread or with a new message after a run that ended in an error (a
  failed turn does not use up the next one's budget); resuming a paused or stopped thread
  (interrupt, client tool, stop, `resume`) keeps them. Prebuilt agents register such keys with `register_per_turn_key`. Behaviour
  change: an app that relied on a lifetime budget now gets the full limit on every turn.
- **The `graceful_shutdown` example no longer runs `eval()` on model input.** Its `calculate`
  tool passed the model's expression to `eval()` with empty builtins and called it safe; an
  expression can climb from `().__class__` to interpreter internals, and `9**9**9` hangs the
  process. It now uses the prebuilt `safe_calculator`, as do the docs pages that copied it.
- **`SwarmAgent` handoffs now fire with real model output.** The route read the tool name from
  the top level of each tool call, but every provider stores it at `function.name`, so no
  handoff was ever seen. The name is now read from `function.name` (the flat `name` key is still
  accepted). `can_handoff_to` is enforced: a call to a target that is not allowed does not jump
  and gets a tool-not-found result.
- `import tenxgraph.core.exceptions.media_exceptions` as the first import no longer fails with a
  circular import (`MediaTransportMode` is now a type-only import).
- `ainvoke` and `astream` release the run's stop scope when the run ends (`aend_run`), so a stop
  request that targeted a finished run is dropped instead of lingering until its TTL.
- `ainvoke` now follows a `Command` returned by a ToolNode (update and goto), as `astream`
  already did. It used to drop it, so handoffs worked in stream but not in invoke.
- `ToolNode.mcp_tools` no longer grows on every tool listing; it is rebuilt from the server's
  list each time.
- The validator's base64 check never raised: the `ValidationError` was swallowed by the
  `suppress(Exception)` around the decode. It now raises in strict mode, matches the `DAN`
  keyword case-insensitively, and decodes URL-safe and unpadded base64.
- The validator also scans `DocumentBlock.excerpt` and the arguments of assistant
  `tools_calls`, which are sent to the model but were not checked.
- Input is NFKC-normalized and stripped of zero-width characters before matching, so
  fullwidth letters and zero-width spaces no longer bypass the patterns.
- The injection patterns require their keywords to start a word, so "ignore the overall
  instructions" no longer matches through "over*all*".
- **The validator no longer rejects text in other languages.** It blocked any message that
  was 30% or more non-ASCII, which covered almost any message in Bengali, Hindi, Arabic,
  Chinese, Japanese, Russian and others, and any Chinese, Japanese or Korean clause of 30 or
  more characters. It now flags only characters used to hide or disguise text (Unicode tag
  characters, emoji variation-selector smuggling, bidi overrides, and Latin and Cyrillic
  letters mixed inside one word), and the long-word check applies to ASCII words only.
- Docstrings no longer claim that `strict_mode=False` sanitizes input. It logs a warning and
  passes the input through unchanged.

## [0.10.3] - 2026-10-22

Python 3.14 and 3.15 support. No API changes.

### Added

- **Python 3.14 and 3.15 are officially supported.** The full test suite runs on 3.12, 3.13,
  3.14 and 3.15 in CI, and the package classifiers list all four.

### Changed

- **`injectq` 0.5 is now allowed** (`injectq>=0.4.0,<0.6`). 0.5.0 fixes a crash under
  Python 3.15 global lazy imports (`PYTHON_LAZY_IMPORTS=all`); 0.4.x keeps working.
- Replaced `asyncio.iscoroutinefunction` and the event-loop policy API, both removed in
  Python 3.16. The sync `CompiledGraph.stream()` no longer changes the thread's current
  event loop. No behaviour change otherwise.

## [0.10.2] - 2026-10-22

Smaller installs: Pillow is now optional. No API changes.

### Changed

- **Pillow is no longer a required dependency.** It moved to the `images` extra, which cuts
  about 20 MB from every install and Docker image. Image resizing, EXIF orientation and format
  conversion in the media processor still work when Pillow is present; without it, images pass
  through unchanged. To keep the old behaviour, install `10xgraph[images]` (also included in
  `10xgraph[all]`).

## [0.10.1] - 2026-10-16

Bug fixes for the checkpointers' state cache. No API changes.

### Fixed

- **`aput_state` now refreshes the state cache (write-through) on every checkpointer.** A run
  loads its state from the cache first (`aget_state_cache`), but `aput_state` wrote only the
  durable store, so a state written between runs was not what the next run started from.
  `InMemoryCheckpointer` and `SqliteCheckpointer` silently lost the update (the next run wrote
  the old state back over it). `PgCheckpointer` also left the old checkpoint version in Redis,
  so the next run's first write raised `StaleStateError` (`STORAGE_CONFLICT_001`) and the run
  failed. `PgCheckpointer` refreshes Redis after the durable write succeeds, at the new
  version, version-guarded and best-effort like every cache write (a Redis outage never fails
  the write); `SqliteCheckpointer` updates its cache row in the same transaction.
- **Clearing a thread's state now also drops its cached state.** `aclear_state` on
  `InMemoryCheckpointer` and `SqliteCheckpointer` deleted only the durable state, so the next
  run read the cleared state back from the cache and resumed from it. Both now delete the
  cache entry too (SQLite in the same transaction), as `PgCheckpointer` already did.
  `InMemoryCheckpointer.aclean_thread` deleted only the thread record; it now also deletes
  the thread's state, cached state and messages, like the SQLite and Postgres checkpointers.

## [0.10.0] - 2026-10-10

First release of `10xgraph`. Its version numbering starts fresh; the old
`10xscale-agentflow` releases below keep their own numbers.

### Breaking

- **The project is renamed from Agentflow to 10xGraph.** The PyPI distribution is now
  `10xgraph` (was `10xscale-agentflow`, whose last release is 0.10.1). The importable
  package is now `tenxgraph` (a Python identifier cannot start with a digit). All
  canonical paths are the old ones with `agentflow` replaced by `tenxgraph`, for example
  `tenxgraph.core.graph`, `tenxgraph.core.state`, `tenxgraph.storage.checkpointer`,
  `tenxgraph.prebuilt.agent` and `tenxgraph.utils`. The top level also exports
  `StateGraph`, `Agent`, `ToolNode`, `AgentState`, `Message`, `START` and `END` lazily.
- **Observable identifiers changed.** If dashboards, alerts or log filters match the old
  values, update them:
  - OpenTelemetry tracer name, meter name and `GEN_AI_SYSTEM`: `agentflow` -> `10xgraph`.
  - Logger names: `agentflow.*` -> `tenxgraph.*`.
  - Prebuilt tools HTTP user-agent: now `10xgraph-prebuilt-tools/1.0`.

### Changed

- **`agentflow` stays importable as a deprecated alias until 2.0.** `import agentflow`
  and `agentflow.*` resolve to the same module objects as `tenxgraph.*` and emit one
  `DeprecationWarning`. Existing code runs unchanged while you migrate imports.
- **Media URI scheme** `agentflow://media/` -> `graph://media/`. Old URIs are still read.
- **Default home directory** `~/.agentflow` -> `~/.10xgraph`. If only `~/.agentflow`
  exists it is used instead. This affects the default `SqliteCheckpointer` path.
- **Cloud media prefix** `agentflow-media` -> `10xgraph-media`. Old objects are still read.
- The server config file is now `10xgraph.json`. The CLI falls back to `agentflow.json`.
  The CLI package is renamed alongside this release: `10xgraph-api` (was
  `10xscale-agentflow-cli`) with the `10xgraph` command (`agentflow` stays as a
  deprecated alias). The TypeScript client becomes `10xgraph-client` on npm.

### Migration

```bash
pip uninstall 10xscale-agentflow
pip install 10xgraph
```

Uninstall first: both distributions provide the `agentflow` module and must not be
installed side by side. Then replace `agentflow` with `tenxgraph` in imports:

```python
# before
from agentflow.core.graph import StateGraph
# after
from tenxgraph import StateGraph
```

---

## `10xscale-agentflow` [0.10.0] - 2024-06-05

### Added

- **`interrupt()`: pause a graph from inside a node or tool.** `from agentflow.utils import
  interrupt`. The first call stops the run and saves the thread paused before that node
  (`agentflow.utils.pending_interrupt(state)` returns the request; streaming emits
  an `UPDATES` chunk with `status="interrupted"`). Resume with `ainvoke({"resume": value},
  config)`: the node runs again and `interrupt()` returns `value`. Supports `message`, `reason`
  and `response_schema`, several calls per node (answered in order), and tools, including
  parallel tool calls (finished siblings are served from the tool-result ledger under
  `invoke`). `GraphInterrupt` derives from `BaseException`, so tool and node error handling
  cannot swallow it. A paused thread rejects input without `resume` with `ValueError`.
- **Per-run client tools (`config["remote_tools"]`).** A run can bring its own client-executed
  tool schemas (flat `{name, description, parameters}` or OpenAI shape) without mutating the
  graph. `ToolNode.all_tools(config=...)` lists them for that run and routes calls to them to
  the client like configured remote tools; a name the node already has is ignored.
  `Agent` passes its run config when resolving tools.
- `agentflow.utils.injection.fresh()` resolves `Inject[...]` defaults per call (see Fixed).

- **Native Anthropic provider.** `model="claude-opus-5"` (or `"anthropic/..."`,
  `"claude/..."`) now builds a real Anthropic client instead of silently
  constructing an `AsyncOpenAI` that failed at request time. Covers non-streaming
  and streaming, tool calling, multimodal input, reasoning, usage accounting, and
  retry/fallback. Install with the `anthropic`, `anthropic-vertex`, or
  `anthropic-bedrock` extra.
  - Three backends, selected with `anthropic_backend`: `None` (direct Claude API),
    `"vertex"` (`AsyncAnthropicVertex`), `"bedrock"`
    (`AsyncAnthropicBedrockMantle`, the Messages-API endpoint). Bedrock model ids
    keep their `anthropic.` prefix.
  - `max_tokens` is required by the API and is defaulted automatically (16000
    non-streaming, 64000 streaming).
  - `temperature`/`top_p`/`top_k` are stripped for models that reject them with a
    400, per model rather than as a blanket strip.
  - `reasoning_config={"effort": ...}` maps to `thinking={"type": "adaptive"}`
    plus `output_config.effort`. `budget_tokens` is never emitted: it returns a
    400 on current Claude models.
  - A trailing assistant turn is dropped, since prefill returns a 400 on current
    models. This specifically protects the injected `context_summary`.
  - A policy `refusal` is a successful HTTP 200 with a possibly-empty `content`;
    it is surfaced as a message with `metadata["refusal"]` rather than being
    treated as a transient failure that burns the model fallback list.
- **`Agent.count_tokens(messages, tools)`.** Counts a request's input tokens
  before sending it, using the provider's own endpoint and the exact payload the
  real call would send (system prompt, tool schemas, merged tool results). Only
  Anthropic exposes a server-side counting endpoint today; other providers raise
  `NotImplementedError` rather than returning a guess.
- **Anthropic prompt caching.** `anthropic_cache=True` (or a dict such as
  `{"type": "ephemeral", "ttl": "1h"}`) places `cache_control` breakpoints at the
  end of the stable request prefix: the last tool and the last system block,
  since render order is tools -> system -> messages. Skipped when the caller
  placed their own breakpoints. Verify hits with
  `usage.cache_read_input_tokens`; a prefix under ~1024 tokens silently does not
  cache.
- **Anthropic server tools.** `web_search_tool()`, `web_fetch_tool()`, and
  `code_execution_tool()` build correctly-dated definitions, picking the
  dynamic-filtering variant on models that support it and the basic variant
  otherwise. Server-tool result blocks are captured into
  `metadata["server_tool_results"]`, and a `server_tool_use` block is recorded
  without being added to `tools_calls` so the graph does not re-run work
  Anthropic already did. A server-tool error arrives as a normal HTTP 200 with an
  error object rather than raising, and is surfaced as `error_code`.
  `stop_reason: "pause_turn"` is flagged as `metadata["pause_turn"]`.
- **`AnthropicBatch`** (`agentflow.core.llm.AnthropicBatch`) for the Message
  Batches API: build, submit, poll, and collect. Results are keyed by
  `custom_id` throughout, because batch results arrive in any order.
- **`call_llm` supports Anthropic**, so `SummaryContextManager`, the evaluation
  judge, and `UserSimulator` all work with Claude models.
- **Skills follow the Agent Skills specification (agentskills.io).** Skills
  written for Claude Code, Codex or GitHub Copilot load unchanged:
  - All spec frontmatter is parsed (`license`, `compatibility`, `allowed-tools`,
    `metadata`) and exposed on `SkillMeta`.
  - The system prompt gets an `<available_skills>` catalog with each skill's name
    and description.
  - `activate_skill(skill_name)` returns the body in `<skill_content>` tags, with
    a `<skill_resources>` list of bundled files.
  - `read_skill_resource(skill_name, path)` reads any file in the skill directory
    as text: references, `.py` / `.sh` scripts, extension-less executables, data.
    Binary files are described, large files truncated, and paths outside the
    skill directory rejected.
  - `skill_name` is an enum of the discovered names.
  - Loading is lenient: a spec violation is recorded as a `SkillDiagnostic`
    instead of dropping the skill, and a value containing `: ` that breaks the
    YAML is recovered.
  - `SkillConfig.skills_dir` accepts a list of directories (the earlier one wins
    on name clashes), and a directory that is itself a skill.
  - New options: `max_resource_bytes`, `include_skill_path`.
  - New `validate_skill()` checks a skill against the specification.
- **Activated skills survive context trimming.** Activations are recorded in
  `execution_meta.internal_data["active_skills"]`. If a context manager drops the
  tool result that carried a skill's instructions, the agent re-injects them as a
  system message, and a repeated activation of a skill still in context is not
  duplicated.
- **Skill tool calls fire `InvocationType.SKILL` callbacks.** The enum value
  existed but was never fired. `activate_skill` and `read_skill_resource` now
  report as `SKILL` instead of `TOOL`, so callbacks registered for `TOOL` no
  longer see them.

### Fixed

- **Client-side (remote) tool calls now pause the graph.** The check was
  `RemoteToolCallBlock in message.content`, a class compared against block instances, so it
  was never true: a graph whose tool node returned a remote call kept running, and an `Agent`
  saw the empty placeholder as the tool's result. The graph now pauses after the tool node
  (after saving any server tool results from the same step) and, when the client sends the
  results on the same thread, resumes after that node with the next node chosen from the
  updated context. The placeholder is kept out of the context; `invoke` still returns it in
  `messages` so clients can read the calls.
- **Messages a node appends to `state.context` are streamed.** A node that appended to
  `state.context` and returned the same state object had those messages saved but never
  streamed or returned in `messages`. `Command(state=...)` also stopped re-streaming messages
  from earlier steps.
- **`Inject[...]` defaults no longer pin the first resolved dependency for the whole
  process.** The core took checkpointer, publisher, store, context manager and callback
  manager as `Inject[...]` defaults without `@inject`; the proxy caches its first resolution,
  so the first graph that ran decided which checkpointer every later graph used. They now
  resolve from the active container on each call. `StateGraph` also checks whether a
  publisher is bound (`has`) instead of resolving one, which could try to build the abstract
  `BasePublisher` when a `dict` happened to be bound.

- **`use_vertex_ai=True` hijacked Claude models.** The flag short-circuited
  provider detection to `"google"` before the model name was examined, so
  `Agent(model="claude-opus-5", use_vertex_ai=True)` built a Google GenAI client
  with a Claude model name and failed at request time. Claude runs on Vertex too,
  and `use_vertex_ai` is the flag a caller naturally reaches for, so it now acts
  as a backend selector for Anthropic (equivalent to
  `anthropic_backend="vertex"`) instead of a provider override. An explicit
  `anthropic_backend` still wins. Behaviour for every non-Claude model is
  unchanged.
- **`call_llm` sent unrecognised model prefixes to the SDK verbatim.** It used
  `detect_provider`, which selects a provider but does not strip the prefix, so
  `call_llm("gemini/gemini-2.5-flash", ...)` passed the full string as the model
  name. It now uses `resolve_provider_and_model`.
- **Parallel tool calls lost `execution_meta.internal_data` writes.** Each parallel
  branch runs on its own state copy and `execution_meta` was never merged back, so
  anything a tool recorded there disappeared. Changed keys are now merged, and
  lists that several branches appended to keep every branch's items.
- **Reading a non-UTF-8 skill resource crashed the tool** with an uncaught
  `UnicodeDecodeError`.
- **Checkpointers no longer import a class named by stored data.** `PgCheckpointer` and
  `SqliteCheckpointer` saved the state's module path (`__class_path__`) in every row and
  imported it on load. A row could choose which module got imported, renaming or moving a
  state class broke every stored thread, and `PgCheckpointer` fell back to `AgentState` on a
  failed import, silently dropping custom fields. Rows now hold
  `model_dump(mode="json")` plus a `{"__state_meta__": {"format": 1, "class": "<Name>"}}`
  header, and are rebuilt into the state class bound by `StateGraph.compile()`
  (`BaseCheckpointer.bind_state_type()`, `state_type`). Old rows still load: the class path
  is ignored, never imported. A stored class name that differs from the bound class logs a
  warning.

### Breaking

- **`anthropic/` and `claude/` are now recognised model prefixes.** Previously
  they were unknown prefixes that fell through to the OpenAI provider, which was
  how Claude-behind-an-OpenAI-compatible-proxy worked. `Agent(model=
  "anthropic/claude-3")` now selects the native Anthropic provider and strips the
  prefix. **Migration:** pass `provider="openai"` explicitly to keep routing
  through an OpenAI-compatible endpoint:
  `Agent(model="anthropic/claude-3", provider="openai", base_url=...)`.
- **Skills API reworked around the Agent Skills specification.** **Migration:**
  - The `set_skill(skill_name, resource)` tool is replaced by
    `activate_skill(skill_name)` and `read_skill_resource(skill_name, path)`.
    Prompts or code that mention `set_skill`, or parse its `## SKILL:` header,
    must use the new names and the `<skill_content name="...">` wrapper.
  - `SkillConfig.inject_trigger_table` is renamed `inject_catalog`.
  - `SkillsRegistry.build_trigger_table()` is replaced by `build_catalog()`.
  - `build_set_skill_tool()` and `load_resources()` are removed. Use
    `activation.make_activate_skill_tool()` and `SkillsRegistry.read_file()`.
  - The `resources:` frontmatter list and `SkillMeta.resources` are removed; every
    file in the skill directory is readable.
  - `triggers`, `tags` and `priority` are read only from `metadata`, as strings
    (`triggers: "a; b"`, `tags: "x, y"`, `priority: "10"`). YAML lists inside
    `metadata` still load, with a diagnostic. Top-level fields are ignored, with a
    diagnostic.
  - Skill names are no longer lowercased, and underscores, 128-character names and
    2000-character descriptions produce diagnostics instead of being accepted
    silently.
  - Discovering the same name from two directories no longer raises; the first
    wins and the second is reported as shadowed. `register()` still raises unless
    `replace=True`.
  - With no skills discovered, no tool or catalog is registered and a `ToolNode`
    is no longer required.
- **One checkpointer instance serves one state class.** `compile()` binds the graph's state
  class to the checkpointer, and binding a different class raises `ValueError`. A checkpointer
  created with an explicit type (`PgCheckpointer[MyState](...)`) also raises if the graph's
  state class does not subclass that type. A checkpointer used without `compile()` restores
  plain `AgentState`. **Migration:** give each graph with its own state class its own
  checkpointer instance; call `checkpointer.bind_state_type(MyState)` when reading threads
  outside a compiled graph.

## [0.9.0] - 2026-07-21

This release was prepared as `1.0.0` but published to PyPI as `0.9.0`. It is the
production-hardening round on top of `0.8.0`, and the package is classified
`Development Status :: 5 - Production/Stable`: durable state gets
optimistic concurrency and an idempotent tool ledger, execution is bounded by real
timeouts and cancellation, and per-user isolation is enforced across the storage
layer.

### Breaking

- **`injectq` is pinned to `>=0.4.0,<0.5`.** It is pre-1.0, so a `0.5` release may
  break the API; without an upper bound it would have been picked up automatically
  and broken fresh installs.
- **Default `user_id` is now `"anonymous"`** (was `"test-user-id"`). A run with no
  `user_id` previously filed itself under a placeholder that looks like a real
  account, which, with per-user isolation enabled, silently pooled every
  unauthenticated run into one identity.
- **A conditional edge whose condition raises now fails the run** (`GraphError`,
  `GRAPH_ROUTING_001`). Previously the exception was swallowed and the graph fell
  through to the first static edge or `END` — silently taking a path nobody chose.
- **Production refuses to start with wildcard CORS *and* credentials enabled**
  (API package). Set explicit `ORIGINS`, or `CORS_ALLOW_CREDENTIALS=false`.

### Added

- **Optimistic concurrency control on durable state.** `states` now carries a
  `version` column with `UNIQUE (thread_id, version)`; writes take a per-thread row
  lock and compare-and-swap. A write based on a stale version raises the new
  `StaleStateError` (HTTP 409 at the API) instead of silently discarding another
  run's update.
- **Durable tool-execution ledger** (`tool_executions`, schema v3). A node replayed
  after a crash no longer re-fires tool calls that already completed — the
  double-charge scenario. Keyed by
  `(thread_id, origin_message_id:tool_call_id)`, because a `tool_call_id` alone is
  not unique across turns.
- **Per-step durable checkpointing** (`durable_checkpoint_every_step`, default on),
  so a crash replays one node rather than the whole run.
- **Node and tool timeouts** (`node_timeout`, `tool_timeout`) that actually cancel
  the work, plus **stop-cancels-a-running-node** — previously stop was only polled
  *between* nodes, so a hang inside one was unreachable.
- **Real schema migrations** with a stepwise, idempotent runner and a
  `pg_advisory_xact_lock`, so concurrent workers cannot race the DDL.
- **Per-user isolation in the checkpointer** (`enforce_user_isolation`, default on)
  across state, messages, and threads.
- **File ownership.** Uploads record an owner; reads by another user 404.
- **Backpressure on background tasks** (`max_pending_tasks`, default 1000). A slow
  or dead publisher sink previously grew an unbounded task set until OOM.
- **OpenTelemetry metrics** via `metrics.setup_otel_metrics()`; counters and
  histograms on node/tool execution, with outcome dimensions.
- **Structured, correlated logging** via `logging.setup_structured_logging()`; every
  record carries `run_id` / `thread_id` / `node`, so one run can be grepped out of a
  busy server.
- `agentflow build --k8s` generates a Kubernetes manifest whose termination grace
  period is long enough that a rolling deploy does not kill in-flight runs.

### Fixed

- **Lost updates on concurrent writes to one thread** (see CAS above). Reads were
  also non-deterministic: `ORDER BY created_at DESC` with no tiebreak.
- **The realtime cache could be moved backwards**, wedging a thread until its TTL
  expired. Cache writes are now an atomic version-guarded compare-and-set, and a
  lost version check invalidates the cache so the thread self-heals.
- **Parallel tools clobbering each other's state.** Each tool now runs on its own
  branch copy, merged back field-by-field against a baseline, using a field's
  reducer when it has one.
- **One failing tool orphaned its siblings** (`gather` without `return_exceptions`),
  and malformed tool arguments raised `JSONDecodeError` through the whole node.
- **Retries on non-retryable errors.** Status classification matched `"500"` as a
  substring, so `max_tokens must be <= 500` was treated as a server error.
- **Cross-tenant reads/deletes** of state, messages, threads, and files.
- **Rate limit bypass.** The bucket key came from the leftmost `X-Forwarded-For`
  entry, which the caller controls — a new value per request meant a new bucket and
  no limit at all. Proxy hops are now counted from the right.
- Blocking `urllib.urlopen` inside `async def` (cloud media store) stalled the event
  loop for every concurrent run in the process.
- Connection-pool and Qdrant-collection cold-start races (double creation).
- Schema-version failures were swallowed instead of raised.
