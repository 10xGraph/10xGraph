# 10xgraph 1.1.0rc1

The first release candidate of `10xgraph` 1.1, the core library of 10xGraph: open-source,
self-hosted infrastructure for AI applications. Install it with `--pre`; a plain
`pip install 10xgraph` keeps 1.0.x.

```bash
pip install --pre "10xgraph==1.1.0rc1" "10xgraph-api==1.1.0rc1"
```

Released together with `10xgraph-api` 1.1.0rc1. Python 3.12 to 3.15. The full list of changes is in
[CHANGELOG.md](https://github.com/10xGraph/10xGraph/blob/main/CHANGELOG.md), and the upgrade steps
are in the [upgrade guide](https://10xgraph.com/docs/project/upgrade-to-1.1).

## Highlights

- **Faster runs.** One graph loop for `ainvoke` and `astream`, no deep copy of the state per step,
  fewer Postgres round trips per save, one durable read at run start, and no reset query when a
  pooled connection is released.
- **Tool policy and approval.** `ToolGuard` (allow list, required permissions, per-tool human
  approval through `interrupt()`) and `ToolDenied` for policy callbacks. Tool results reach the
  model inside a fence by default.
- **Memory provenance and expiry.** Every memory has an `origin` (`user`, `agent`, `tool`,
  `system`) and an optional `expires_at`; reads hide expired memories, `origins=[...]` filters by
  origin, and `adelete_expired()` cleans up.
- **Tenant isolation in Qdrant.** `QdrantStore(tenant_columns=...)` works like `PgVectorStore`.
- **Personal data controls.** `user_id_mode` on every trace publisher; at
  `ObservabilityLevel.SPANS` errors keep only their type; WARNING lines carry no model text;
  secrets in URLs and tracebacks are masked in logs.
- **Logging you can follow.** INFO is about two lines per run (start, and end with status, steps
  and duration); DEBUG shows every step, route, LLM call and tool call.

## Before you upgrade

- **`PgVectorStore` schema version 3.** `asetup()` adds two nullable columns (`origin`,
  `expires_at`). The change is additive, but a downgrade does not remove them.
- **Behaviour changes** are marked in the CHANGELOG. The main ones: the logging levels, the
  SPANS error text, the tool result fence, fewer and batched events for publishers, uuid4 message
  ids, and injectq 0.7 (`injectq>=0.7.0,<0.8`).
- **Removed:** the `setup_phoenix` / `setup_langsmith` / `setup_logfire` / `setup_otlp` /
  `setup_observability` helpers (use `StateGraph(publisher=...)` or the API `observability` block)
  and the unfinished `AnthropicBatch` / `OpenAIBatch` wrappers.
- **Deprecated until 2.0:** `atrim_context`, `UUIDGenerator`, `AsyncIDGenerator`, the
  `PgCheckpointer` `id_type` argument, several prebuilt tools, and unused config fields.

## Verify this release

The wheel and sdist are published from GitHub Actions with PyPI trusted publishing and carry
attestations. An SPDX SBOM is attached to this GitHub release.

```bash
gh attestation verify 10xgraph-1.1.0rc1-py3-none-any.whl --repo 10xGraph/10xGraph
```

Please report problems at https://github.com/10xGraph/10xGraph/issues before the 1.1.0 release.
