# 10xgraph 1.1.0rc2

The second release candidate of `10xgraph` 1.1, the core library of 10xGraph: open-source,
self-hosted infrastructure for AI applications. Install it with `--pre`; a plain
`pip install 10xgraph` keeps 1.0.x.

```bash
pip install --pre "10xgraph==1.1.0rc2" "10xgraph-api==1.1.0rc3"
```

Released together with `10xgraph-api` 1.1.0rc3. Python 3.12 to 3.15. The full list of changes is in
[CHANGELOG.md](https://github.com/10xGraph/10xGraph/blob/main/CHANGELOG.md), and the upgrade steps
are in the [upgrade guide](https://10xgraph.com/docs/project/upgrade-to-1.1).

## Changes since 1.1.0rc1

- **Reasoning config (breaking).** `reasoning_config` is `dict | None`. `True` and `False` are
  deprecated: they warn and are ignored (treated as omitted, so `True` no longer turns thinking
  on), and are removed in 2.0. Omitting it sends nothing, so each provider uses its model default.
  `{"effort": "low" | "medium" | "high"}` works on every provider. Core no longer keeps lists
  of model names, and no temperature of its own is sent.
- **Skills session mode.** `state.<preload_from>` can be a list: each entry (`"<skill>"` or
  `"<skill>/<path>"`) becomes its own system message.
- **Prebuilt agents.** `ReactAgent`, `PlanActReflectAgent`, `StructuredOutputAgent` and
  `SupervisorTeamAgent` take `model_registry` and `model_config_key`.
- **Provider raw responses.** `Message.raw` is JSON-safe on OpenAI, Anthropic and Gemini, and
  Gemini keeps it. A Gemini reply with no candidates keeps `raw` and the token usage.
- **Graph.** `generate_graph()` lists conditional edges without a `path_map` under
  `conditional_edges`, and `compile()` rejects a static edge with an empty target.

The 1.1 highlights are in the 1.1.0rc1 release notes.

## Verify this release

The wheel and sdist are published from GitHub Actions with PyPI trusted publishing and carry
attestations. An SPDX SBOM is attached to this GitHub release.

```bash
gh attestation verify 10xgraph-1.1.0rc2-py3-none-any.whl --repo 10xGraph/10xGraph
```

Please report problems at https://github.com/10xGraph/10xGraph/issues before the 1.1.0 release.
