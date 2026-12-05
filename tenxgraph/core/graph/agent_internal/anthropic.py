"""Anthropic request helpers for Agent."""

from __future__ import annotations

import logging
from typing import Any

from tenxgraph.core.llm.client_factory import ANTHROPIC_CLIENT_KWARGS

from .anthropic_request import (
    apply_cache_control,
    convert_tools,
    drop_trailing_assistant,
    merge_tool_results,
    split_system,
)
from .constants import (
    ANTHROPIC_DEFAULT_MAX_TOKENS,
    ANTHROPIC_DEFAULT_MAX_TOKENS_STREAMING,
    CALL_EXCLUDED_KWARGS,
)
from .sdk_kwargs import accepted_params, filter_kwargs


logger = logging.getLogger("tenxgraph.agent")

# Anthropic client-constructor keys (they went to the client) and the OpenAI-style effort key;
# none is a request parameter. The keys 10xGraph reads itself are in CALL_EXCLUDED_KWARGS.
_ANTHROPIC_EXCLUDED_KWARGS = (
    CALL_EXCLUDED_KWARGS | ANTHROPIC_CLIENT_KWARGS | frozenset({"reasoning_effort"})
)


def apply_reasoning_config(
    reasoning_config: dict[str, Any] | None,
    call_kwargs: dict[str, Any],
) -> None:
    """Map reasoning_config onto Anthropic thinking/effort, in place.

    Nothing is sent when ``reasoning_config`` is empty. Otherwise every model gets
    ``thinking={"type": "adaptive", "display": ...}`` plus ``output_config.effort`` when the
    config has an ``effort``. ``display`` is the config's own value, else "summarized" (the
    API default is "omitted", which returns an empty summary). ``budget_tokens`` is not
    emitted: models before 4.6 need ``thinking={"type": "enabled", "budget_tokens": N}``
    passed as the ``thinking=`` provider kwarg.

    A ``thinking`` already in ``call_kwargs`` always wins.
    """
    if not reasoning_config:
        return

    thinking = {"type": "adaptive", "display": reasoning_config.get("display") or "summarized"}
    call_kwargs.setdefault("thinking", thinking)

    effort = reasoning_config.get("effort")
    if effort:
        output_config = dict(call_kwargs.get("output_config") or {})
        output_config.setdefault("effort", effort)
        call_kwargs["output_config"] = output_config

    if reasoning_config.get("thinking_budget") or reasoning_config.get("budget_tokens"):
        logger.warning(
            "budget_tokens/thinking_budget in reasoning_config is ignored for Claude; "
            "pass thinking={'type': 'enabled', 'budget_tokens': N} as a provider kwarg "
            "for models that need it."
        )


class AgentAnthropicMixin:
    """Anthropic Messages API request helpers."""

    # Instance attributes set by BaseAgent.__init__ (model, llm_kwargs) and
    # Agent.__init__ (client). Declared here so the mixin type-checks on its own;
    # reasoning_config and output_schema are read with getattr because they are
    # optional on the concrete agent.
    model: str
    client: Any
    llm_kwargs: dict[str, Any]

    def _build_anthropic_request(
        self,
        messages: list[dict[str, Any]],
        tools: list | None = None,
        stream: bool = False,
        **kwargs: Any,
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        """Assemble the ``(messages, kwargs)`` pair for a Messages API call.

        Shared by the request path and ``count_tokens`` so a token count is
        taken against exactly the payload that would be sent, not an
        approximation of it.
        """
        call_kwargs = {
            key: value
            for key, value in {**self.llm_kwargs, **kwargs}.items()
            if key not in _ANTHROPIC_EXCLUDED_KWARGS
        }

        system, remainder = split_system(messages)
        remainder = merge_tool_results(remainder)
        remainder = drop_trailing_assistant(remainder)

        # max_tokens is required by the API. Streaming gets a larger default
        # because a big max_tokens on a non-streaming request risks a timeout.
        call_kwargs.setdefault(
            "max_tokens",
            ANTHROPIC_DEFAULT_MAX_TOKENS_STREAMING if stream else ANTHROPIC_DEFAULT_MAX_TOKENS,
        )

        apply_reasoning_config(getattr(self, "reasoning_config", None), call_kwargs)

        anthropic_tools = convert_tools(tools)

        # Caching is on unless anthropic_cache is False/None; it adds nothing
        # when the developer placed their own cache_control.
        apply_cache_control(
            self.llm_kwargs.get("anthropic_cache", True),
            system,
            anthropic_tools,
            remainder,
            call_kwargs,
        )

        if anthropic_tools:
            call_kwargs["tools"] = anthropic_tools
        if system:
            call_kwargs["system"] = system

        output_schema = getattr(self, "output_schema", None)
        if output_schema is not None:
            call_kwargs.setdefault("output_config", {})
            call_kwargs["output_config"] = {
                **call_kwargs["output_config"],
                "format": _as_json_schema_format(output_schema),
            }

        return remainder, call_kwargs

    async def _call_anthropic(
        self,
        messages: list[dict[str, Any]],
        tools: list | None = None,
        stream: bool = False,
        **kwargs: Any,
    ) -> Any:
        """Call the Anthropic Messages API."""
        remainder, call_kwargs = self._build_anthropic_request(messages, tools, stream, **kwargs)
        method = self.client.messages.stream if stream else self.client.messages.create
        call_kwargs = filter_kwargs(call_kwargs, accepted_params(method), "anthropic")

        if stream:
            logger.debug("Calling Anthropic messages.stream with model=%s", self.model)
            return self.client.messages.stream(
                model=self.model,
                messages=remainder,
                **call_kwargs,
            )

        logger.debug("Calling Anthropic messages.create with model=%s", self.model)
        response = await self.client.messages.create(
            model=self.model,
            messages=remainder,
            **call_kwargs,
        )

        usage = getattr(response, "usage", None)
        cached = getattr(usage, "cache_read_input_tokens", 0) or 0
        if cached:
            logger.debug("Cache hit: %d cached tokens (Anthropic messages)", cached)

        if getattr(response, "stop_reason", None) == "pause_turn":
            logger.info(
                "Anthropic returned stop_reason='pause_turn' (server-tool "
                "iteration limit). Re-send the conversation including this "
                "response to resume."
            )
        return response

    async def _count_tokens_anthropic(
        self,
        messages: list[dict[str, Any]],
        tools: list | None = None,
        **kwargs: Any,
    ) -> int:
        """Count input tokens for a request via ``messages.count_tokens``.

        Counted against the exact payload ``_call_anthropic`` would send, so the
        number reflects the real system prompt, tool schemas, and merged tool
        results rather than an estimate.
        """
        remainder, call_kwargs = self._build_anthropic_request(
            messages, tools, stream=False, **kwargs
        )

        # The framework adds these for generation; count_tokens has no such parameters.
        for key in ("max_tokens", "stream"):
            call_kwargs.pop(key, None)
        call_kwargs = filter_kwargs(
            call_kwargs, accepted_params(self.client.messages.count_tokens), "anthropic"
        )

        response = await self.client.messages.count_tokens(
            model=self.model,
            messages=remainder,
            **call_kwargs,
        )
        return getattr(response, "input_tokens", 0) or 0


def _as_json_schema_format(output_schema: Any) -> dict[str, Any]:
    """Render an output schema into Anthropic's ``output_config.format`` shape."""
    if isinstance(output_schema, dict):
        return output_schema

    # Pydantic model
    schema_fn = getattr(output_schema, "model_json_schema", None)
    if callable(schema_fn):
        return {
            "type": "json_schema",
            "schema": schema_fn(),
            "name": getattr(output_schema, "__name__", "output"),
        }

    return {"type": "json_schema", "schema": {}}
