"""Shared constants for Agent internals."""

from __future__ import annotations

import warnings
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from tenxgraph.core.llm.client_factory import CLIENT_CONSTRUCTOR_KWARGS


class RetryConfig(BaseModel):
    """Configuration for LLM call retry and fallback behaviour.

    Attributes:
        max_retries: Maximum number of retry attempts for the *primary* model
            before moving to the next fallback (default ``3``).
        initial_delay: Delay in seconds before the first retry (default ``1.0``).
        max_delay: Upper-bound cap on exponential back-off delay (default ``30.0``).
        backoff_factor: Multiplier applied after each retry (default ``2.0``).
        retryable_status_codes: HTTP status codes considered transient/retryable.
        circuit_breaker_enabled: When True, track failures per (provider, model)
            and skip a target whose circuit is open, moving straight to the next
            fallback instead of retrying a known-dead provider (default ``False``).
        circuit_breaker_threshold: Consecutive failures that open a circuit
            (default ``5``).
        circuit_breaker_reset_timeout: Seconds a circuit stays open before a
            single half-open trial is allowed (default ``30.0``).
        jitter: Fraction of each back-off delay that is randomised, so parallel
            runs do not retry in lock-step: the sleep is
            ``delay * (1 - jitter * random())`` (default ``0.25``; ``0`` disables).
        max_concurrent_calls: Opt-in cap on in-flight LLM requests per provider
            for one Agent instance (default ``None``, no cap). For streaming calls the
            cap covers opening the stream, not reading it.
        distributed_max_concurrent_calls: Opt-in cap on in-flight LLM requests per
            (provider, model) shared by every process that uses the same Redis
            (default ``None``, off). Needs ``distributed_redis`` or
            ``distributed_redis_url``. Applies on top of ``max_concurrent_calls``. Fails
            open with a WARNING when Redis is unreachable.
        distributed_redis: An async Redis client for the shared cap.
        distributed_redis_url: Redis URL used to build a client when none is passed.
        distributed_lease_seconds: How long a slot is held before it counts as abandoned
            (default ``300``). A running call renews its lease every third of this time, so it
            only has to outlast a crashed process; that process frees its slots after this
            long.
        distributed_key_prefix: Prefix for the Redis key, like the checkpointer's
            ``redis_key_prefix`` (default ``""``).

    A ``Retry-After`` header on a retryable error is honoured when it is longer than
    the computed delay. When it is longer than ``max_delay`` the model is not retried
    and the next fallback is tried. A 429 that reports a permanent quota or spend cap
    is never retried.
    """

    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    max_retries: int = 3
    initial_delay: float = 1.0
    max_delay: float = 30.0
    backoff_factor: float = 2.0
    retryable_status_codes: frozenset[int] = Field(
        default_factory=lambda: frozenset({429, 500, 502, 503, 529}),
    )
    circuit_breaker_enabled: bool = False
    circuit_breaker_threshold: int = 5
    circuit_breaker_reset_timeout: float = 30.0
    jitter: float = 0.25
    max_concurrent_calls: int | None = None
    distributed_max_concurrent_calls: int | None = None
    distributed_redis: Any = None
    distributed_redis_url: str | None = None
    distributed_lease_seconds: float = 300.0
    distributed_key_prefix: str = ""


DEFAULT_RETRY_CONFIG = RetryConfig()

# Keys 10xGraph reads itself from ``llm_kwargs``; no SDK call defines them.
FRAMEWORK_KWARGS = frozenset({"stream_idle_timeout", "anthropic_cache", "anthropic_backend"})

# One model's credentials and endpoint. Passed to its client explicitly, never in the
# constructor kwargs, and never handed to a fallback on another provider.
ENDPOINT_KWARGS = frozenset({"api_key", "base_url", "anthropic_backend"})

# Keys that must never be forwarded to request calls.
CALL_EXCLUDED_KWARGS = CLIENT_CONSTRUCTOR_KWARGS | FRAMEWORK_KWARGS | ENDPOINT_KWARGS

VALID_OUTPUT_TYPES = ("text", "image", "video", "audio", "json")
GOOGLE_OUTPUT_TYPES = ("text", "image", "video", "audio", "json")
OPENAI_OUTPUT_TYPES = ("text", "image", "audio", "json")
# Anthropic's Messages API generates text and tool calls only. Structured output
# is text constrained by a JSON schema, so "json" is supported; there is no
# image/audio/video generation endpoint.
ANTHROPIC_OUTPUT_TYPES = ("text", "json")

# Anthropic requires max_tokens on every request. Streaming gets a larger default:
# a large max_tokens without streaming risks an HTTP timeout.
ANTHROPIC_DEFAULT_MAX_TOKENS = 16000
ANTHROPIC_DEFAULT_MAX_TOKENS_STREAMING = 64000

GOOGLE_THINKING_BUDGET_BY_EFFORT = {
    "low": 512,
    "medium": 8192,
    "high": 24576,
}


def check_reasoning_config(value: Any) -> dict[str, Any] | None:
    """Return ``value`` as a dict or None.

    ``True`` and ``False`` are deprecated: they warn and return None (nothing is sent).
    Removal in 2.0.
    """
    if isinstance(value, bool):
        # stacklevel 4: this -> resolve_entry -> Agent.__init__ -> the caller's code.
        warnings.warn(
            f"reasoning_config={value!r} is deprecated and is ignored: it sends no reasoning "
            "parameter, so the model uses its own default (Claude does not think by default). "
            'Pass a dict such as {"effort": "medium"}, or omit it. Bool support is removed '
            "in 10xgraph 2.0.",
            DeprecationWarning,
            stacklevel=4,
        )
        return None
    return value or None
