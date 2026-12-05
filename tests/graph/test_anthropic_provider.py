"""Tests for Anthropic provider detection, client construction, and request assembly."""

from __future__ import annotations

import os
import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from tenxgraph.core.graph.agent import Agent
from tenxgraph.core.graph.agent_internal.anthropic import (
    _ANTHROPIC_EXCLUDED_KWARGS,
    AgentAnthropicMixin,
    apply_reasoning_config,
)
from tenxgraph.core.graph.agent_internal.constants import (
    ANTHROPIC_DEFAULT_MAX_TOKENS,
    ANTHROPIC_DEFAULT_MAX_TOKENS_STREAMING,
)
from tenxgraph.core.llm.client_factory import (
    create_llm_client,
    detect_provider,
    resolve_provider_and_model,
)


class TestProviderDetection:
    @pytest.mark.parametrize(
        "model",
        [
            "claude-opus-5",
            "claude-sonnet-5",
            "claude-haiku-4-5",
            "claude-fable-5",
            "anthropic/claude-opus-5",
            "claude/claude-opus-5",
        ],
    )
    def test_claude_models_resolve_to_anthropic(self, model):
        assert detect_provider(model) == "anthropic"

    def test_bedrock_style_id_resolves_to_anthropic(self):
        assert detect_provider("anthropic.claude-opus-5") == "anthropic"

    def test_bedrock_prefix_is_preserved_in_model_string(self):
        """The ``anthropic.`` prefix is part of the Bedrock model id."""
        provider, model = resolve_provider_and_model("anthropic.claude-opus-5")
        assert provider == "anthropic"
        assert model == "anthropic.claude-opus-5"

    def test_recognised_prefix_is_stripped(self):
        provider, model = resolve_provider_and_model("anthropic/claude-opus-5")
        assert provider == "anthropic"
        assert model == "claude-opus-5"

    @pytest.mark.parametrize(
        ("model", "expected"),
        [
            ("gpt-4o", "openai"),
            ("gemini-2.5-flash", "google"),
            ("openai/gpt-4o", "openai"),
            ("meta-llama/Llama-3-70b", "openai"),
        ],
    )
    def test_other_providers_are_unaffected(self, model, expected):
        assert detect_provider(model) == expected

    def test_vertex_flag_does_not_hijack_claude_models(self):
        """Claude runs on Vertex too. Letting use_vertex_ai force "google" would
        build a Google client for a Claude model and fail at request time."""
        assert detect_provider("claude-opus-5", use_vertex_ai=True) == "anthropic"

    @pytest.mark.parametrize("model", ["gemini-2.5-flash", "gpt-4o", "some-unknown-model"])
    def test_vertex_flag_still_forces_google_for_everything_else(self, model):
        assert detect_provider(model, use_vertex_ai=True) == "google"

    def test_vertex_flag_selects_the_anthropic_vertex_backend(self, monkeypatch):
        """The flag means the same thing for Claude as it does for Gemini."""
        import sys
        from tenxgraph.core.graph.agent_internal.providers import AgentProviderMixin

        module = SimpleNamespace(
            AsyncAnthropic=MagicMock(),
            AsyncAnthropicVertex=MagicMock(),
            AsyncAnthropicBedrockMantle=MagicMock(),
        )
        monkeypatch.setitem(sys.modules, "anthropic", module)

        agent = AgentProviderMixin()
        agent.llm_kwargs = {}
        agent._create_client("anthropic", None, True)

        assert module.AsyncAnthropicVertex.called
        assert not module.AsyncAnthropic.called

    def test_explicit_backend_beats_the_vertex_flag(self, monkeypatch):
        import sys
        from tenxgraph.core.graph.agent_internal.providers import AgentProviderMixin

        module = SimpleNamespace(
            AsyncAnthropic=MagicMock(),
            AsyncAnthropicVertex=MagicMock(),
            AsyncAnthropicBedrockMantle=MagicMock(),
        )
        monkeypatch.setitem(sys.modules, "anthropic", module)

        agent = AgentProviderMixin()
        agent.llm_kwargs = {"anthropic_backend": "bedrock"}
        agent._create_client("anthropic", None, True)

        assert module.AsyncAnthropicBedrockMantle.called
        assert not module.AsyncAnthropicVertex.called


class TestClientConstruction:
    """Client selection per backend, with a stubbed anthropic module."""

    @pytest.fixture
    def fake_anthropic(self, monkeypatch):
        module = SimpleNamespace(
            AsyncAnthropic=MagicMock(name="AsyncAnthropic"),
            AsyncAnthropicVertex=MagicMock(name="AsyncAnthropicVertex"),
            AsyncAnthropicBedrockMantle=MagicMock(name="AsyncAnthropicBedrockMantle"),
        )
        monkeypatch.setitem(sys.modules, "anthropic", module)
        return module

    def test_default_backend_builds_direct_client(self, fake_anthropic, monkeypatch):
        monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
        create_llm_client("anthropic")
        assert fake_anthropic.AsyncAnthropic.called
        assert fake_anthropic.AsyncAnthropic.call_args.kwargs["api_key"] == "sk-test"

    def test_vertex_backend_builds_vertex_client(self, fake_anthropic):
        create_llm_client("anthropic", anthropic_backend="vertex")
        assert fake_anthropic.AsyncAnthropicVertex.called
        assert not fake_anthropic.AsyncAnthropic.called

    def test_bedrock_backend_builds_mantle_client(self, fake_anthropic):
        """Mantle is the Messages-API endpoint; the plain client is legacy."""
        create_llm_client("anthropic", anthropic_backend="bedrock")
        assert fake_anthropic.AsyncAnthropicBedrockMantle.called

    def test_unknown_backend_raises(self, fake_anthropic):
        with pytest.raises(ValueError, match="Unsupported anthropic_backend"):
            create_llm_client("anthropic", anthropic_backend="azure")

    def test_openai_constructor_keys_are_not_forwarded(self, fake_anthropic, monkeypatch):
        """``organization``/``project`` are not accepted by AsyncAnthropic."""
        monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
        create_llm_client("anthropic", organization="org", project="proj", max_retries=4)
        kwargs = fake_anthropic.AsyncAnthropic.call_args.kwargs
        assert "organization" not in kwargs
        assert "project" not in kwargs
        assert kwargs["max_retries"] == 4

    def test_vertex_accepts_region_and_project(self, fake_anthropic):
        create_llm_client(
            "anthropic", anthropic_backend="vertex", region="us-east5", project_id="p1"
        )
        kwargs = fake_anthropic.AsyncAnthropicVertex.call_args.kwargs
        assert kwargs["region"] == "us-east5"
        assert kwargs["project_id"] == "p1"

    def test_timeout_default_is_applied(self, fake_anthropic, monkeypatch):
        monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
        create_llm_client("anthropic")
        assert "timeout" in fake_anthropic.AsyncAnthropic.call_args.kwargs

    def test_missing_sdk_raises_with_install_command(self, monkeypatch):
        monkeypatch.setitem(sys.modules, "anthropic", None)
        with pytest.raises(ImportError, match=r"10xgraph\[anthropic\]"):
            create_llm_client("anthropic")


class TestSdkTracingOption:
    """The SDK's own spans are off by default (our ``chat`` span covers the call); a developer's
    ``open_telemetry`` is passed through unchanged; an SDK without the option gets nothing."""

    TRACES_OFF = {"traces": {"enabled": False}}

    @staticmethod
    def _module(monkeypatch, *, accepts=True):
        calls = []

        if accepts:

            def init(self, *, timeout=None, api_key=None, open_telemetry=None, **kwargs):
                calls.append({"open_telemetry": open_telemetry, **kwargs})

        else:

            def init(self, *, timeout=None, api_key=None, **kwargs):
                calls.append(kwargs)

        names = ("AsyncAnthropic", "AsyncAnthropicVertex", "AsyncAnthropicBedrockMantle")
        module = SimpleNamespace(**{n: type(n, (), {"__init__": init}) for n in names})
        monkeypatch.setitem(sys.modules, "anthropic", module)
        monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
        for key in [k for k in os.environ if k.startswith("ANTHROPIC_OPEN_TELEMETRY")]:
            monkeypatch.delenv(key)
        return calls

    @pytest.mark.parametrize("backend", [None, "vertex", "bedrock"])
    def test_default_client_turns_sdk_tracing_off(self, monkeypatch, backend):
        calls = self._module(monkeypatch)
        create_llm_client("anthropic", anthropic_backend=backend)
        assert calls[-1]["open_telemetry"] == self.TRACES_OFF

    @pytest.mark.parametrize("mine", [{}, {"traces": {"enabled": True}}, False])
    def test_developer_value_is_passed_to_the_client(self, monkeypatch, mine):
        calls = self._module(monkeypatch)
        create_llm_client("anthropic", open_telemetry=mine)
        assert calls[-1]["open_telemetry"] is mine

    def test_sdk_environment_variables_are_respected(self, monkeypatch):
        calls = self._module(monkeypatch)
        monkeypatch.setenv("ANTHROPIC_OPEN_TELEMETRY", "true")
        create_llm_client("anthropic")
        assert calls[-1]["open_telemetry"] is None

    def test_old_sdk_without_the_option_gets_nothing(self, monkeypatch):
        calls = self._module(monkeypatch, accepts=False)
        create_llm_client("anthropic")
        assert "open_telemetry" not in calls[-1]

    def test_option_is_not_sent_as_a_request_param(self):
        assert "open_telemetry" in _ANTHROPIC_EXCLUDED_KWARGS


class TestSamplingParamsSentAsGiven:
    @pytest.mark.parametrize("model", ["claude-opus-5", "claude-haiku-4-5"])
    def test_sampling_params_are_not_stripped(self, model):
        with patch.object(Agent, "_create_client", return_value=MagicMock()):
            agent = Agent(model=model, provider="anthropic", temperature=0.7, top_p=0.9, top_k=40)
        _, kwargs = agent._build_anthropic_request([{"role": "user", "content": "hi"}])
        assert (kwargs["temperature"], kwargs["top_p"], kwargs["top_k"]) == (0.7, 0.9, 40)


class TestReasoningConfig:
    def test_effort_maps_to_output_config(self):
        kwargs: dict = {}
        apply_reasoning_config({"effort": "high"}, kwargs)
        assert kwargs["thinking"] == {"type": "adaptive", "display": "summarized"}
        assert kwargs["output_config"] == {"effort": "high"}

    def test_developer_display_wins(self):
        kwargs: dict = {}
        apply_reasoning_config({"effort": "low", "display": "omitted"}, kwargs)
        assert kwargs["thinking"] == {"type": "adaptive", "display": "omitted"}

    def test_no_reasoning_config_is_a_noop(self):
        kwargs: dict = {}
        apply_reasoning_config(None, kwargs)
        assert kwargs == {}

    def test_budget_tokens_is_never_emitted(self):
        kwargs: dict = {}
        apply_reasoning_config({"thinking_budget": 5000}, kwargs)
        assert "budget_tokens" not in kwargs
        assert "thinking_budget" not in kwargs
        assert kwargs["thinking"]["type"] == "adaptive"

    def test_explicit_thinking_kwarg_wins(self):
        kwargs: dict = {"thinking": {"type": "enabled", "budget_tokens": 3000}}
        apply_reasoning_config({"effort": "high"}, kwargs)
        assert kwargs["thinking"] == {"type": "enabled", "budget_tokens": 3000}

    def test_omitted_reasoning_sends_nothing(self):
        with patch.object(Agent, "_create_client", return_value=MagicMock()):
            agent = Agent(model="claude-opus-5", provider="anthropic")
        _, kwargs = agent._build_anthropic_request([{"role": "user", "content": "hi"}])
        assert "thinking" not in kwargs and "output_config" not in kwargs

    def test_dict_is_sent_for_older_models_too(self):
        with patch.object(Agent, "_create_client", return_value=MagicMock()):
            agent = Agent(
                model="claude-haiku-4-5", provider="anthropic", reasoning_config={"effort": "low"}
            )
        _, kwargs = agent._build_anthropic_request([{"role": "user", "content": "hi"}])
        assert kwargs["thinking"] == {"type": "adaptive", "display": "summarized"}
        assert kwargs["output_config"] == {"effort": "low"}
