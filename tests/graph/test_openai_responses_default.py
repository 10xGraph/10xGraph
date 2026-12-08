"""OpenAI Agent defaults to the Responses API; structured output and reasoning routing."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from pydantic import BaseModel

from tenxgraph.core.graph.agent import Agent
from tenxgraph.core.state.message import Message
from tenxgraph.prebuilt.agent.react import ReactAgent
from tenxgraph.runtime.adapters.llm.openai_converter import OpenAIConverter
from tenxgraph.runtime.adapters.llm.openai_responses_converter import OpenAIResponsesConverter


MESSAGES = [{"role": "user", "content": "Hi"}]
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Weather",
            "parameters": {"type": "object", "properties": {}},
        },
    }
]
USAGE = SimpleNamespace(
    input_tokens=1,
    output_tokens=2,
    total_tokens=3,
    output_tokens_details=SimpleNamespace(reasoning_tokens=0),
    input_tokens_details=SimpleNamespace(cached_tokens=0),
)


class Answer(BaseModel):
    answer: str


def _responses_obj(parsed=None):
    return SimpleNamespace(
        id="resp_1",
        model="gpt-6-luna",
        status="completed",
        created_at=1700000000,
        output=[],
        usage=USAGE,
        output_parsed=parsed,
        model_dump=MagicMock(return_value={"id": "resp_1"}),
    )


def _chat_obj(parsed=None):
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    role="assistant", content="Hello", tool_calls=None, parsed=parsed
                ),
                finish_reason="stop",
            )
        ],
        usage=SimpleNamespace(
            prompt_tokens=1, completion_tokens=2, total_tokens=3, completion_tokens_details=None
        ),
        model="gpt-4o",
        id="chatcmpl-1",
        model_dump=MagicMock(return_value={"id": "chatcmpl-1"}),
    )


def _client():
    client = MagicMock()
    client.responses.create = AsyncMock(return_value=_responses_obj())
    client.responses.parse = AsyncMock(return_value=_responses_obj(Answer(answer="42")))
    client.chat.completions.create = AsyncMock(return_value=_chat_obj())
    client.chat.completions.parse = AsyncMock(return_value=_chat_obj(Answer(answer="42")))
    return client


def _api_error(status, message, param=None):
    """A real OpenAI SDK status error, as the client raises it."""
    import openai

    # openai 3.x runs on httpx2, 1.x/2.x on httpx; use whichever is installed.
    try:
        import httpx2 as httpx_mod
    except ImportError:
        import httpx as httpx_mod

    request = httpx_mod.Request("POST", "http://localhost:8000/v1/responses")
    response = httpx_mod.Response(status, request=request)
    cls = {
        400: openai.BadRequestError,
        404: openai.NotFoundError,
        429: openai.RateLimitError,
    }.get(status, openai.APIStatusError)
    body = {"message": message, "param": param, "type": "invalid_request_error"}
    return cls(message, response=response, body=body)


def _agent(client=None, model="gpt-6-luna", **kwargs):
    client = client or _client()
    with patch.object(Agent, "_create_client", return_value=client):
        agent = Agent(model=model, provider="openai", **kwargs)
    agent.client = client
    return agent


class TestDefaultStyle:
    def test_no_base_url_defaults_to_responses(self):
        assert _agent().api_style == "responses"

    def test_base_url_defaults_to_chat(self):
        assert _agent(base_url="http://localhost:11434/v1").api_style == "chat"

    def test_explicit_chat_wins_without_base_url(self):
        assert _agent(api_style="chat").api_style == "chat"

    def test_explicit_responses_wins_with_base_url(self):
        agent = _agent(api_style="responses", base_url="http://localhost:11434/v1")
        assert agent.api_style == "responses"


@pytest.mark.asyncio
class TestMaintainerCase:
    async def test_tools_use_responses_and_omitted_reasoning_sends_none(self):
        client = _client()
        agent = _agent(client)
        await agent._call_llm(MESSAGES, tools=TOOLS, stream=False)

        client.chat.completions.create.assert_not_called()
        kwargs = client.responses.create.call_args.kwargs
        assert "reasoning" not in kwargs
        assert "reasoning_effort" not in kwargs
        assert kwargs["tools"][0]["name"] == "get_weather"


@pytest.mark.asyncio
class TestChatReasoning:
    async def test_omitted_reasoning_not_sent_on_chat(self):
        client = _client()
        agent = _agent(client, api_style="chat")
        await agent._call_llm(MESSAGES, tools=TOOLS, stream=False)
        assert "reasoning_effort" not in client.chat.completions.create.call_args.kwargs

    async def test_omitted_reasoning_not_sent_on_chat_with_base_url(self):
        client = _client()
        agent = _agent(client, base_url="http://localhost:8000/v1")
        await agent._call_llm(MESSAGES, tools=None, stream=False)
        kwargs = client.chat.completions.create.call_args.kwargs
        assert "reasoning_effort" not in kwargs
        assert "extra_body" not in kwargs

    async def test_explicit_reasoning_sent_on_chat(self):
        client = _client()
        agent = _agent(client, api_style="chat", reasoning_config={"effort": "high"})
        await agent._call_llm(MESSAGES, tools=TOOLS, stream=False)
        assert client.chat.completions.create.call_args.kwargs["reasoning_effort"] == "high"

    async def test_explicit_reasoning_extra_body_with_base_url(self):
        client = _client()
        agent = _agent(
            client, base_url="http://localhost:8000/v1", reasoning_config={"effort": "low"}
        )
        await agent._call_llm(MESSAGES, tools=None, stream=False)
        kwargs = client.chat.completions.create.call_args.kwargs
        assert kwargs["reasoning_effort"] == "low"
        assert kwargs["extra_body"]["reasoning"] == {"effort": "low"}

    @pytest.mark.parametrize("value", [True, False])
    async def test_bool_is_deprecated_and_ignored(self, value):
        with pytest.warns(DeprecationWarning, match="deprecated and is ignored"):
            agent = _agent(_client(), api_style="chat", reasoning_config=value)
        assert agent.reasoning_config is None


@pytest.mark.asyncio
class TestReactAgentChatReasoning:
    def _react(self, client, **kwargs):
        with patch.object(Agent, "_create_client", return_value=client):
            react = ReactAgent(
                model="gpt-mock",
                provider="openai",
                base_url="http://localhost:8000/v1",
                **kwargs,
            )
        react._agent.client = client
        return react._agent

    async def test_default_sends_no_reasoning_on_chat(self):
        client = _client()
        agent = self._react(client)
        await agent._call_llm(MESSAGES, tools=None, stream=False)
        kwargs = client.chat.completions.create.call_args.kwargs
        assert "reasoning_effort" not in kwargs
        assert "extra_body" not in kwargs

    async def test_explicit_config_is_sent_on_chat(self):
        client = _client()
        agent = self._react(client, reasoning_config={"effort": "low"})
        await agent._call_llm(MESSAGES, tools=None, stream=False)
        kwargs = client.chat.completions.create.call_args.kwargs
        assert kwargs["reasoning_effort"] == "low"
        assert kwargs["extra_body"]["reasoning"] == {"effort": "low"}


class TestReactAgentReasoningConfig:
    _react = TestReactAgentChatReasoning._react

    def test_bool_is_deprecated_and_ignored(self):
        with pytest.warns(DeprecationWarning, match="deprecated and is ignored"):
            react = self._react(_client(), reasoning_config=False)
        assert react.reasoning_config is None

    def test_omitted_config_is_none_on_every_provider(self):
        with patch.object(Agent, "_create_client", return_value=MagicMock()):
            google = ReactAgent(model="gemini-2.5-flash", provider="google")._agent
            claude = ReactAgent(model="claude-sonnet-4-5", provider="anthropic")._agent
        assert google.reasoning_config is None
        assert claude.reasoning_config is None


@pytest.mark.asyncio
class TestStickyFallback:
    async def test_probe_once_then_chat(self, caplog):
        client = _client()
        client.responses.create = AsyncMock(side_effect=_api_error(404, "Not Found"))
        agent = _agent(client, api_style="responses", base_url="http://localhost:8000/v1")

        with caplog.at_level("WARNING", logger="tenxgraph.agent"):
            await agent._call_llm(MESSAGES, tools=None, stream=False)
            await agent._call_llm(MESSAGES, tools=None, stream=False)
            await agent._call_llm(MESSAGES, tools=None, stream=False)

        assert client.responses.create.await_count == 1
        assert client.chat.completions.create.await_count == 3
        warnings = [r for r in caplog.records if "Responses API not supported" in r.getMessage()]
        assert len(warnings) == 1

    async def test_sticky_state_shared_with_attempt_copies(self):
        client = _client()
        client.responses.create = AsyncMock(side_effect=_api_error(404, "Not Found"))
        agent = _agent(client, api_style="responses", base_url="http://localhost:8000/v1")
        bound = agent._bind_attempt(agent.model, "openai", client, agent.base_url)

        await bound._call_llm(MESSAGES, tools=None, stream=False)
        await agent._call_llm(MESSAGES, tools=None, stream=False)

        assert client.responses.create.await_count == 1

    async def test_no_base_url_error_propagates_and_is_not_sticky(self):
        client = _client()
        client.responses.create = AsyncMock(side_effect=Exception("boom"))
        agent = _agent(client)
        for _ in range(2):
            with pytest.raises(Exception, match="boom"):
                await agent._call_llm(MESSAGES, tools=None, stream=False)
        assert client.responses.create.await_count == 2
        client.chat.completions.create.assert_not_called()


@pytest.mark.asyncio
class TestFallbackOnlyOnUnsupported:
    """Only 404/405/501 switch a base_url to chat; transient errors raise and do not stick."""

    @pytest.mark.parametrize("status", [404, 405, 501])
    async def test_unsupported_status_switches_to_chat(self, status):
        client = _client()
        client.responses.create = AsyncMock(side_effect=_api_error(status, "unsupported"))
        agent = _agent(client, api_style="responses", base_url="http://localhost:8000/v1")

        await agent._call_llm(MESSAGES, tools=None, stream=False)

        assert agent.base_url in agent._responses_unsupported_urls
        client.chat.completions.create.assert_awaited_once()

    async def test_rate_limit_raises_and_does_not_switch(self):
        client = _client()
        client.responses.create = AsyncMock(
            side_effect=[_api_error(429, "Rate limit reached"), _responses_obj()]
        )
        agent = _agent(client, api_style="responses", base_url="http://localhost:8000/v1")

        with pytest.raises(Exception, match="Rate limit"):
            await agent._call_llm(MESSAGES, tools=None, stream=False)
        await agent._call_llm(MESSAGES, tools=None, stream=False)

        assert agent._responses_unsupported_urls == set()
        assert client.responses.create.await_count == 2
        client.chat.completions.create.assert_not_called()
        assert agent._effective_api_style == "responses"

    async def test_timeout_raises_and_does_not_switch(self):
        import openai

        try:
            import httpx2 as httpx_mod
        except ImportError:
            import httpx as httpx_mod

        timeout = openai.APITimeoutError(request=httpx_mod.Request("POST", "http://x/v1/responses"))
        client = _client()
        client.responses.create = AsyncMock(side_effect=timeout)
        agent = _agent(client, api_style="responses", base_url="http://localhost:8000/v1")

        with pytest.raises(openai.APITimeoutError):
            await agent._call_llm(MESSAGES, tools=None, stream=False)

        assert agent._responses_unsupported_urls == set()
        client.chat.completions.create.assert_not_called()


@pytest.mark.asyncio
class TestReasoningSummaryDefault:
    async def test_explicit_effort_gets_auto_summary(self):
        client = _client()
        config = {"effort": "high"}
        agent = _agent(client, reasoning_config=config)
        await agent._call_llm(MESSAGES, tools=None, stream=False)

        assert client.responses.create.call_args.kwargs["reasoning"] == {
            "effort": "high",
            "summary": "auto",
        }
        assert config == {"effort": "high"}  # the user's dict is not mutated

    async def test_explicit_summary_is_kept(self):
        client = _client()
        agent = _agent(client, reasoning_config={"effort": "low", "summary": "concise"})
        await agent._call_llm(MESSAGES, tools=None, stream=False)
        assert client.responses.create.call_args.kwargs["reasoning"]["summary"] == "concise"

    async def test_reasoning_off_sends_no_reasoning(self):
        client = _client()
        agent = _agent(client, reasoning_config=None)
        await agent._call_llm(MESSAGES, tools=None, stream=False)
        assert "reasoning" not in client.responses.create.call_args.kwargs


@pytest.mark.asyncio
class TestReasoningRejectedRaises:
    """A provider 400 about reasoning is raised as is; there is no retry."""

    async def test_explicit_dict_rejected_raises_once(self):
        import openai

        client = _client()
        rejected = _api_error(400, "Unsupported parameter: 'reasoning.effort'", "reasoning.effort")
        client.responses.create = AsyncMock(side_effect=rejected)
        agent = _agent(client, model="gpt-4o", reasoning_config={"effort": "high"})

        with pytest.raises(openai.BadRequestError):
            await agent._call_llm(MESSAGES, tools=None, stream=False)
        assert client.responses.create.await_count == 1

    async def test_omitted_reasoning_sends_no_reasoning_to_non_reasoning_model(self):
        client = _client()
        agent = _agent(client, model="gpt-4o")
        await agent._call_llm(MESSAGES, tools=None, stream=False)
        assert "reasoning" not in client.responses.create.call_args.kwargs

    async def test_dict_sent_as_given_on_responses(self):
        client = _client()
        agent = _agent(client, reasoning_config={"effort": "low"})
        await agent._call_llm(MESSAGES, tools=None, stream=False)
        assert client.responses.create.call_args.kwargs["reasoning"] == {
            "effort": "low",
            "summary": "auto",
        }


@pytest.mark.asyncio
class TestStructuredOutput:
    async def test_responses_uses_parse_with_text_format(self):
        client = _client()
        agent = _agent(client, output_schema=Answer)
        result = await agent._call_llm(MESSAGES, tools=TOOLS, stream=True)

        client.responses.create.assert_not_called()
        client.chat.completions.parse.assert_not_called()
        kwargs = client.responses.parse.call_args.kwargs
        assert kwargs["text_format"] is Answer
        assert kwargs["stream"] is False
        assert "reasoning" not in kwargs
        assert agent._effective_api_style == "responses"

        message = await OpenAIResponsesConverter().convert_response(result)
        assert message.parsed_content == Answer(answer="42")

    async def test_chat_uses_non_beta_parse(self):
        client = _client()
        client.beta = None  # any use of client.beta would raise AttributeError
        agent = _agent(client, api_style="chat", output_schema=Answer)
        result = await agent._call_llm(MESSAGES, tools=None, stream=False)

        client.chat.completions.parse.assert_awaited_once()
        kwargs = client.chat.completions.parse.call_args.kwargs
        assert kwargs["response_format"] is Answer
        assert kwargs["stream"] is False
        assert "reasoning_effort" not in kwargs

        message = await OpenAIConverter().convert_response(result)
        assert message.parsed_content == Answer(answer="42")

    async def test_chat_with_schema_and_explicit_reasoning(self):
        client = _client()
        agent = _agent(
            client, api_style="chat", output_schema=Answer, reasoning_config={"effort": "low"}
        )
        await agent._call_llm(MESSAGES, tools=None, stream=False)
        assert client.chat.completions.parse.call_args.kwargs["reasoning_effort"] == "low"

    async def test_responses_streaming_converter_handles_whole_response(self):
        parsed = Answer(answer="7")
        out = [
            m
            async for m in OpenAIResponsesConverter().convert_streaming_response(
                {}, "node", _responses_obj(parsed)
            )
        ]
        assert len(out) == 1
        assert isinstance(out[0], Message)
        assert out[0].parsed_content == parsed

    async def test_plain_response_has_no_parsed_content(self):
        message = await OpenAIResponsesConverter().convert_response(_responses_obj())
        assert message.parsed_content is None


@pytest.mark.asyncio
class TestMediaOutput:
    async def test_image_output_ignores_responses_default(self):
        client = _client()
        client.images.generate = AsyncMock(return_value=MagicMock())
        agent = _agent(client, model="gpt-image-1", output_type="image")
        await agent._call_llm(MESSAGES, tools=None, stream=False)
        client.images.generate.assert_awaited_once()
        client.responses.create.assert_not_called()
