"""Agent, LLM and tool log lines: per-call detail at DEBUG, nothing per-call at INFO."""

import logging
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from tenxgraph.core.graph import ToolNode
from tenxgraph.core.graph.agent import Agent
from tenxgraph.core.state import AgentState, Message
from tenxgraph.utils import CallbackManager


pytestmark = pytest.mark.asyncio

ARG_NEEDLE = "needle-argument-value"


def get_weather(city: str) -> str:
    return f"sunny in {city}"


def _chat_obj():
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    role="assistant", content="Hello", tool_calls=None, parsed=None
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


def _agent() -> Agent:
    agent = Agent(
        model="gpt-4o",
        provider="openai",
        api_key="x",
        api_style="chat",
        reasoning_config=None,
        system_prompt=[{"role": "system", "content": "You are helpful."}],
    )
    agent.client = MagicMock()
    agent.client.chat.completions.create = AsyncMock(return_value=_chat_obj())
    return agent


async def _call_tool(name: str, args: dict) -> Message:
    node = ToolNode([get_weather])
    return await node.invoke(
        name, args, "call_1", {"thread_id": "t1"}, AgentState(), CallbackManager()
    )


class TestLlmLogging:
    async def test_llm_start_and_end_at_debug_with_duration(self, caplog):
        agent = _agent()
        state = AgentState(context=[Message.text_message(ARG_NEEDLE)])
        with caplog.at_level(logging.DEBUG, logger="tenxgraph.agent"):
            converter = await agent.execute(state, {"thread_id": "t1", "_node_name": "AGENT"})
            await converter.invoke()

        debug = [r.getMessage() for r in caplog.records if r.levelno == logging.DEBUG]
        assert any(m.startswith("LLM call start") and "stream=False" in m for m in debug)
        end = [m for m in debug if m.startswith("LLM call ended")]
        assert end and "duration=" in end[0] and "finish_reason=stop" in end[0]
        assert "answered" in end[0]

    async def test_llm_lines_not_at_info(self, caplog):
        agent = _agent()
        state = AgentState(context=[Message.text_message(ARG_NEEDLE)])
        with caplog.at_level(logging.INFO, logger="tenxgraph"):
            converter = await agent.execute(state, {"thread_id": "t1", "_node_name": "AGENT"})
            await converter.invoke()
        assert not [r for r in caplog.records if "LLM call" in r.getMessage()]
        assert ARG_NEEDLE not in caplog.text

    async def test_agent_init_is_not_info(self, caplog):
        with caplog.at_level(logging.INFO, logger="tenxgraph.agent"):
            _agent()
        assert not [r for r in caplog.records if "Agent initialized" in r.getMessage()]


class TestToolLogging:
    async def test_tool_end_line_at_debug(self, caplog):
        with caplog.at_level(logging.DEBUG, logger="tenxgraph.graph.tool_node"):
            await _call_tool("get_weather", {"city": "Paris"})
        ended = [
            r for r in caplog.records if r.levelno == logging.DEBUG and "ended" in r.getMessage()
        ]
        assert ended
        text = ended[0].getMessage()
        assert "get_weather" in text and "duration=" in text and "status=ok" in text

    async def test_no_tool_line_or_arguments_at_info(self, caplog):
        with caplog.at_level(logging.INFO, logger="tenxgraph"):
            await _call_tool("get_weather", {"city": ARG_NEEDLE})
        assert not [r for r in caplog.records if "tool" in r.getMessage().lower()]
        assert ARG_NEEDLE not in caplog.text

    async def test_tool_arguments_only_at_debug(self, caplog):
        with caplog.at_level(logging.DEBUG, logger="tenxgraph.graph.tool_node"):
            await _call_tool("get_weather", {"city": ARG_NEEDLE})
        assert all(
            r.levelno == logging.DEBUG for r in caplog.records if ARG_NEEDLE in r.getMessage()
        )
        assert ARG_NEEDLE in caplog.text

    async def test_unknown_tool_warns(self, caplog):
        with caplog.at_level(logging.INFO, logger="tenxgraph.graph.tool_node"):
            await _call_tool("missing_tool", {})
        warned = [r for r in caplog.records if r.levelno == logging.WARNING]
        assert warned and "missing_tool" in warned[0].getMessage()


async def test_failed_tool_ends_with_error_status(caplog):
    node = ToolNode([get_weather])
    with caplog.at_level(logging.DEBUG, logger="tenxgraph.graph.tool_node"):
        await node.invoke(
            "get_weather", {}, "call_1", {"thread_id": "t1"}, AgentState(), CallbackManager()
        )
    assert any("status=error" in r.getMessage() for r in caplog.records)
