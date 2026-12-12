"""Regression tests for graph-only Agent kwargs and dropped media diagnostics."""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from tenxgraph.core.graph import Agent
from tenxgraph.core.state import AgentState
from tenxgraph.prebuilt.agent import ReactAgent


@pytest.mark.parametrize("factory", [Agent, ReactAgent])
@pytest.mark.parametrize("keyword", ["media_store", "checkpointer", "store"])
def test_graph_only_kwargs_are_rejected(factory, keyword):
    with patch.object(Agent, "_create_client", return_value=MagicMock()) as create:
        with pytest.raises(TypeError, match=rf"{keyword}.*compile"):
            factory(model="gpt-4o", provider="openai", **{keyword: None})
        create.assert_not_called()


@pytest.mark.parametrize("factory", [Agent, ReactAgent])
def test_provider_kwargs_are_still_allowed(factory):
    with patch.object(Agent, "_create_client", return_value=MagicMock()):
        result = factory(model="gpt-4o", provider="openai", custom_provider_setting="value")
    agent = result._agent if isinstance(result, ReactAgent) else result
    assert agent.llm_kwargs["custom_provider_setting"] == "value"


@pytest.mark.asyncio
@pytest.mark.parametrize("has_media", [False, True])
@pytest.mark.parametrize("multimodal", [False, True])
async def test_execute_warns_only_when_dropping_media(caplog, has_media, multimodal):
    kwargs = {"multimodal_config": MagicMock()} if multimodal else {}
    with patch.object(Agent, "_create_client", return_value=MagicMock()):
        agent = Agent(model="gpt-4o", provider="openai", **kwargs)
    state = AgentState()
    messages = [{"role": "user", "content": "hello"}]
    if has_media:
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "hello"},
                    {"type": "image_url", "image_url": {"url": "https://example.test/img"}},
                    {"type": "input_audio", "input_audio": {"data": "YWJj", "format": "wav"}},
                ],
            }
        ]

    agent._trim_context = AsyncMock(return_value=state)
    agent._resolve_media_in_messages = AsyncMock(side_effect=lambda msgs: msgs)
    agent._resolve_tools = AsyncMock(return_value=[])
    agent._call_llm_with_retry = AsyncMock(return_value=MagicMock())
    agent._build_skill_prompts = MagicMock(return_value=[])
    agent._build_memory_block = AsyncMock(return_value=None)

    base = "tenxgraph.core.graph.agent_internal.execution"
    with (
        patch(f"{base}.convert_messages", return_value=messages),
        patch(f"{base}.ModelResponseConverter"),
        patch("tenxgraph.runtime.publisher.publish.publish_event"),
        caplog.at_level("WARNING"),
    ):
        await agent.execute(state, {"_node_name": "SUPPORT"})

    sent = agent._call_llm_with_retry.call_args.kwargs["messages"]
    records = [
        r.getMessage()
        for r in caplog.records
        if r.levelname == "WARNING" and "media part" in r.getMessage()
    ]
    if has_media and not multimodal:
        assert sent == [{"role": "user", "content": "hello"}]
        assert len(records) == 1
        assert "SUPPORT" in records[0]
        assert "2 media part" in records[0]
        assert "example.test" not in records[0]
    else:
        assert sent == messages
        assert records == []
