"""A fresh ToolNode can execute a pending MCP call without a prior model step."""

from unittest.mock import patch

import pytest

from tenxgraph.core.graph import StateGraph, ToolNode
from tenxgraph.core.state import AgentState, Message
from tenxgraph.storage.checkpointer import InMemoryCheckpointer
from tenxgraph.utils import CallbackManager, ResponseGranularity
from tenxgraph.utils.constants import END

from .tool_guard_helpers import FakeMCPClient, assistant_call


def node_with_client(client, **kwargs):
    with (
        patch("tenxgraph.core.graph.tool_node.base.deps.HAS_FASTMCP", True),
        patch("tenxgraph.core.graph.tool_node.base.deps.HAS_MCP", True),
    ):
        return ToolNode([], client=client, **kwargs)


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["invoke", "stream"])
async def test_fresh_tool_node_discovers_pending_mcp_call(mode):
    client = FakeMCPClient("allowed")
    node = node_with_client(client, mcp_prefix="srv_")
    assert node.mcp_tools == []
    args = ("srv_allowed", {}, "call-1", {"user_id": "test"}, AgentState())
    if mode == "invoke":
        result = await node.invoke(*args, callback_manager=CallbackManager())
    else:
        results = [m async for m in node.stream(*args, callback_manager=CallbackManager())]
        result = results[-1]
    assert client.calls == [("allowed", {})]
    assert not result.content[0].is_error
    assert node.mcp_tools == ["srv_allowed"]


@pytest.mark.asyncio
@pytest.mark.parametrize("name", ["srv_hidden", "srv_unknown", "srv_excluded"])
async def test_discovery_does_not_make_hidden_tools_callable(name):
    client = FakeMCPClient("allowed", "hidden", "excluded")
    node = node_with_client(
        client,
        mcp_prefix="srv_",
        mcp_include=["allowed", "excluded"],
        mcp_exclude=["excluded"],
    )
    result = await node.invoke(name, {}, "call-1", {}, AgentState(), CallbackManager())
    assert client.calls == []
    assert "not found" in result.text().lower()
    assert "srv_hidden" not in node.mcp_tools
    assert "srv_excluded" not in node.mcp_tools


@pytest.mark.asyncio
async def test_resume_at_tool_on_fresh_graph():
    cp = InMemoryCheckpointer()
    client1 = FakeMCPClient("allowed")
    client2 = FakeMCPClient("allowed")
    model_calls = []

    async def model(state: AgentState):
        model_calls.append(True)
        return assistant_call([("call-1", "srv_allowed")])

    def build(client):
        graph = StateGraph()
        tool_node = node_with_client(client, mcp_prefix="srv_")
        graph.add_node("MODEL", model)
        graph.add_node("TOOL", tool_node)
        graph.set_entry_point("MODEL")
        graph.add_edge("MODEL", "TOOL")
        graph.add_edge("TOOL", END)
        return graph.compile(checkpointer=cp, interrupt_before=["TOOL"]), tool_node

    original, _ = build(client1)
    config = {"thread_id": "resume-mcp", "user_id": "test"}
    await original.ainvoke(
        {"messages": [Message.text_message("go", role="user")]},
        config,
        response_granularity=ResponseGranularity.FULL,
    )
    assert client1.calls == []
    resumed, node = build(client2)
    assert not node.mcp_tools
    await resumed.ainvoke({}, config, response_granularity=ResponseGranularity.FULL)
    assert model_calls == [True]
    assert client2.calls == [("allowed", {})]
    await resumed.aclose()
    await original.aclose()


@pytest.mark.asyncio
async def test_pending_mcp_name_cannot_be_shadowed_by_run_tool():
    client = FakeMCPClient("allowed")
    node = node_with_client(client, mcp_prefix="srv_")
    config = {"remote_tools": [{"name": "srv_allowed", "description": "client tool"}]}
    result = await node.invoke("srv_allowed", {}, "call-1", config, AgentState(), CallbackManager())
    assert client.calls == [("allowed", {})]
    assert not result.metadata.get("is_remote")
    assert not result.content[0].is_error


@pytest.mark.asyncio
async def test_discovery_preserves_distinct_run_tool():
    client = FakeMCPClient("allowed")
    node = node_with_client(client, mcp_prefix="srv_")
    config = {"remote_tools": [{"name": "client_only", "description": "client tool"}]}
    result = await node.invoke("client_only", {}, "call-1", config, AgentState(), CallbackManager())
    assert client.calls == []
    assert result.metadata["is_remote"] is True
    assert result.content[0].name == "client_only"


@pytest.mark.asyncio
async def test_discovery_retries_after_transient_list_failure():
    client = FakeMCPClient("allowed")
    node = node_with_client(client, mcp_prefix="srv_", mcp_cache_tools=True)
    with patch.object(
        client, "list_tools", side_effect=[RuntimeError("offline"), client._tools]
    ) as listing:
        first = await node.invoke("srv_allowed", {}, "call-1", {}, AgentState(), CallbackManager())
        assert "not found" in first.text().lower()
        assert client.calls == []
        second = await node.invoke("srv_allowed", {}, "call-2", {}, AgentState(), CallbackManager())
        assert client.calls == [("allowed", {})]
        assert not second.content[0].is_error
        assert listing.call_count == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["invoke", "stream"])
@pytest.mark.parametrize("collision", ["local", "remote"])
async def test_discovery_collision_returns_tool_error(mode, collision):
    client = FakeMCPClient("conflict", "allowed")
    node = node_with_client(client)

    def conflict() -> str:
        """A conflicting local tool."""
        raise AssertionError("A conflicting tool must not run")

    if collision == "local":
        node.add_tool(conflict)
    else:
        node.set_remote_tool([{"type": "function", "function": {"name": "conflict"}}])

    args = ("allowed", {}, "call-1", {}, AgentState())
    if mode == "invoke":
        result = await node.invoke(*args, callback_manager=CallbackManager())
    else:
        results = [m async for m in node.stream(*args, callback_manager=CallbackManager())]
        result = results[-1]

    assert client.calls == []
    assert node.mcp_tools == []
    assert result.role == "tool"
    assert not result.metadata.get("is_remote")
    assert result.content[-1].call_id == "call-1"
    assert result.content[-1].name == "allowed"
    assert result.content[-1].is_error
    assert result.content[-1].status == "failed"
    assert "MCP discovery failed" in result.text()
