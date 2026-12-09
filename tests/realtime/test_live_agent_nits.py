"""LiveAgent nits: ToolResult unwrap, all_tools config, failed reconnect, graph_end order."""

import pytest

from tenxgraph.core.graph.tool_node import ToolNode, ToolResult
from tenxgraph.core.realtime.base import ToolCallEvent
from tenxgraph.core.realtime.live_agent import LiveAgent
from tenxgraph.core.state import AgentState
from tenxgraph.utils import CallbackManager
from tenxgraph.utils.callbacks import GraphLifecycleHook
from tests.realtime.test_live_agent import MODEL, FakeRealtimeClient, _closed_queue, _factory


def _agent(client, *tools):
    return LiveAgent(MODEL, tool_node=ToolNode(list(tools)), realtime_client_factory=lambda: client)


@pytest.mark.asyncio
async def test_tool_result_is_unwrapped_for_the_model():
    def tool() -> ToolResult:
        """Return a ToolResult."""
        return ToolResult(message="done", is_error=True)

    agent = _agent(FakeRealtimeClient(), tool)
    agent._session_tool_names = frozenset({"tool"})
    agent._active_client = client = FakeRealtimeClient()
    event = ToolCallEvent(id="c1", name="tool", args={})
    out = await agent._run_tool(event, {}, AgentState(), CallbackManager())

    assert client.tool_responses == [("c1", "tool", {"result": "done"})]
    assert out.status == "error"


@pytest.mark.asyncio
async def test_all_tools_receives_the_run_config():
    seen = {}
    node = ToolNode([lambda: None])

    async def all_tools(tags=None, config=None):
        seen["config"] = config
        return []

    node.all_tools = all_tools
    agent = LiveAgent(MODEL, tool_node=node, realtime_client_factory=_factory(FakeRealtimeClient()))
    await agent._resolve_session_tools(agent.realtime_config, {"thread_id": "t9"})
    assert seen["config"] == {"thread_id": "t9"}


@pytest.mark.asyncio
async def test_failed_reconnect_clears_the_active_client():
    class _Failing(FakeRealtimeClient):
        async def connect(self, config, resume_handle=None):
            raise RuntimeError("down")

    old = FakeRealtimeClient()
    agent = LiveAgent(MODEL, realtime_client_factory=_factory(_Failing()))
    agent._active_client = old
    with pytest.raises(RuntimeError):
        await agent._reconnect(agent.realtime_config)
    assert old.closed is True
    assert agent._active_client is None


class _Order(GraphLifecycleHook):
    def __init__(self, log):
        self.log = log

    async def on_graph_end(self, ctx, final_state, messages, total_steps):
        self.log.append("graph_end")


@pytest.mark.asyncio
async def test_graph_end_fires_after_final_save():
    log = []
    cm = CallbackManager()
    cm.register_lifecycle_hook(_Order(log))
    agent = LiveAgent(MODEL, realtime_client_factory=_factory(FakeRealtimeClient()))

    async def final_save(config, state, checkpointer):
        log.append("final_save")

    agent._final_save = final_save
    _ = [e async for e in agent.arun(_closed_queue(), {"thread_id": "t"}, callback_manager=cm)]
    assert log == ["final_save", "graph_end"]
