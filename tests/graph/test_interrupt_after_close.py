"""Closing a stream at a static pause must not overwrite that pause."""

import pytest

from tenxgraph.core.graph import StateGraph
from tenxgraph.core.state import AgentState, Message
from tenxgraph.core.state.execution_state import ExecutionStatus
from tenxgraph.storage.checkpointer import InMemoryCheckpointer
from tenxgraph.utils import ResponseGranularity
from tenxgraph.utils.constants import END


@pytest.mark.asyncio
@pytest.mark.parametrize("close_at", ["pause", "next_update"])
async def test_close_at_interrupt_after_last_node(close_at):
    calls = []

    async def work(state: AgentState):
        calls.append("work")
        return Message.text_message("done", role="assistant")

    graph = StateGraph()
    graph.add_node("WORK", work)
    graph.set_entry_point("WORK")
    graph.add_edge("WORK", END)
    cp = InMemoryCheckpointer()
    app = graph.compile(checkpointer=cp, interrupt_after=["WORK"])
    config = {"thread_id": "pause-close"}
    stream = app.astream(
        {"messages": [Message.text_message("go", role="user")]},
        config,
        response_granularity=ResponseGranularity.FULL,
    )
    try:
        async for chunk in stream:
            if isinstance(chunk.data, dict) and chunk.data.get("pause") == "after":
                if close_at == "next_update":
                    await anext(stream)
                break
        else:
            pytest.fail("the graph did not emit the pause")
    finally:
        await stream.aclose()

    state = await cp.aget_state(config)
    assert state.execution_meta.status == ExecutionStatus.INTERRUPTED_AFTER
    assert state.execution_meta.interrupt_reason == "interrupt_after: WORK"
    assert state.execution_meta.interrupted_node == "WORK"
    assert await cp.aget_active_run(config) is None
    assert [m.text() for m in await cp.alist_messages(config)] == ["go", "done"]
    await app.ainvoke({}, config, response_granularity=ResponseGranularity.FULL)
    state = await cp.aget_state(config)
    assert state.execution_meta.status == ExecutionStatus.COMPLETED
    assert calls == ["work"]
    await app.aclose()
