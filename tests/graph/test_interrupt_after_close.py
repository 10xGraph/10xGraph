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


@pytest.mark.asyncio
async def test_completed_thread_starts_a_new_turn():
    calls = []

    async def work(state: AgentState):
        calls.append(state.context[-1].text())
        return Message.text_message("done", role="assistant")

    graph = StateGraph()
    graph.add_node("WORK", work)
    graph.set_entry_point("WORK")
    graph.add_edge("WORK", END)
    cp = InMemoryCheckpointer()
    app = graph.compile(checkpointer=cp)
    config = {"thread_id": "completed-new-turn"}
    try:
        for prompt in ("first", "second"):
            await app.ainvoke(
                {"messages": [Message.text_message(prompt, role="user")]}, config
            )
            state = await cp.aget_state(config)
            assert state.execution_meta.status == ExecutionStatus.COMPLETED
        assert calls == ["first", "second"]
        assert [m.text() for m in await cp.alist_messages(config)] == [
            "first", "done", "second", "done"
        ]
    finally:
        await app.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("already_saved", [True, False])
@pytest.mark.parametrize("with_callback", [True, False])
async def test_finalize_completed_run_optional_callback(
    monkeypatch, already_saved, with_callback
):
    import asyncio
    from unittest.mock import AsyncMock, Mock

    from tenxgraph.core.graph.utils import handler_utils
    from tenxgraph.core.graph.utils.utils import LastSave

    state = AgentState()
    state.set_current_node("WORK")
    saved = LastSave()
    if already_saved:
        state.set_current_node(END)
        state.complete()
        saved.completed = True
        saved.task = asyncio.get_running_loop().create_future()
        saved.task.set_result(None)

    sync = AsyncMock()
    monkeypatch.setattr(handler_utils, "sync_data", sync)
    publish = Mock()
    callback = publish if with_callback else None
    await handler_utils.finalize_cancelled_run(
        state,
        {"thread_id": "finalize-completed"},
        [],
        "WORK",
        last_save=saved,
        resume_at=END,
        on_completed=callback,
    )
    assert state.execution_meta.status == ExecutionStatus.COMPLETED
    if already_saved:
        assert state.execution_meta.current_node == END
        sync.assert_not_awaited()
    else:
        sync.assert_awaited_once()
    if with_callback:
        publish.assert_called_once_with()
    else:
        publish.assert_not_called()
