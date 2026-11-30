"""Run-loop log lines: run start and end at INFO, steps and routes at DEBUG, no content at INFO."""

from __future__ import annotations

import logging

import pytest

from tenxgraph.core.graph import StateGraph
from tenxgraph.core.state import AgentState, Message
from tenxgraph.utils.constants import END


USER_TEXT = "tell-me-the-secret-phrase"


def _step(state: AgentState) -> Message:
    return Message.text_message("reply-from-step", role="assistant")


def _build_graph(*, stop_after_first: bool = False):
    graph = StateGraph()
    graph.add_node("first", _step)
    graph.add_node("second", _step)
    graph.add_edge("first", "second")
    graph.add_edge("second", END)
    graph.set_entry_point("first")
    return graph.compile(interrupt_after=["first"] if stop_after_first else None)


def _input() -> dict:
    return {"messages": [Message.text_message(USER_TEXT, role="user")]}


def _graph_records(caplog, level: int) -> list[logging.LogRecord]:
    return [r for r in caplog.records if r.name == "tenxgraph.graph" and r.levelno == level]


@pytest.mark.asyncio
async def test_run_start_and_end_are_the_only_info_lines(caplog):
    app = _build_graph()
    with caplog.at_level(logging.DEBUG, logger="tenxgraph.graph"):
        await app.ainvoke(_input(), config={"thread_id": "t-info"})

    info = [r.getMessage() for r in _graph_records(caplog, logging.INFO)]
    assert len(info) == 2
    assert info[0].startswith("Graph run started") and "thread_id=t-info" in info[0]
    assert "input_messages=1" in info[0]
    assert info[1].startswith("Graph run ended")
    assert "status=completed" in info[1] and "steps=" in info[1] and "last_node=" in info[1]
    assert "duration=" in info[1]


@pytest.mark.asyncio
async def test_interrupted_run_ends_with_interrupted_status(caplog):
    app = _build_graph(stop_after_first=True)
    with caplog.at_level(logging.INFO, logger="tenxgraph.graph"):
        await app.ainvoke(_input(), config={"thread_id": "t-int"})

    end = [r.getMessage() for r in _graph_records(caplog, logging.INFO)][-1]
    assert "status=interrupted" in end


@pytest.mark.asyncio
async def test_steps_routes_and_saves_are_debug(caplog):
    app = _build_graph()
    with caplog.at_level(logging.DEBUG, logger="tenxgraph.graph"):
        await app.ainvoke(_input(), config={"thread_id": "t-debug"})

    debug = [r.getMessage() for r in _graph_records(caplog, logging.DEBUG)]
    assert any("entering node 'first'" in m for m in debug)
    assert any("entering node 'second'" in m for m in debug)
    assert any("Route 'first' -> 'second': static edge" in m for m in debug)
    assert any(m.startswith("Node 'first' started") for m in debug)
    assert any(m.startswith("Node 'first' ended: status=ok") and "duration=" in m for m in debug)
    assert any(m.startswith("Saved state") and "message(s)" in m for m in debug)


@pytest.mark.asyncio
async def test_no_node_lines_and_no_content_at_info(caplog):
    app = _build_graph()
    with caplog.at_level(logging.INFO):
        await app.ainvoke(_input(), config={"thread_id": "t-content"})

    graph_info = [r.getMessage() for r in caplog.records if r.name == "tenxgraph.graph"]
    assert not any(m.startswith(("Executing node", "Node '")) for m in graph_info)
    assert not any(USER_TEXT in r.getMessage() for r in caplog.records)
    assert not any("reply-from-step" in r.getMessage() for r in caplog.records)


@pytest.mark.asyncio
async def test_step_limit_logs_warning(caplog):
    graph = StateGraph()
    graph.add_node("loop", _step)
    graph.add_edge("loop", "loop")
    graph.set_entry_point("loop")
    app = graph.compile()
    with caplog.at_level(logging.INFO, logger="tenxgraph.graph"), pytest.raises(Exception):
        await app.ainvoke(_input(), config={"thread_id": "t-limit", "recursion_limit": 2})

    assert any(
        "step limit 2 reached" in r.getMessage() for r in _graph_records(caplog, logging.WARNING)
    )
    assert "status=failed" in [r.getMessage() for r in _graph_records(caplog, logging.INFO)][-1]
