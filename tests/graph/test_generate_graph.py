"""Graph exports must not expose dynamic routing placeholders as node targets."""

import logging

import pytest

from tenxgraph.core.exceptions import GraphError
from tenxgraph.core.graph import StateGraph
from tenxgraph.core.state import AgentState, Message
from tenxgraph.storage.checkpointer import InMemoryCheckpointer
from tenxgraph.utils.constants import END, START


def noop(state: AgentState) -> dict:
    return {}


@pytest.mark.parametrize("target", ["B", END])
@pytest.mark.asyncio
async def test_unknown_targets_are_exported_separately(caplog, target):
    visited = []

    def b(state: AgentState) -> dict:
        visited.append("B")
        return {}

    def pick(state: AgentState) -> str:
        return target

    graph = StateGraph(AgentState())
    graph.add_node("A", noop).add_node("B", b)
    graph.set_entry_point("A")
    graph.add_conditional_edges("A", pick)
    graph.add_edge("B", END)

    with caplog.at_level(logging.WARNING, logger="tenxgraph.graph"):
        compiled = graph.compile(checkpointer=InMemoryCheckpointer())
        assert not caplog.records
        async with compiled:
            exported = compiled.generate_graph()
            assert exported["conditional_edges"] == [
                {"source": "A", "targets_known": False}
            ]
            names = {node["name"] for node in exported["nodes"]}
            assert all(edge["target"] in names for edge in exported["edges"])
            assert [(e["source"], e["target"]) for e in exported["edges"]] == [
                (START, "A"),
                ("B", END),
            ]
            assert exported["info"]["edge_count"] == len(exported["edges"])
            assert caplog.messages == [
                "Conditional edge from 'A' has no known targets; "
                "pass path_map to show it in the graph view."
            ]
            # Exporting must leave the internal dynamic edge usable by the executor.
            await compiled.ainvoke(
                {"messages": [Message.text_message("route", "user")]},
                config={"thread_id": "export-test", "user_id": "test-user"},
            )
            assert visited == (["B"] if target == "B" else [])


@pytest.mark.parametrize("mapped", [False, True])
@pytest.mark.asyncio
async def test_known_targets_keep_existing_edge_representation(caplog, mapped):
    graph = StateGraph(AgentState())
    graph.add_node("A", noop).add_node("B", noop)
    graph.set_entry_point("A")
    if mapped:
        graph.add_conditional_edges(
            "A", lambda state: "next", {"next": "B", "done": END}
        )
    else:
        graph.add_edge("A", "B")
    graph.add_edge("B", END)

    with caplog.at_level(logging.WARNING, logger="tenxgraph.graph"):
        async with graph.compile(checkpointer=InMemoryCheckpointer()) as compiled:
            exported = compiled.generate_graph()
    assert exported["conditional_edges"] == []
    expected = [(START, "A"), ("A", "B")]
    if mapped:
        expected.append(("A", END))
    expected.append(("B", END))
    assert [(e["source"], e["target"]) for e in exported["edges"]] == expected
    assert all(set(edge) == {"id", "source", "target"} for edge in exported["edges"])
    assert exported["info"]["edge_count"] == len(expected)
    assert not caplog.records


def test_compile_rejects_an_empty_static_target():
    graph = StateGraph(AgentState())
    graph.add_node("A", noop)
    graph.set_entry_point("A")
    graph.add_edge("A", END)
    graph.add_edge("A", "")

    with pytest.raises(GraphError, match="Edge from 'A' has an empty target"):
        graph.compile(checkpointer=InMemoryCheckpointer())


@pytest.mark.asyncio
async def test_graph_export_skips_an_edge_to_a_missing_node(caplog):
    graph = StateGraph(AgentState())
    graph.add_node("A", noop)
    graph.set_entry_point("A")
    graph.add_edge("A", END)

    async with graph.compile(checkpointer=InMemoryCheckpointer()) as compiled:
        # The compiled graph still references the builder after validation.
        graph.add_edge("A", "missing")
        exported = compiled.generate_graph()

    assert [(e["source"], e["target"]) for e in exported["edges"]] == [
        (START, "A"),
        ("A", END),
    ]
    assert exported["conditional_edges"] == []
    assert not caplog.records


@pytest.mark.asyncio
async def test_warning_is_emitted_once_per_unknown_edge(caplog):
    graph = StateGraph(AgentState())
    graph.add_node("A", noop).add_node("B", noop)
    graph.set_entry_point("A")
    graph.add_conditional_edges("A", lambda state: "B")
    graph.add_conditional_edges("B", lambda state: END)

    with caplog.at_level(logging.WARNING, logger="tenxgraph.graph"):
        async with graph.compile(checkpointer=InMemoryCheckpointer()) as compiled:
            assert not caplog.records
            exported = compiled.generate_graph()
    assert exported["conditional_edges"] == [
        {"source": "A", "targets_known": False},
        {"source": "B", "targets_known": False},
    ]
    assert caplog.messages == [
        f"Conditional edge from '{source}' has no known targets; "
        "pass path_map to show it in the graph view."
        for source in ("A", "B")
    ]
