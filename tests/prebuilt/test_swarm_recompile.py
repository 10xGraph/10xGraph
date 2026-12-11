"""A second compile() of a SwarmAgent builds the same graph as the first."""

from tenxgraph.core.graph import Agent, ToolNode
from tenxgraph.prebuilt.agent import SwarmAgent
from tenxgraph.prebuilt.agent.swarm import SwarmMemberConfig


def _lookup(q: str) -> str:
    """Look something up."""
    return q


def test_second_compile_adds_no_tool_node():
    swarm = SwarmAgent(
        members={
            "A": SwarmMemberConfig(agent=Agent(model="gpt-4o-mini", provider="openai")),
            "B": SwarmMemberConfig(
                agent=Agent(model="gpt-4o-mini", provider="openai", tool_node=ToolNode([_lookup]))
            ),
        },
        entry="A",
    )
    swarm.compile()
    first = set(swarm._graph.nodes)
    swarm.compile()
    assert set(swarm._graph.nodes) == first
    assert "A_TOOL" not in first
    assert "B_TOOL" in first
