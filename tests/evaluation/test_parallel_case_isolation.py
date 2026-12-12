"""Parallel evaluation gives each case its own trajectory, tool calls and node visits."""

from __future__ import annotations

import asyncio

import pytest

from tenxgraph.core.graph import StateGraph, ToolNode
from tenxgraph.core.state import AgentState, Message
from tenxgraph.qa.evaluation import AgentEvaluator, EvalCase, EvalConfig, EvalSet
from tenxgraph.qa.evaluation.collectors import make_trajectory_callback
from tenxgraph.qa.evaluation.collectors.trajectory_collector import TrajectoryCollector
from tenxgraph.utils.constants import END


TOOLS = ["tool_a", "tool_b", "tool_c", "tool_d"]


def _tool(name: str):
    async def call() -> str:
        await asyncio.sleep(0.05)
        return name

    call.__name__ = name
    call.__doc__ = "Returns its own name."
    return call


async def _agent(state: AgentState) -> Message:
    if not any(message.role == "tool" for message in state.context):
        wanted = next(message for message in state.context if message.role == "user").text().strip()
        await asyncio.sleep(0.01)
        return Message(
            role="assistant",
            content=[],
            tools_calls=[
                {
                    "id": f"call_{wanted}",
                    "type": "function",
                    "function": {"name": wanted, "arguments": "{}"},
                }
            ],
        )
    return Message.text_message("done", "assistant")


def _route(state: AgentState):
    last = state.context[-1]
    return "tools" if last.role == "assistant" and last.tools_calls else END


def _graph(collector: TrajectoryCollector):
    _, manager = make_trajectory_callback(collector)
    builder = StateGraph()
    builder.add_node("agent", _agent)
    builder.add_node("tools", ToolNode([_tool(name) for name in TOOLS]))
    builder.set_entry_point("agent")
    builder.add_conditional_edges("agent", _route, {"tools": "tools", END: END})
    builder.add_edge("tools", "agent")
    return builder.compile(callback_manager=manager)


def _eval_set() -> EvalSet:
    return EvalSet(
        eval_set_id="tool_isolation",
        eval_cases=[EvalCase.single_turn(name, name, "done") for name in TOOLS],
    )


@pytest.mark.asyncio
async def test_parallel_cases_each_keep_their_own_tool_calls():
    collector = TrajectoryCollector()
    evaluator = AgentEvaluator(
        _graph(collector),
        collector,
        EvalConfig(parallel=True, max_concurrency=4, reporter={"enabled": False}),
    )

    report = await evaluator.evaluate(_eval_set())

    seen = {
        result.eval_id: [call.name for call in result.actual_tool_calls]
        for result in report.results
    }
    assert seen == {name: [name] for name in TOOLS}


@pytest.mark.asyncio
async def test_parallel_cases_each_keep_their_own_trajectory():
    collector = TrajectoryCollector()
    evaluator = AgentEvaluator(
        _graph(collector),
        collector,
        EvalConfig(parallel=True, max_concurrency=2, reporter={"enabled": False}),
    )

    report = await evaluator.evaluate(_eval_set())

    for result in report.results:
        visited = [step.name for step in result.actual_trajectory]
        assert result.eval_id in visited
        assert [node for node in visited if node != "agent"] == [result.eval_id]
