"""Each started streaming run must publish one terminal event on close."""

import pytest

from tenxgraph.core.graph import StateGraph
from tenxgraph.core.state import AgentState, Message
from tenxgraph.storage.checkpointer import InMemoryCheckpointer
from tenxgraph.utils import END, ResponseGranularity

from tests.graph.tool_guard_helpers import RecordingPublisher
from .test_otel_publisher_graph import _tracer
from tenxgraph.runtime.publisher.otel_publisher import OtelPublisher


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("point", "expected"),
    [
        ("input", "run.stopped"),
        ("invoking_graph", "run.stopped"),
        ("last_node", "run.completed"),
        ("completed", "run.completed"),
        ("pause", "run.interrupted"),
        ("drain", "run.completed"),
        ("never", None),
    ],
)
async def test_closed_stream_ends_run(point, expected):
    tracer, exporter = _tracer()
    otel = OtelPublisher(tracer=tracer)
    recorder = RecordingPublisher()

    async def work(state: AgentState):
        return Message.text_message("done", role="assistant")

    graph = StateGraph(publisher=[recorder, otel])
    graph.add_node("WORK", work)
    graph.add_edge("WORK", END)
    graph.set_entry_point("WORK")
    app = graph.compile(
        checkpointer=InMemoryCheckpointer(),
        interrupt_after=["WORK"] if point == "pause" else None,
    )
    config = {"thread_id": "stream-close", "user_id": "test"}
    stream = app.astream(
        {"messages": [Message.text_message("go", role="user")]},
        config,
        response_granularity=ResponseGranularity.FULL,
    )
    reached = point in {"drain", "never"}
    try:
        if point != "never":
            async for chunk in stream:
                data = chunk.data if isinstance(chunk.data, dict) else {}
                if (
                    point == "input"
                    or (point == "invoking_graph" and data.get("status") == point)
                    or (
                        point == "last_node"
                        and data.get("status") == "node_invoked"
                        and data.get("node") == END
                    )
                    or (point == "completed" and data.get("status") == "graph_invoked")
                    or (point == "pause" and data.get("pause") == "after")
                ):
                    reached = True
                    break
        await stream.aclose()
        # Assert before app.aclose(), which itself ends outstanding spans.
        finished = [s for s in exporter.get_finished_spans() if s.name == "invoke_agent 10xgraph"]
        registry_empty = not otel._registry._graph
    finally:
        await stream.aclose()
        await app.aclose()

    assert reached, f"did not reach {point}"
    names = [e.metadata.get("event_name") for e in recorder.events]
    terminal = [
        n for n in names if n in {"run.completed", "run.stopped", "run.failed", "run.interrupted"}
    ]
    assert names.count("run.started") == (0 if expected is None else 1)
    assert terminal == ([] if expected is None else [expected])
    assert len(finished) == (0 if expected is None else 1)
    assert registry_empty
