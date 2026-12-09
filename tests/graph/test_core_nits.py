"""Regression tests for small core fixes (sync_data trim, log text, stream metadata, ...)."""

from __future__ import annotations

import asyncio
import json
import logging
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from tenxgraph.core.authz import CREDENTIAL_KEY, UserCredential
from tenxgraph.core.exceptions import GraphError
from tenxgraph.core.graph import StateGraph
from tenxgraph.core.graph.agent_internal.execution import _make_llm_end_hook
from tenxgraph.core.graph.utils.utils import sync_data
from tenxgraph.core.llm.caller import call_llm
from tenxgraph.core.state import AgentState, Message
from tenxgraph.runtime.adapters.llm.anthropic_converter import AnthropicConverter
from tenxgraph.runtime.adapters.llm.openai_responses_converter import OpenAIResponsesConverter
from tenxgraph.runtime.publisher.events import Event, EventModel, EventType
from tenxgraph.storage.checkpointer import InMemoryCheckpointer
from tenxgraph.utils.background_task_manager import BackgroundTaskManager
from tenxgraph.utils.logging import JsonFormatter, SecretRedactionFilter


@pytest.mark.asyncio
async def test_sync_data_trims_its_own_copy_not_the_callers_state():
    seen = []

    class Trimmer:
        def trim_context(self, state):
            seen.append(state)
            state.context = state.context[-1:]
            return state

    cp = InMemoryCheckpointer()
    state = AgentState(context=[Message.text_message("a"), Message.text_message("b")])
    await sync_data(
        state=state,
        config={"thread_id": "t1"},
        messages=[],
        trim=True,
        checkpointer=cp,
        context_manager=Trimmer(),
        callback_mgr=None,
        task_manager=None,
    )
    assert seen[0] is not state
    assert len(state.context) == 2


def test_json_formatter_uses_masked_exc_text():
    secret = "sk-" + "a" * 40
    try:
        raise RuntimeError(f"bad key {secret}")
    except RuntimeError:
        import sys

        record = logging.LogRecord("x", logging.ERROR, "f", 1, "boom", (), sys.exc_info())
    SecretRedactionFilter().filter(record)
    out = json.loads(JsonFormatter().format(record))
    assert secret not in out["exception"]


def test_llm_error_event_redacts_run_credential():
    ev = EventModel(event=Event.LLM_CALL, event_type=EventType.START)
    config = {CREDENTIAL_KEY: UserCredential("tok-123-secret")}
    with patch("tenxgraph.runtime.publisher.publish.publish_event"):
        _make_llm_end_hook(ev, config=config)(None, RuntimeError("denied for tok-123-secret"))
    assert "tok-123-secret" not in json.dumps(ev.data, default=str)


@pytest.mark.asyncio
async def test_responses_stream_final_message_has_response_metadata():
    response = SimpleNamespace(
        id="resp_1", model="gpt-x", status="completed", output=[], usage=None
    )
    events = [
        SimpleNamespace(type="response.output_text.delta", delta="hi"),
        SimpleNamespace(type="response.completed", response=response),
    ]

    async def gen():
        for e in events:
            yield e

    out = [m async for m in OpenAIResponsesConverter().convert_streaming_response({}, "n", gen())]
    meta = out[-1].metadata
    assert (meta["model"], meta["response_id"], meta["finish_reason"]) == (
        "gpt-x",
        "resp_1",
        "completed",
    )


class _Stream:
    def __init__(self, events):
        self._events = events

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_):
        return False

    def __aiter__(self):
        async def gen():
            for e in self._events:
                yield e

        return gen()


async def _anthropic(events):
    conv = AnthropicConverter()
    return [m async for m in conv.convert_streaming_response({}, "n", _Stream(events))][-1]


@pytest.mark.asyncio
async def test_anthropic_stream_keeps_start_usage_when_delta_has_none():
    start_usage = SimpleNamespace(
        input_tokens=40,
        output_tokens=1,
        cache_read_input_tokens=7,
        cache_creation_input_tokens=3,
    )
    delta_usage = SimpleNamespace(
        input_tokens=None,
        output_tokens=9,
        cache_read_input_tokens=None,
        cache_creation_input_tokens=None,
    )
    final = await _anthropic(
        [
            SimpleNamespace(
                type="message_start",
                message=SimpleNamespace(id="m", model="c", usage=start_usage),
            ),
            SimpleNamespace(
                type="message_delta",
                delta=SimpleNamespace(stop_reason="end_turn", stop_details=None),
                usage=delta_usage,
            ),
        ]
    )
    u = final.usages
    assert (u.prompt_tokens, u.completion_tokens, u.total_tokens) == (40, 9, 49)
    assert (u.cache_read_input_tokens, u.cache_creation_input_tokens) == (7, 3)


@pytest.mark.asyncio
async def test_anthropic_stream_keeps_server_tool_use_and_results():
    def start(index, **block):
        return SimpleNamespace(
            type="content_block_start", index=index, content_block=SimpleNamespace(**block)
        )

    def stop(index):
        return SimpleNamespace(type="content_block_stop", index=index)

    final = await _anthropic(
        [
            start(0, type="server_tool_use", id="srv_1", name="web_search", input={}),
            SimpleNamespace(
                type="content_block_delta",
                index=0,
                delta=SimpleNamespace(type="input_json_delta", partial_json='{"query": "x"}'),
            ),
            stop(0),
            start(1, type="web_search_tool_result", tool_use_id="srv_1", content=[]),
            stop(1),
        ]
    )
    (block,) = final.content
    assert (block.id, block.name, block.args, block.tool_type) == (
        "srv_1",
        "web_search",
        {"query": "x"},
        "server_tool",
    )
    assert not final.tools_calls
    assert final.metadata["server_tool_results"][0]["tool_use_id"] == "srv_1"


@pytest.mark.asyncio
async def test_wait_for_all_timeout_does_not_cancel_tasks():
    manager = BackgroundTaskManager()
    done = []

    async def slow_write():
        await asyncio.sleep(0.2)
        done.append(True)

    manager.create_task(slow_write())
    await manager.wait_for_all(timeout=0.01)
    assert not done
    await manager.wait_for_all()
    assert done == [True]


@pytest.mark.asyncio
async def test_call_llm_closes_the_client_it_creates():
    client = MagicMock()
    client.close = AsyncMock()
    with (
        patch("tenxgraph.core.llm.caller.resolve_provider_and_model", return_value=("openai", "m")),
        patch(
            "tenxgraph.core.graph.agent_internal.providers.create_llm_client",
            return_value=client,
        ),
        patch(
            "tenxgraph.core.llm.caller._call_openai_responses",
            new=AsyncMock(side_effect=RuntimeError("fail")),
        ),
        pytest.raises(RuntimeError),
    ):
        await call_llm("m", "hi")
    client.close.assert_awaited_once()


@pytest.mark.asyncio
async def test_call_llm_keeps_a_callers_http_client_open():
    client = MagicMock()
    client.close = AsyncMock()
    with (
        patch("tenxgraph.core.llm.caller.resolve_provider_and_model", return_value=("openai", "m")),
        patch(
            "tenxgraph.core.graph.agent_internal.providers.create_llm_client",
            return_value=client,
        ),
        patch(
            "tenxgraph.core.llm.caller._call_openai_responses",
            new=AsyncMock(return_value=("", 0, 0, 0)),
        ),
    ):
        await call_llm("m", "hi", http_client=object())
    client.close.assert_not_awaited()


@pytest.mark.asyncio
async def test_command_goto_missing_node_raises_graph_007():
    from tenxgraph.utils import Command

    g = StateGraph()
    g.add_node("a", lambda s: Command(goto="nowhere"))
    g.set_entry_point("a")
    app = g.compile(checkpointer=InMemoryCheckpointer())
    with pytest.raises(GraphError) as exc:
        await app.ainvoke({"messages": [Message.text_message("hi")]}, {"thread_id": "t-goto"})
    assert exc.value.error_code == "GRAPH_007"
