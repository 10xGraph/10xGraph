"""``model_registry`` reaches the inner Agents of the prebuilt agents; graph info lists names."""

from __future__ import annotations

import inspect
import json
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from pydantic import BaseModel

from tenxgraph.core.exceptions import ModelNotFoundError
from tenxgraph.core.graph import StateGraph
from tenxgraph.core.graph.agent import Agent
from tenxgraph.core.state import AgentState, Message
from tenxgraph.prebuilt.agent import (
    PlanActReflectAgent,
    RAGAgent,
    ReactAgent,
    StructuredOutputAgent,
    SupervisorTeamAgent,
    SwarmAgent,
)
from tenxgraph.prebuilt.agent.supervisor_team import WorkerConfig
from tenxgraph.prebuilt.agent.swarm import SwarmMemberConfig
from tenxgraph.storage.checkpointer import InMemoryCheckpointer
from tenxgraph.utils.constants import END


pytestmark = pytest.mark.asyncio

EXEC = "tenxgraph.core.graph.agent_internal.execution"

REGISTRY = {
    "openai": {"model": "gpt-5-mini", "api_key": "sk-secret-openai"},
    "vllm": {
        "provider": "openai",
        "model": "deepseek-r1",
        "base_url": "http://gpu1.internal:8000/v1",
        "api_key": "vllm-secret",
    },
}
SECRETS = ("sk-secret-openai", "vllm-secret", "gpt-5-mini", "deepseek-r1", "gpu1.internal")


class Out(BaseModel):
    answer: str


@pytest.fixture(autouse=True)
def dummy_clients():
    with patch.object(Agent, "_create_client", lambda self, *a, **k: MagicMock()):
        yield


def _agents(compiled) -> dict[str, Agent]:
    """Agent of every node of a compiled graph (unwrapping prebuilt node wrappers)."""
    found = {}
    for name, node in compiled._state_graph.nodes.items():
        agent = getattr(node.func, "agent", node.func)
        if isinstance(agent, Agent):
            found[name] = agent
    return found


def _info_models(compiled) -> dict[str, Any]:
    info = compiled.generate_graph()["info"]
    # No key, URL or model string may appear anywhere in the graph description.
    dumped = json.dumps(compiled.generate_graph())
    for secret in SECRETS:
        assert secret not in dumped
    return info["models"]


EXPECTED = {"default": "openai", "names": ["openai", "vllm"], "config_key": "model"}


class TestGraphInfo:
    def test_no_registry_is_empty(self):
        compiled = ReactAgent(model="gpt-5-mini").compile()
        assert _info_models(compiled) == {}

    def test_plain_agent_node_listed(self):
        graph = StateGraph()
        graph.add_node("MAIN", Agent(model="openai", model_registry=REGISTRY))
        graph.add_node("OTHER", Agent(model="gpt-5-mini"))
        graph.add_node("fn", lambda state: [])
        graph.set_entry_point("MAIN")
        graph.add_edge("MAIN", "OTHER")
        graph.add_edge("OTHER", "fn")
        graph.add_edge("fn", END)
        compiled = graph.compile()
        assert _info_models(compiled) == {"MAIN": EXPECTED}

    def test_custom_config_key(self):
        compiled = ReactAgent(
            model="vllm", model_registry=REGISTRY, model_config_key="llm"
        ).compile()
        assert _info_models(compiled) == {
            "MAIN": {"default": "vllm", "names": ["openai", "vllm"], "config_key": "llm"}
        }

    def test_react(self):
        compiled = ReactAgent(model="openai", model_registry=REGISTRY).compile()
        assert _info_models(compiled) == {"MAIN": EXPECTED}

    def test_plan_act_reflect(self):
        compiled = PlanActReflectAgent(model="openai", model_registry=REGISTRY).compile()
        assert _info_models(compiled) == {"PLAN": EXPECTED, "REFLECT": EXPECTED}

    def test_structured_output(self):
        compiled = StructuredOutputAgent(
            model="openai", output_schema=Out, model_registry=REGISTRY
        ).compile()
        assert _info_models(compiled) == {"GENERATE": EXPECTED}

    def test_structured_output_repair_agent(self):
        compiled = StructuredOutputAgent(
            model="openai",
            output_schema=Out,
            repair_system_prompt=[{"role": "system", "content": "fix"}],
            model_registry=REGISTRY,
        ).compile()
        assert _info_models(compiled) == {"GENERATE": EXPECTED, "REPAIR": EXPECTED}

    def test_supervisor_team(self):
        worker = Agent(model="gpt-5-mini")
        compiled = SupervisorTeamAgent(
            supervisor_model="openai",
            workers={"w": WorkerConfig(description="d", agent=worker)},
            model_registry=REGISTRY,
        ).compile()
        assert _info_models(compiled) == {"SUPERVISOR": EXPECTED, "RESPOND": EXPECTED}

    def test_supervisor_worker_registry_listed(self):
        worker = Agent(model="openai", model_registry=REGISTRY)
        compiled = SupervisorTeamAgent(
            supervisor_model="gpt-5-mini",
            workers={"W": WorkerConfig(description="d", agent=worker)},
        ).compile()
        assert _info_models(compiled) == {"W": EXPECTED}

    def test_rag_synthesize_listed(self):
        compiled = RAGAgent(
            store=MagicMock(), agent=Agent(model="openai", model_registry=REGISTRY)
        ).compile()
        assert _info_models(compiled) == {"SYNTHESIZE": EXPECTED}

    def test_swarm_member_listed(self):
        compiled = SwarmAgent(
            members={
                "A": SwarmMemberConfig(
                    agent=Agent(model="openai", model_registry=REGISTRY), can_handoff_to=["B"]
                ),
                "B": SwarmMemberConfig(agent=Agent(model="gpt-5-mini")),
            },
            entry="A",
        ).compile()
        assert _info_models(compiled) == {"A": EXPECTED}


class TestPrebuiltPassthrough:
    def test_react(self):
        agent = ReactAgent(model="openai", model_registry=REGISTRY, model_config_key="m")
        inner = agent._agent
        assert list(inner._model_entries) == ["openai", "vllm"]
        assert (inner.default_model_name, inner.model_config_key) == ("openai", "m")

    def test_plan_act_reflect_both_agents(self):
        compiled = PlanActReflectAgent(model="openai", model_registry=REGISTRY).compile()
        agents = _agents(compiled)
        assert set(agents) == {"PLAN", "REFLECT"}
        for inner in agents.values():
            assert list(inner._model_entries) == ["openai", "vllm"]

    def test_plan_reflect_model_overrides_are_names(self):
        compiled = PlanActReflectAgent(
            model="openai", plan_model="vllm", model_registry=REGISTRY
        ).compile()
        agents = _agents(compiled)
        assert agents["PLAN"].default_model_name == "vllm"
        assert agents["REFLECT"].default_model_name == "openai"

    def test_structured_output_all_agents(self):
        compiled = StructuredOutputAgent(
            model="openai", output_schema=Out, model_registry=REGISTRY
        ).compile()
        assert list(_agents(compiled)["GENERATE"]._model_entries) == ["openai", "vllm"]
        helper = StructuredOutputAgent(model="openai", output_schema=Out, model_registry=REGISTRY)
        assert list(helper._build_format_agent()._model_entries) == ["openai", "vllm"]
        assert list(helper._build_repair_agent()._model_entries) == ["openai", "vllm"]

    def test_structured_output_google_entry_with_tools_uses_format_step(self):
        registry = {
            "openai": {"model": "gpt-5-mini", "api_key": "sk-x"},
            "gemini": {"provider": "google", "model": "gemini-2.5-flash", "api_key": "g-x"},
        }

        def tool(city: str) -> str:
            """Weather."""
            return city

        compiled = StructuredOutputAgent(
            model="openai", output_schema=Out, tools=[tool], model_registry=registry
        ).compile()
        nodes = compiled._state_graph.nodes
        assert "FORMAT" in nodes
        assert _agents(compiled)["GENERATE"].output_schema is None
        assert nodes["FORMAT"].func.agent.output_schema is Out

    def test_structured_output_no_google_entry_keeps_single_node(self):
        registry = {
            "openai": {"model": "gpt-5-mini", "api_key": "sk-x"},
            "claude": {"provider": "anthropic", "model": "claude-sonnet-4-5", "api_key": "a-x"},
        }

        def tool(city: str) -> str:
            """Weather."""
            return city

        compiled = StructuredOutputAgent(
            model="openai", output_schema=Out, tools=[tool], model_registry=registry
        ).compile()
        assert "FORMAT" not in compiled._state_graph.nodes
        assert _agents(compiled)["GENERATE"].output_schema is Out

    def test_supervisor_team_both_agents(self):
        team = SupervisorTeamAgent(
            supervisor_model="openai",
            workers={"w": WorkerConfig(description="d", agent=Agent(model="gpt-5-mini"))},
            model_registry=REGISTRY,
        )
        for inner in (team._build_supervisor_agent(), team._build_respond_agent()):
            assert list(inner._model_entries) == ["openai", "vllm"]

    async def test_react_config_picks_entry(self):
        seen: list[str] = []

        async def fake_call(self, messages, tools=None, stream=False, **kwargs):
            seen.append(self.model)
            return SimpleNamespace(model=self.model)

        agent = ReactAgent(model="openai", model_registry=REGISTRY, retry_config=None)
        with (
            patch.object(Agent, "_call_llm", fake_call),
            patch(f"{EXEC}.convert_messages", return_value=[{"role": "user", "content": "hi"}]),
            patch("tenxgraph.runtime.publisher.publish.publish_event"),
            patch(f"{EXEC}.ModelResponseConverter"),
        ):
            await agent._agent.execute(AgentState(), {"_node_name": "MAIN", "model": "vllm"})
            await agent._agent.execute(AgentState(), {"_node_name": "MAIN"})
        assert seen == ["deepseek-r1", "gpt-5-mini"]


class TestUnknownModelBeforeRun:
    """An unknown model name fails before the graph starts, as ModelNotFoundError."""

    def _compiled(self, registry: bool = True):
        graph = StateGraph()
        graph.add_node("MAIN", Agent(model="openai", model_registry=REGISTRY if registry else None))
        graph.set_entry_point("MAIN")
        graph.add_edge("MAIN", END)
        checkpointer = InMemoryCheckpointer()
        return graph.compile(checkpointer=checkpointer), checkpointer

    @staticmethod
    def _input() -> dict[str, Any]:
        return {"messages": [Message.text_message("hi")]}

    async def test_ainvoke_unknown_name(self):
        compiled, checkpointer = self._compiled()
        config = {"thread_id": "t1", "model": "gpt-4o"}
        with pytest.raises(ModelNotFoundError):
            await compiled.ainvoke(self._input(), config)
        assert await checkpointer.aget_state({"thread_id": "t1"}) is None

    async def test_astream_unknown_name(self):
        compiled, checkpointer = self._compiled()
        config = {"thread_id": "t2", "model": "gpt-4o"}
        with pytest.raises(ModelNotFoundError):
            async for _ in compiled.astream(self._input(), config):
                pass
        assert await checkpointer.aget_state({"thread_id": "t2"}) is None

    async def test_known_none_and_missing_registry_run(self):
        compiled, _ = self._compiled()
        plain, _ = self._compiled(registry=False)
        converter = MagicMock()
        converter.invoke = AsyncMock(return_value=Message.text_message("ok", role="assistant"))
        with patch.object(Agent, "execute", AsyncMock(return_value=converter)):
            for target, config in (
                (compiled, {"thread_id": "a", "model": "vllm"}),
                (compiled, {"thread_id": "b", "model": None}),
                (plain, {"thread_id": "c", "model": "gpt-4o"}),
            ):
                await target.ainvoke(self._input(), config)


@pytest.mark.parametrize(
    "cls",
    [ReactAgent, PlanActReflectAgent, StructuredOutputAgent, SupervisorTeamAgent],
)
async def test_registry_params_are_explicit_in_signature(cls):
    params = inspect.signature(cls).parameters
    assert "model_registry" in params
    assert "model_config_key" in params
