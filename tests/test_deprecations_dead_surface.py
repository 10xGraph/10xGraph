import warnings

import pytest

from tenxgraph.core.graph.agent import Agent
from tenxgraph.core.graph.base_agent import BaseAgent
from tenxgraph.core.realtime import AgentChangedEvent
from tenxgraph.utils.callbacks import CallbackManager, InvocationType


class _Sub(BaseAgent):
    async def execute(self, state, config, *, request_blocks=None):
        return None

    async def _call_llm(self, messages, tools=None, **kwargs):
        return None


def test_base_agent_warns_on_ignored_params():
    with pytest.warns(DeprecationWarning, match="trim_context"):
        _Sub(model="m", trim_context=True)
    with pytest.warns(DeprecationWarning, match="tools_tags"):
        _Sub(model="m", tools_tags={"a"})


def test_base_agent_no_warning_for_used_params():
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        _Sub(model="m", system_prompt=[], tool_node=None, temperature=0.1)


def test_agent_normal_params_do_not_warn():
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        Agent(
            model="gpt-4o",
            provider="openai",
            base_url="http://localhost:1/v1",
            extra_messages=[],
            trim_context=True,
            tools_tags={"x"},
        )


def test_agent_changed_event_warns():
    with pytest.warns(DeprecationWarning, match="AgentChangedEvent"):
        ev = AgentChangedEvent(author="a")
    assert ev.type == "agent_changed"


@pytest.mark.parametrize(
    "name", ["register_before_invoke", "register_after_invoke", "register_on_error"]
)
def test_input_validation_registration_warns(name):
    mgr = CallbackManager()
    with pytest.warns(DeprecationWarning, match="INPUT_VALIDATION"):
        getattr(mgr, name)(InvocationType.INPUT_VALIDATION, lambda *a, **k: None)
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        getattr(mgr, name)(InvocationType.AI, lambda *a, **k: None)
