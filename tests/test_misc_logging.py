"""Log lines in realtime, prebuilt, adapters, state, skills and authz."""

import logging

from tenxgraph.core.authz import Identity
from tenxgraph.core.realtime import live_agent, queue
from tenxgraph.core.realtime.providers import gemini_live
from tenxgraph.core.state.agent_state import AgentState
from tenxgraph.core.state.message import Message
from tenxgraph.prebuilt.agent.react import _should_use_tools
from tenxgraph.utils.converter import convert_messages


def test_realtime_modules_share_one_logger_name():
    for module in (live_agent, queue, gemini_live):
        assert module.logger.name == "tenxgraph.realtime"


def test_react_route_logged_at_debug_only(caplog):
    state = AgentState(context=[Message.text_message("hi", role="user")])
    with caplog.at_level(logging.INFO, logger="tenxgraph.prebuilt.react"):
        assert _should_use_tools(state) == "__end__"
    assert not caplog.records
    with caplog.at_level(logging.DEBUG, logger="tenxgraph.prebuilt.react"):
        _should_use_tools(state)
    assert any("ReAct route" in r.getMessage() for r in caplog.records)


def test_authz_denial_is_debug_and_names_the_permission(caplog):
    identity = Identity(user_id="u1", permissions=frozenset({"threads:read"}))
    with caplog.at_level(logging.DEBUG, logger="tenxgraph.authz"):
        assert identity.can("threads:read")
        assert not identity.can("graph:invoke")
    messages = [r.getMessage() for r in caplog.records]
    assert messages == ["Permission graph:invoke denied for user u1"]
    assert caplog.records[0].levelno == logging.DEBUG


def test_conversion_logs_counts_not_content_at_info(caplog):
    state = AgentState(context=[Message.text_message("secret text", role="user")])
    with caplog.at_level(logging.INFO, logger="tenxgraph.utils"):
        convert_messages([{"role": "system", "content": "s"}], state)
    assert not caplog.records
    with caplog.at_level(logging.DEBUG, logger="tenxgraph.utils"):
        convert_messages([{"role": "system", "content": "s"}], state)
    text = " ".join(r.getMessage() for r in caplog.records)
    assert "Number of Converted messages: 2" in text
    assert "secret text" not in text
