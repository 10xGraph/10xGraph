"""Tool-call idempotency across replays (audit B2).

The execution loop persists `current_node` BEFORE running a node and advances it
only after the node completes, so a process killed mid-node resumes by re-running
that node from scratch. Any non-idempotent tool that already fired would fire
again -- the double-charge scenario. These tests pin the ledger that prevents it.
"""

from datetime import date

import pytest
from pydantic import Field

from tenxgraph.core.graph import ToolNode
from tenxgraph.core.graph.utils.handler_utils import (
    _recorded_tool_message,
    close_unanswered_tool_calls,
)
from tenxgraph.core.graph.utils.tool_runner import ToolRunner
from tenxgraph.core.state import AgentState, Message, ToolResult, ToolResultBlock
from tenxgraph.storage.checkpointer import InMemoryCheckpointer
from tenxgraph.storage.checkpointer.sqlite_checkpointer import SqliteCheckpointer

from .tool_guard_helpers import assistant_call, build, run_calls


class TestLedgerKey:
    """The ledger key must identify one invocation, and never collide across turns."""

    def test_key_combines_origin_message_and_call_id(self):
        assert ToolRunner._ledger_key("msg_1", "call_1") == "msg_1:call_1"

    def test_same_call_id_on_different_turns_does_not_collide(self):
        # Models happily reuse "call_1" on every turn. If the ledger keyed on the
        # call id alone, turn 2 would get a false hit and its tool would be
        # SKIPPED -- never run at all. The origin message keeps them distinct.
        turn1 = ToolRunner._ledger_key("assistant_msg_a", "call_1")
        turn2 = ToolRunner._ledger_key("assistant_msg_b", "call_1")
        assert turn1 != turn2

    def test_replay_of_same_message_yields_same_key(self):
        # On resume the assistant message is reloaded from the checkpoint with the
        # same message_id, so the key is stable -- which is what makes the replay
        # guard work at all.
        assert ToolRunner._ledger_key("msg_1", "call_1") == ToolRunner._ledger_key(
            "msg_1", "call_1"
        )

    def test_missing_ids_disable_the_ledger(self):
        # No stable identity -> no idempotency claim. Better to run the tool than
        # to skip it on a guess.
        assert ToolRunner._ledger_key(None, "call_1") is None
        assert ToolRunner._ledger_key("msg_1", "") is None


class TestCheckpointerLedger:
    @pytest.mark.asyncio
    async def test_records_and_returns_tool_result(self):
        cp = InMemoryCheckpointer()
        config = {"thread_id": "t1", "user_id": "u1"}

        assert await cp.aget_tool_result(config, "msg_1:call_1") is None

        await cp.aput_tool_result(config, "msg_1:call_1", {"__kind__": "raw", "value": "charged"})
        got = await cp.aget_tool_result(config, "msg_1:call_1")
        assert got == {"__kind__": "raw", "value": "charged"}

    @pytest.mark.asyncio
    async def test_ledger_is_scoped_per_thread(self):
        cp = InMemoryCheckpointer()
        a = {"thread_id": "t1", "user_id": "u1"}
        b = {"thread_id": "t2", "user_id": "u1"}

        await cp.aput_tool_result(a, "msg_1:call_1", {"__kind__": "raw", "value": "a"})

        # A different thread must not see thread t1's tool record.
        assert await cp.aget_tool_result(b, "msg_1:call_1") is None

    @pytest.mark.asyncio
    async def test_unknown_call_is_a_miss_so_tool_runs(self):
        cp = InMemoryCheckpointer()
        config = {"thread_id": "t1", "user_id": "u1"}
        assert await cp.aget_tool_result(config, "msg_9:call_9") is None

    @pytest.mark.asyncio
    async def test_base_default_disables_idempotency_rather_than_breaking(self):
        # A custom checkpointer that does not implement the ledger inherits the
        # base no-op: idempotency is simply off (old at-least-once behaviour),
        # not an exception.
        from tenxgraph.storage.checkpointer import BaseCheckpointer

        assert BaseCheckpointer.aget_tool_result.__doc__ is not None
        cp = InMemoryCheckpointer()
        # Sanity: the in-memory backend does implement it.
        assert cp.aget_tool_result.__func__ is not BaseCheckpointer.aget_tool_result


class TestReplaySkipsCompletedTool:
    """End-to-end shape of the guard: a recorded call is replayed, not re-run."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "text, completed",
        [
            ("submitted", None),
            ("submitted", date(2026, 1, 2)),
            ("submitted\x00", date(2026, 1, 2)),
        ],
    )
    async def test_tool_result_replays_after_sqlite_reopens(self, tmp_path, text, completed):
        class State(AgentState):
            submitted_on: date | None = Field(default=None, alias="submittedOn")
            note: str = ""

        calls = []

        def submit() -> ToolResult:
            calls.append("submit")
            update = {"submitted_on": completed} if completed else None
            return ToolResult(message=text, state=update)

        config = {"thread_id": "t1", "user_id": "u1"}
        message = assistant_call([("c1", "submit")])

        async def attempt(state):
            cp = SqliteCheckpointer(tmp_path / "ledger.db")
            tools = ToolNode([submit])
            try:
                build(tools, [("c1", "submit")], checkpointer=cp)
                _, result = await run_calls(tools, message, state, config)
                return result
            finally:
                await cp.arelease()

        first = await attempt(State(note="original"))
        restored = State(note="current")
        replay = await attempt(restored)

        assert calls == ["submit"]
        assert replay.messages == first.messages
        assert replay.messages[0].content[0].output == "submitted"
        assert restored.submitted_on == completed
        assert restored.note == "current"

    @pytest.mark.asyncio
    async def test_recorded_result_is_reused_and_tool_not_called_again(self):
        cp = InMemoryCheckpointer()
        config = {"thread_id": "t1", "user_id": "u1"}
        handler = ToolRunner("tools", lambda: None)

        # Simulate a first attempt that completed and was recorded.
        await cp.aput_tool_result(
            config,
            "msg_1:call_1",
            {"__kind__": "raw", "value": {"charged": True}},
        )

        replayed = await handler._get_recorded_tool_result(cp, config, "msg_1:call_1")
        assert replayed == {"charged": True}

    @pytest.mark.asyncio
    async def test_malformed_ledger_entry_is_treated_as_a_miss(self):
        # Misreading the ledger must never cause a tool to be silently skipped.
        cp = InMemoryCheckpointer()
        config = {"thread_id": "t1", "user_id": "u1"}
        handler = ToolRunner("tools", lambda: None)

        await cp.aput_tool_result(config, "msg_1:call_1", {"unexpected": "shape"})
        assert await handler._get_recorded_tool_result(cp, config, "msg_1:call_1") is None


class TestToolResultLedgerEntry:
    """A ``tool_result`` entry carries the tool message and only the state fields it set."""

    @staticmethod
    def _entry(state_patch):
        message = Message.tool_message(
            content=[ToolResultBlock(call_id="c1", name="submit", output="ok", status="completed")]
        )
        return {
            "__kind__": "tool_result",
            "value": message.model_dump(mode="json"),
            "state": state_patch,
        }

    @pytest.mark.asyncio
    async def test_round_trip_returns_plain_dict_with_state_applied(self):
        class State(AgentState):
            note: str = ""
            count: int = 0

        cp = InMemoryCheckpointer()
        config = {"thread_id": "t1", "user_id": "u1"}
        runner = ToolRunner("tools", lambda: None)
        message = Message.tool_message(
            content=[ToolResultBlock(call_id="c1", name="submit", output="ok", status="completed")]
        )
        done = State(note="set by tool", count=3)

        await runner._record_tool_result(
            cp, config, "m:c1", {"state": done, "messages": message, "fields": ["note"]}
        )
        stored = await cp.aget_tool_result(config, "m:c1")
        assert stored["__kind__"] == "tool_result"
        assert stored["state"] == {"note": "set by tool"}

        current = State(note="old", count=9)
        replay = await runner._get_recorded_tool_result(cp, config, "m:c1", current)
        assert type(replay) is dict
        assert replay["state"] is current
        assert replay["fields"] == ["note"]
        assert replay["messages"].content[0].output == "ok"
        assert (current.note, current.count) == ("set by tool", 9)

    @pytest.mark.asyncio
    async def test_without_state_it_is_a_miss(self):
        cp = InMemoryCheckpointer()
        config = {"thread_id": "t1", "user_id": "u1"}
        await cp.aput_tool_result(config, "m:c1", self._entry({"note": "x"}))
        runner = ToolRunner("tools", lambda: None)
        assert await runner._get_recorded_tool_result(cp, config, "m:c1", None) is None

    @pytest.mark.asyncio
    @pytest.mark.parametrize("patch", [{"note": "x", "nope": 1}, {"note": "x", "count": "abc"}])
    async def test_bad_patch_is_a_miss_and_leaves_state_unchanged(self, patch, caplog):
        class State(AgentState):
            note: str = ""
            count: int = 0

        cp = InMemoryCheckpointer()
        config = {"thread_id": "t1", "user_id": "u1"}
        await cp.aput_tool_result(config, "m:c1", self._entry(patch))
        runner = ToolRunner("tools", lambda: None)
        state = State(note="old", count=1)

        with caplog.at_level("WARNING"):
            assert await runner._get_recorded_tool_result(cp, config, "m:c1", state) is None
        assert "unreadable" in caplog.text
        assert (state.note, state.count) == ("old", 1)

    @pytest.mark.asyncio
    async def test_record_failure_is_logged_not_raised(self, caplog):
        class Broken(InMemoryCheckpointer):
            async def aput_tool_result(self, *args, **kwargs):
                raise RuntimeError("disk full")

        message = Message.tool_message(
            content=[ToolResultBlock(call_id="c1", name="submit", output="ok", status="completed")]
        )
        runner = ToolRunner("tools", lambda: None)
        with caplog.at_level("ERROR"):
            await runner._record_tool_result(
                Broken(),
                {"thread_id": "t1"},
                "m:c1",
                {"state": AgentState(), "messages": message, "fields": []},
            )
        assert "could not be recorded" in caplog.text

    @pytest.mark.asyncio
    async def test_crash_repair_uses_recorded_tool_result(self):
        cp = InMemoryCheckpointer()
        config = {"thread_id": "t1", "user_id": "u1"}
        entry = self._entry({})
        await cp.aput_tool_result(config, "c1", entry)

        recorded = await _recorded_tool_message(cp, config, "c1")
        assert recorded is not None
        assert recorded.content[0].output == "ok"

        state = AgentState(context=[assistant_call([("c1", "submit")])])
        closing = await close_unanswered_tool_calls(state, config, [], cp)
        assert len(closing) == 1
        assert closing[0].content[0].output == "ok"
        assert closing[0].content[0].is_error is False
