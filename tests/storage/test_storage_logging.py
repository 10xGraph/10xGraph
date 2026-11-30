"""Log levels of the storage and publisher code: setup at INFO, per-operation at DEBUG."""

from __future__ import annotations

import logging

import pytest

from tenxgraph.core.state import AgentState
from tenxgraph.runtime.publisher._buffered import BufferedPublisher
from tenxgraph.runtime.publisher.events import Event, EventModel, EventType
from tenxgraph.storage.checkpointer import InMemoryCheckpointer
from tenxgraph.storage.checkpointer.sqlite_checkpointer import SqliteCheckpointer


class _State(AgentState):
    counter: int = 0


class _Pub(BufferedPublisher):
    async def publish_batch(self, events):
        return None

    async def publish(self, event):
        await self.publish_batch([event])

    async def close(self):
        await self.stop_buffer()
        self._is_closed = True

    def sync_close(self):
        pass


def _event() -> EventModel:
    return EventModel(
        event=Event.NODE_EXECUTION, event_type=EventType.END, node_name="n", data={"secret": "x"}
    )


@pytest.mark.asyncio
async def test_in_memory_setup_is_info_and_operations_are_debug(caplog):
    cp = InMemoryCheckpointer()
    cfg = {"thread_id": "t1", "user_id": "u1"}
    with caplog.at_level(logging.INFO, logger="tenxgraph.checkpointer"):
        await cp.asetup()
        await cp.aput_state(cfg, _State(counter=1))
        await cp.aget_state(cfg)
    assert [r.getMessage() for r in caplog.records if r.levelno == logging.INFO] == [
        "InMemoryCheckpointer ready: state is in process memory, lost on restart"
    ]
    caplog.clear()
    with caplog.at_level(logging.DEBUG, logger="tenxgraph.checkpointer"):
        await cp.aput_state(cfg, _State(counter=2))
        await cp.aget_state(cfg)
    texts = [r.getMessage() for r in caplog.records if r.levelno == logging.DEBUG]
    assert any(t.startswith("Stored state") for t in texts)
    assert any(t.startswith("Retrieved state") for t in texts)


@pytest.mark.asyncio
async def test_sqlite_logs_setup_at_info_and_load_save_at_debug(caplog, tmp_path):
    path = str(tmp_path / "cp.db")
    cp = SqliteCheckpointer(path)
    cp.bind_state_type(_State)
    cfg = {"thread_id": "t1"}
    with caplog.at_level(logging.INFO, logger="tenxgraph.checkpointer.sqlite"):
        await cp.asetup()
        await cp.aput_state(cfg, _State(counter=1))
        await cp.aget_state(cfg)
    infos = [r.getMessage() for r in caplog.records if r.levelno >= logging.INFO]
    assert infos == [f"SqliteCheckpointer ready: path={path}"]
    caplog.clear()
    with caplog.at_level(logging.DEBUG, logger="tenxgraph.checkpointer.sqlite"):
        await cp.aput_state(cfg, _State(counter=2))
        await cp.aget_state(cfg)
        await cp.aget_state({"thread_id": "new"})
    texts = [r.getMessage() for r in caplog.records]
    assert any("Stored state" in t and " ms" in t for t in texts)
    assert any("State loaded" in t for t in texts)
    assert any("not found (new thread)" in t for t in texts)
    assert {r.levelno for r in caplog.records} == {logging.DEBUG}
    await cp.arelease()


@pytest.mark.asyncio
async def test_publisher_setup_is_info_and_batches_are_debug_without_content(caplog):
    with caplog.at_level(logging.INFO, logger="tenxgraph.publisher"):
        pub = _Pub({"queue_size": 8, "batch_size": 4, "flush_interval_ms": 5})
    assert [r.getMessage() for r in caplog.records] == [
        "_Pub ready: queue_size=8 batch_size=4 flush_interval_ms=5"
    ]
    caplog.clear()
    with caplog.at_level(logging.DEBUG, logger="tenxgraph.publisher"):
        for _ in range(3):
            pub.enqueue(_event())
        await pub.flush()
    assert [r.levelno for r in caplog.records] == [logging.DEBUG]
    assert "sent 3 events" in caplog.records[0].getMessage()
    assert "secret" not in caplog.text
    await pub.close()
