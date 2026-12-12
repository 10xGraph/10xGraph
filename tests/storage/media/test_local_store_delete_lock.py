"""LocalFileMediaStore.delete waits for the lock sidecar updates take."""

import asyncio

import pytest

from tenxgraph.storage.media.storage.local_store import LocalFileMediaStore


@pytest.mark.asyncio
async def test_delete_waits_for_the_metadata_file_lock(tmp_path):
    store = LocalFileMediaStore(str(tmp_path))
    key = await store.store(b"x", "image/png")

    with store._file_lock():  # another worker is updating a sidecar
        task = asyncio.create_task(store.delete(key))
        await asyncio.sleep(0.2)
        assert not task.done()
    assert await asyncio.wait_for(task, 2) is True
    assert not await store.exists(key)


@pytest.mark.asyncio
async def test_delete_on_a_store_that_never_wrote_creates_nothing(tmp_path):
    base = tmp_path / "media"
    assert await LocalFileMediaStore(str(base)).delete("a" * 32) is False
    assert not base.exists()
