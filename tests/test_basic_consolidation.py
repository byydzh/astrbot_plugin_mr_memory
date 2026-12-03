"""Scheduling is independent of indexing. Archived group tasks cannot run."""
import asyncio
import unittest
from unittest.mock import AsyncMock, patch

from tests import test_main as fixtures


class BasicConsolidationTests(unittest.IsolatedAsyncioTestCase):
    mode_settings = {}
    async def asyncSetUp(self):
        await fixtures.MainIntegrationTests.asyncSetUp(self)
    asyncTearDown = fixtures.MainIntegrationTests.asyncTearDown

    async def test_slow_index_does_not_block_consolidation_schedule(self):
        store = await self.plugin.store_for(fixtures.event())
        started, release = asyncio.Event(), asyncio.Event()

        async def index(_store):
            started.set()
            await release.wait()

        async def consolidate(_store):
            self.plugin.stopping = True

        with patch.object(fixtures.plugin_module.asyncio, "sleep", new_callable=AsyncMock), \
                patch.object(self.plugin, "index_pending", side_effect=index), \
                patch.object(self.plugin, "consolidate", side_effect=consolidate) as learn:
            indexing = self.plugin.spawn(self.plugin.maintain(indexing=True))
            try:
                await asyncio.wait_for(started.wait(), 1)
                await asyncio.wait_for(self.plugin.maintain(), 1)
                learn.assert_awaited_once_with(store)
                self.assertFalse(indexing.done())
            finally:
                release.set()
                await indexing
                self.plugin.stopping = False

    async def test_archived_drafts_cannot_restart_group_learning(self):
        fixtures.seed_previous_group(self.plugin)
        store = await self.plugin.store_for(fixtures.event())
        message = store.append_message(self.plugin.message(fixtures.event()))
        store.start_learning_task("background", [message["id"]], pending_ids=[])
        with self.assertRaisesRegex(ValueError, "迁入 Plan D"):
            await self.plugin.learn(store, force=True)
        self.context.get_provider_by_id.assert_not_called()
        self.assertIsNotNone(store.learning_task("background"))


if __name__ == "__main__":
    unittest.main()
