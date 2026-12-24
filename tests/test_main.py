"""AstrBot request preservation and observable event capture, without model calls."""
from __future__ import annotations

import os
import asyncio
import hashlib
import json
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, Mock, patch
import uuid

from astrbot.api.provider import ProviderRequest
from astrbot.api.star import Context
from astrbot.core.agent.tool import FunctionTool
from astrbot.core.message.components import At, Image, Plain
from astrbot.core.message.message_event_result import MessageChain
from astrbot.core.platform.astr_message_event import AstrMessageEvent
from astrbot.core.platform.astrbot_message import AstrBotMessage, Group, MessageMember
from astrbot.core.platform.message_type import MessageType
from astrbot.core.platform.platform_metadata import PlatformMetadata


sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from astrbot_plugin_mr_memory import main as plugin_module
from astrbot_plugin_mr_memory.mr_memory.agent import ReconstructionResult
from tests import seed_legacy_scope


def seed_previous_group(plugin):
    umo = event().unified_msg_origin
    seed_legacy_scope(plugin.scope_dir / (hashlib.sha256(umo.encode()).hexdigest() + ".db"), umo)


def event() -> AstrMessageEvent:
    message = AstrBotMessage()
    message.type = MessageType.GROUP_MESSAGE
    message.message_id = "synthetic-request-1"
    message.session_id = "42"
    message.group = Group(group_id="42")
    message.self_id = "9000"
    message.sender = MessageMember(user_id="1001", nickname="合成发送者")
    message.message = [Plain(text="请问"), At(qq="1002", name="合成成员"), Plain(text="之前说了什么？")]
    message.message_str = "请问 @合成成员 之前说了什么？"
    message.timestamp = 1700000000
    message.raw_message = {"time": 1700000000}
    return AstrMessageEvent(
        message_str=message.message_str, message_obj=message,
        platform_meta=PlatformMetadata(name="aiocqhttp", description="Synthetic integration test", id="synthetic"),
        session_id="42",
    )


class MainIntegrationTests(unittest.IsolatedAsyncioTestCase):
    async def test_qq_official_receipt_keeps_role_context_only_for_successful_send(self):
        current = event()
        current.get_platform_name = Mock(return_value="qq_official")
        current._post_send_one = AsyncMock(return_value={"id": "official-receipt"})
        await self.plugin.capture_group_message(current)
        current._mr_output_context = {"producer": "example_rp", "mode": "roleplay",
                                      "speaker": {"id": "actor-a", "name": "角色甲"},
                                      "utterance_id": "t1", "presentation": "bilingual_text"}
        receipt = await current._post_send_one(MessageChain([Plain(text="角色台词")]))
        store = await self.plugin.store_for(current)
        self.assertEqual(receipt["id"], "official-receipt")
        self.assertEqual(store.recent()[-1]["content"][-1]["speaker"]["id"], "actor-a")
        current._mr_memory_original_post.side_effect = RuntimeError("failed upload")
        with self.assertRaises(RuntimeError):
            await current._post_send_one(MessageChain([Plain(text="未发送台词")]))
        self.assertEqual(len(store.recent()), 2)

    async def asyncSetUp(self):
        self.test_root = Path(os.environ['ASTRBOT_ROOT'])
        self.directory = self.test_root / f"test-main-{uuid.uuid4().hex}"
        self.directory.mkdir(parents=True)
        self.embedder = SimpleNamespace(warmup=AsyncMock(), close=AsyncMock())
        self.context = Mock(spec=Context)
        self.context.registered_web_apis = []
        self.patches = [
            patch.object(plugin_module, "get_astrbot_data_path", return_value=str(self.directory)),
            patch.object(plugin_module, "Embedder", return_value=self.embedder),
        ]
        for item in self.patches:
            item.start()
        self.plugin = plugin_module.MrMemoryPlugin(self.context, {"maintenance_interval_seconds": 600,
            "capture_enabled": True, "embedding_enabled": True, "learning_window_enabled": False,
            **getattr(self, "mode_settings", {"advanced_memory_enabled": True,
                "subconscious_enabled": True, "auto_distillation_enabled": True})})

    async def asyncTearDown(self):
        await self.plugin.terminate()
        for item in reversed(self.patches):
            item.stop()
        directory = self.directory.resolve()
        if directory.parent != self.test_root.resolve():
            raise RuntimeError("test cleanup path is outside the test workspace")
        shutil.rmtree(directory)

    async def test_first_group_reply_uses_network_with_configured_encoder(self):
        current = event()
        self.context.get_provider_by_id.return_value.provider_config = {"modalities": ["text"]}
        current.bot = SimpleNamespace(get_group_member_list=AsyncMock(return_value=[]))
        self.embedder.model_id = "three-dimensional-fixture"
        self.embedder.dimensions = 3
        self.embedder.query = AsyncMock(return_value=[1., 0., 0.])
        self.embedder.texts = AsyncMock(side_effect=lambda inputs: [[1., 0., 0.] for _ in inputs])
        await self.plugin.capture_group_message(current)
        store = await self.plugin.store_for(current)
        self.assertTrue(store.network_enabled)
        await self.plugin.index_pending(store)

        async def model_turn(messages, purpose, menu, turn, **kw):
            self.assertEqual(menu.tools[0].name, "explore_memory")
            self.assertIn("E|message:", messages[0]["content"])
            return SimpleNamespace(completion_text="已读到本群原话。", usage={})

        with patch.object(plugin_module.ModelSession, "_model_turn", side_effect=model_turn):
            request = ProviderRequest(prompt="刚才群里说了什么？")
            await self.plugin.inject_subconscious_memory(current, request)
        self.assertTrue(any("已读到本群原话。" in part.text for part in request.extra_user_content_parts))

    async def test_queue_checks_draft_against_fresh_locked_context(self):
        await self._run_queue_check(use_tool=False)

    async def test_queue_tool_result_and_deferred_context_are_bound_to_this_turn(self):
        await self._run_queue_check(use_tool=True)

    async def test_changed_prompt_drops_the_pre_lock_draft(self):
        await self._run_queue_check(use_tool=False, changed=True)

    async def test_queue_accepts_new_arrivals_but_rejects_withdrawn_sources(self):
        from astrbot_plugin_mr_memory.mr_memory.network.recall import snapshot
        from astrbot_plugin_mr_memory.mr_memory.network.waiting import still_visible, watermark

        current = event()
        await self.plugin.capture_group_message(current)
        store = await self.plugin.store_for(current)
        mark = await snapshot(store, watermark)
        next_message = event()
        next_message.message_obj.message_id = "next"
        await self.plugin.capture_group_message(next_message)
        self.assertTrue(await snapshot(store, still_visible, mark))
        await asyncio.to_thread(store.delete_message, current.message_obj.message_id)
        self.assertFalse(await snapshot(store, still_visible, mark))

    async def _run_queue_check(self, *, use_tool, changed=False):
        from astrbot.core.utils.session_lock import session_lock_manager
        from astrbot_plugin_mr_memory.mr_memory.network.recall import visible_turn

        self.context.get_config.return_value = {"wake_prefix": ["/"], "provider_settings": {"wake_prefix": "chat"}}
        self.context.get_provider_by_id.return_value.provider_config = {"modalities": ["text"]}
        self.embedder.model_id, self.embedder.dimensions = "queued", 3
        self.embedder.query = AsyncMock(return_value=[1., 0., 0.])
        first, second = event(), event()
        second.message_obj.message_id = "second"
        second.message_str = "chat 问后续"
        second.message_obj.sender = MessageMember(user_id="1002", nickname="另一人")
        second.bot = SimpleNamespace(get_group_member_list=AsyncMock(return_value=[]))
        await self.plugin.capture_group_message(second)
        store = await self.plugin.store_for(second)
        await asyncio.to_thread(store.bind_network_space, self.embedder.model_id, 3)
        await asyncio.to_thread(store.member_pool, self.plugin.config["member_prefix_capacity"])
        release, locked, planned = asyncio.Event(), asyncio.Event(), asyncio.Event()
        replies = []

        async def preceding():
            await self.plugin.prepare_waiting_query(first)
            async with session_lock_manager.acquire_lock(first.unified_msg_origin):
                self.plugin.waiting[first.unified_msg_origin][first].set()
                locked.set()
                await release.wait()
                replies.append({"role": "assistant", "content": "刚发出的上一条回答"})

        async def next_turn():
            await self.plugin.prepare_waiting_query(second)
            await planned.wait()
            release.set()
            async with session_lock_manager.acquire_lock(second.unified_msg_origin):
                req = ProviderRequest(prompt="另一个问题" if changed else " 问后续", contexts=replies.copy())
                await self.plugin.inject_subconscious_memory(second, req)
                self.assertTrue(any("本轮背景" in part.text for part in req.extra_user_content_parts))

        async def model_turn(agent, messages, *args, **kw):
            if not planned.is_set():
                planned.set()
                if use_tool:
                    return SimpleNamespace(completion_text="", usage={}, tools_call_name=["explore_memory"],
                                           tools_call_args=[{"main_context": 0, "read": ["E|message:1"]}],
                                           tools_call_ids=["pre-read"])
                return SimpleNamespace(completion_text="未核准的排队草稿", usage={})
            self.assertEqual(visible_turn(agent.request_context, 0)["text"], "刚发出的上一条回答")
            if changed:
                self.assertIn("另一个问题", messages[0]["content"])
                self.assertNotIn("未核准的排队草稿", str(messages))
                return SimpleNamespace(completion_text="本轮背景", usage={})
            if use_tool:
                self.assertEqual(messages[-3]["tool_call_id"], "pre-read")
                self.assertIn("pending", messages[-3]["content"])
            self.assertIn("刚发出的上一条回答", messages[-2]["content"])
            packet = json.loads(messages[0]["content"])
            self.assertEqual(packet["请求信息"]["speaker"], "1002")
            return SimpleNamespace(completion_text="本轮背景", usage={})

        with patch.object(plugin_module.ModelSession, "_model_turn", new=model_turn):
            prev = asyncio.create_task(preceding())
            try:
                await asyncio.wait_for(locked.wait(), 2)
                self.embedder.query.assert_not_called()
                await asyncio.wait_for(asyncio.create_task(next_turn()), 5)
            finally:
                release.set()
                await prev
        self.assertEqual([c.args[0] for c in self.embedder.query.await_args_list],
                         [" 问后续", "另一个问题"] if changed else [" 问后续"])
        await asyncio.sleep(0)  # Run the event owner tasks' done callbacks.
        self.assertFalse(self.plugin.previews or self.plugin.waiting)

    async def test_retired_group_fails_before_provider_or_injection(self):
        seed_previous_group(self.plugin)
        current = event()
        store = await self.plugin.store_for(current)
        request = ProviderRequest(prompt="群里说过什么")
        with self.assertRaisesRegex(ValueError, "请先完成记忆迁移"):
            await self.plugin.inject_subconscious_memory(current, request)
        with self.assertRaisesRegex(ValueError, "请先完成记忆迁移"):
            await self.plugin.consolidate(store, force=True)
        self.context.get_provider_by_id.assert_not_called()
        self.assertFalse(request.extra_user_content_parts)
        self.assertEqual(store.recent_runs()[0]["status"], "error")
        self.assertFalse(hasattr(plugin_module.ModelSession, "reconstruct"))
        from astrbot_plugin_mr_memory.mr_memory.agent import MemoryAgent
        retired = MemoryAgent(None, store)
        with self.assertRaisesRegex(ValueError, "已停用旧记忆引擎"):
            await retired.reconstruct({}, [], {})
        with self.assertRaisesRegex(ValueError, "已停用旧记忆引擎"):
            await retired.consolidate([], {})
        with self.assertRaisesRegex(ValueError, "请先完成记忆迁移"):
            await self.plugin.bind_scope(None, store)

    async def test_user_generation_tools_and_sent_output_survive_store_reopen(self):
        current = event()
        receipt = {"message_id": "synthetic-receipt"}
        delivery = AsyncMock(return_value=receipt)
        current.send = delivery
        await self.plugin.capture_group_message(current)
        observed_send = current.send
        self.plugin.observe_sends(current)
        self.assertIs(current.send, observed_send)
        tool = FunctionTool(name="synthetic_lookup", description="Synthetic lookup", parameters={"type": "object", "properties": {}})
        arguments = {"query": "合成检索词"}
        await self.plugin.capture_tool_call(current, tool, arguments)
        await self.plugin.capture_tool_result(current, tool, arguments, "合成工具返回：找到了原始资料。")
        await self.plugin.capture_response(current, SimpleNamespace(completion_text="模型生成但尚未发送的合成回答"))
        sent = MessageChain([Plain(text="实际发送的合成回答"), Image(file=None, url="https://example.invalid/sent.png")])
        self.assertIs(await current.send(sent), receipt)
        delivery.assert_awaited_once_with(sent)
        self.assertIsNone(current.get_result())

        path = self.plugin.scope_dir / (hashlib.sha256(current.unified_msg_origin.encode()).hexdigest() + ".db")
        restored = plugin_module.Store(path, current.unified_msg_origin)
        try:
            rows = restored.recent(limit=20)
            user = next(row for row in rows if row["role"] == "USER")
            self.assertEqual(user["source_key"], f"{current.get_platform_id()}|{current.unified_msg_origin}|synthetic-request-1")
            self.assertTrue(any(item.get("account_id") == "1002" for item in user["content"]))
            events = {next(item["event"] for item in row["content"] if item["type"] == "bot_event"): row
                      for row in rows if row["role"] != "USER"}
            self.assertEqual(set(events), {"generated", "sent", "tool_call", "tool_result"})
            linked = restored.response_events("synthetic-request-1")
            self.assertEqual([next(p["event"] for p in row["content"] if p["type"] == "bot_event") for row in linked],
                             ["tool_call", "tool_result", "generated", "sent"])
            self.assertEqual(restored.response_events("different-request"), [])
            self.assertEqual(events["generated"]["role"], "SYSTEM")
            self.assertEqual(events["generated"]["plain_text"], "模型生成但尚未发送的合成回答")
            self.assertEqual(events["sent"]["role"], "BOT")
            self.assertIn("实际发送的合成回答", events["sent"]["plain_text"])
            self.assertTrue(any(item.get("url") == "https://example.invalid/sent.png" for item in events["sent"]["content"]))
            call = next(item for item in events["tool_call"]["content"] if item["type"] == "tool_call")
            returned = next(item for item in events["tool_result"]["content"] if item["type"] == "tool_result")
            self.assertEqual(call["arguments"], arguments)
            self.assertEqual(returned["result"], "合成工具返回：找到了原始资料。")
            for row in events.values():
                self.assertEqual(row["reply_to"], user["source_key"])
                self.assertTrue(any(item.get("type") == "response_to" and item.get("message_id") == "synthetic-request-1" for item in row["content"]))
        finally:
            restored.close()
        await self.plugin.terminate()
        self.assertIs(current.send, delivery)
        self.assertFalse(hasattr(current, "_mr_memory_send_observed"))

    async def test_initialize_with_no_database_starts_only_plugin_maintenance(self):
        self.assertEqual(list(self.plugin.scope_dir.glob("*.db")), [])
        await self.plugin.initialize()
        await asyncio.sleep(0)
        self.embedder.warmup.assert_awaited_once()
        self.assertEqual(self.plugin.stores, {})
        self.assertEqual(list(self.plugin.scope_dir.glob("*.db")), [])
        self.assertTrue(self.plugin.tasks)
        self.assertTrue(all(not task.done() for task in self.plugin.tasks))
        self.assertEqual(
            {task.get_coro().__qualname__ for task in self.plugin.tasks},
            {"MrMemoryPlugin.maintain", "HistoryRecovery.maintain"},
        )
        self.context.get_provider_by_id.assert_not_called()

    async def test_hot_reload_waits_for_memory_search_before_closing_its_store(self):
        current = event()
        current.send = AsyncMock()
        current.bot = SimpleNamespace(get_group_member_list=AsyncMock(return_value=[]))
        store = await self.plugin.store_for(current)
        entered, release = asyncio.Event(), asyncio.Event()

        async def reconstruct(*args):
            entered.set()
            await release.wait()
            self.assertTrue(store.recent(limit=1))
            return ReconstructionResult(background="仍在途的群聊背景", status="completed",
                                   elapsed_ms=12, usage={}, tool_calls=[])

        request = ProviderRequest(prompt="合成问题")
        with patch("astrbot_plugin_mr_memory.mr_memory.network.recall.reconstruct", side_effect=reconstruct):
            search = asyncio.create_task(self.plugin.inject_subconscious_memory(current, request))
            await entered.wait()
            unloading = asyncio.create_task(self.plugin.terminate())
            await asyncio.sleep(0)
            self.assertFalse(unloading.done())
            release.set()
            await asyncio.gather(search, unloading)
        self.assertIn("仍在途的群聊背景", request.extra_user_content_parts[-1].text)
        self.assertEqual(self.plugin.stores, {})
        await self.plugin.capture_group_message(event())
        self.assertEqual(self.plugin.stores, {})

if __name__ == "__main__":
    unittest.main()
