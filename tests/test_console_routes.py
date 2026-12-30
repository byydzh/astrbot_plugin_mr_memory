import asyncio
import hashlib
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import pytest

from astrbot.api.star import Context
from astrbot_plugin_mr_memory import main
from astrbot_plugin_mr_memory.mr_memory import console
from tests.test_main import event
from tests.test_platform_migration import message


def test_registered_console_routes_and_account_commands(tmp_path):
    asyncio.run(exercise_routes(tmp_path))


async def exercise_routes(root):
    host = Mock(spec=Context)
    host.registered_web_apis = []
    host.register_web_api.side_effect = lambda *route: host.registered_web_apis.append(route)
    host.get_platform_inst.return_value.meta.return_value.name = "aiocqhttp"
    manager = host.conversation_manager = Mock()
    manager.get_curr_conversation_id = AsyncMock(return_value="old")
    manager.get_conversation = AsyncMock(return_value=SimpleNamespace(
        title="history", history='[{"role":"user","content":"history"}]', platform_id="old", persona_id=None))
    manager.new_conversation = AsyncMock(return_value="fresh")
    with patch.object(main, "get_astrbot_data_path", return_value=str(root)):
        plugin = main.MrMemoryPlugin(host, {"embedding_enabled": False, "advanced_memory_enabled": False,
            "local_serving_enabled": True, "capture_enabled": True, "history_recovery_enabled": True,
            "subconscious_enabled": True, "auto_distillation_enabled": True, "learning_window_enabled": False})
    routes = {handler.args[0].__name__: (method[0], handler) for _, handler, method, _ in host.registered_web_apis}
    visited = set()

    async def call(name, verb="GET", body=None, **params):
        method, handler = routes[name]
        assert method == verb
        with patch.object(console, "request", SimpleNamespace(query={}, json=AsyncMock(return_value=body))):
            result = await handler(**params)
        assert result["status"] == "success", (name, result)
        visited.add(name)
        return result["data"]

    def seed(umo, uid):
        scope_id = hashlib.sha256(umo.encode()).hexdigest()
        store = main.Store(plugin.scope_dir / (scope_id + ".db"), umo)
        plugin.stores[umo] = store
        plugin.state_locks[umo] = asyncio.Lock()
        row = store.append_message(message(umo, uid, "同学", "first"))
        return {"scope_id": scope_id}, store, row

    try:
        old, store, row = seed("old:GroupMessage:123", "100")
        new, current, _ = seed("new:GroupMessage:open", "OPEN1")
        with store.db:
            store.db.execute("INSERT INTO node VALUES('M|episode:1','M','episode','共同观星',100,'[]','ACTIVE',1)")
        rid = store.record_run("foreground", 1, {"status":"completed"})
        assert len((await call("overview"))["scopes"]) == 2
        assert (await call("scope_overview", **old))["counts"]["episodes"] == 1
        assert (await call("runs", **old))["runs"]
        assert (await call("run", run_id=rid, **old))["status"] == "completed"
        assert (await call("memories", **old))["items"]
        assert (await call("memory", kind="episode", item_id="M|episode:1", **old))["summary"] == "共同观星"
        assert "edges" in await call("graph", **old)
        assert (await call("participants", **old))["participants"]
        await call("bind_alias", "POST", {"account_id":"100", "alias":"同窗"}, **old)
        await call("edit_profile", "POST", {"account_id":"100", "changes":{"description":"观星"}}, **old)
        profile = store.members(["100"])[0]
        assert "同窗" in profile["confirmed_aliases"] and profile["description"] == "观星"
        assert (await call("messages", **old))["messages"][0]["id"] == row["id"]
        assert (await call("message_context", message_id=row["id"], **old))["messages"]

        row = store.append_message(message(store.umo, "100", "同学", "second", 110))
        with patch.object(plugin, "consolidate", new_callable=AsyncMock, return_value={"status":"idle"}) as trigger:
            assert (await call("distill", "POST", **old))["status"] == "idle"
            trigger.assert_awaited_once_with(store, force=True)
        with patch("astrbot_plugin_mr_memory.mr_memory.network.writer.consolidate", side_effect=ValueError("invalid")):
            with pytest.raises(ValueError, match="invalid"):
                await plugin.learn(store, force=True)
        assert plugin.learning_status[store.umo]["background"] == {"status": "error", "reason": "ValueError"}
        assert (await call("reset_conversation", "POST", **old))["preserved_messages"] == 1
        assert (await call("recover_history", "POST", **old))["queued"]
        assert store.umo in plugin.history.requested
        assert not (await call("migration", **new))["bound"]
        task = asyncio.current_task()
        plugin.requests[task] = store.umo
        try:
            with pytest.raises(ValueError, match="记忆任务正在运行"):
                await plugin.bind_scope(current, store)
            plugin.requests[task] = "old:GroupMessage:another"
            assert (await call("migration_bind", "POST", {"legacy_scope":old["scope_id"]}, **new))["imported_messages"] == 1
        finally:
            plugin.requests.pop(task)
        await call("migration_member", "POST", {"account_id":"OPEN1","legacy_id":"100"}, **new)
        assert (await call("migration", **new))["matches"]["OPEN1"]["method"] == "manual"
        manual = {"request_id": "test-note", "messages": [{"text": "记录刚才的称呼", "mentioned_account_ids": ["100"],
                  "reply_to_message_id": row["id"]}]}
        receipt = await call("submit_manual_messages", "POST", manual, **old)
        assert receipt["state"] == "queued"
        assert (await call("submit_manual_messages", "POST", manual, **old)) == receipt
        assert (await call("manual_receipt", request_id="test-note", **old)) == receipt
        saved = store.messages([receipt["messages"][0]["message_id"]])[0]
        assert saved["author_kind"] == "operator" and saved["reply_to_message"]["id"] == row["id"]
        assert visited == routes.keys()

        current_event = event()
        current_event.message_str = "/uid 称呼 小林"
        replies = [r async for r in plugin.uid(current_event)]
        assert replies and "小林" in replies[0].chain[0].text
        owned = await plugin.store_for(current_event)
        assert owned.members(["1001"])[0]["preferred_name"] == "小林"
        replies = [r async for r in plugin.forget_me(current_event)]
        assert replies and "已删除" in replies[0].chain[0].text
        assert not owned.search_messages(sender_id="1001")
        assert store.search_messages(sender_id="100")
    finally:
        await plugin.terminate()
    assert not host.registered_web_apis
