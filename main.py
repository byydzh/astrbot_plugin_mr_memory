from __future__ import annotations

import asyncio
import hashlib
import json
import sqlite3
import time
import weakref
from contextlib import closing
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any

from astrbot.api import logger
from astrbot.api.event import AstrMessageEvent, filter
from astrbot.api.provider import ProviderRequest
from astrbot.api.star import Context, Star
from astrbot.core.agent.message import TextPart
from astrbot.core.platform.sources.aiocqhttp.aiocqhttp_message_event import AiocqhttpMessageEvent
from astrbot.core.utils.astrbot_path import get_astrbot_data_path

from .mr_memory.agent import ModelSession
from .mr_memory.embedding import Embedder
from .mr_memory.shared_embedding import SharedEmbedder
from .mr_memory.store import Store
from .mr_memory.settings import normalize_settings
from .mr_memory.network.vector_cache import VectorPool
from .mr_memory.console import register_console
from .mr_memory.trace import RunTrace
from .mr_memory.request_context import RequestContext
from .mr_memory.profiles import parse_profile_changes
from .mr_memory.history import HistoryRecovery
from .mr_memory.handoff import request_clock
from .mr_memory.prompt_view import compact_members, directory_prefix, member_updates, prepend_directory, request_view
from .mr_memory.identity import IdentityBindings, import_unlearned_messages
from .mr_memory.message_context import from_event as message_context


def json_value(value: Any) -> Any:
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json")
    if hasattr(value, "json") and hasattr(value, "dict"):
        return json.loads(value.json())
    if isinstance(value, dict):
        return {str(key): json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_value(item) for item in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def components(chain: list[Any]) -> list[dict]:
    """Keep the platform's message structure alongside its readable text."""
    result = []
    for item in chain:
        kind = item.__class__.__name__.lower()
        if kind in {"plain", "plaintext"}:
            result.append({"type": "text", "text": item.text})
        elif kind == "at":
            result.append({"type": "mention", "account_id": str(item.qq),
                           "display_name": str(getattr(item, "name", "") or "")})
        elif kind == "reply":
            result.append({"type": "reply", "message_id": str(item.id),
                           "sender_id": str(getattr(item, "sender_id", "") or ""),
                           "sender_name": str(getattr(item, "sender_nickname", "") or ""),
                           "sent_at": getattr(item, "time", 0) or 0,
                           "plain_text": str(getattr(item, "message_str", "") or ""),
                           "content": components(list(getattr(item, "chain", []) or []))})
        else:
            value = json_value(item)
            if not isinstance(value, dict):
                value = {"description": value}
            result.append({**value, "type": kind})
    return result


def readable(chain: list[dict]) -> str:
    return " ".join(str(item.get("text") or item.get("plain_text") or
                        item.get("description") or f"[{item['type']}]") for item in chain)


class OneBotSendObserver:
    """Observe one event's sends without modifying its shared CQHttp client."""

    def __init__(self, bot, record, original_content):
        self.bot, self.record = bot, record
        self.forward_content = [part for part in original_content if part["type"] in {"node", "nodes"}]
        self.media = {}
        for part in original_content:
            self.media.setdefault(part["type"], []).append(part)

    def __getattr__(self, name):
        return getattr(self.bot, name)

    def sent_content(self, payload):
        result = []
        for part in payload:
            kind, data = part["type"], part.get("data", {})
            if kind == "text":
                result.append({"type": "text", "text": data.get("text", "")})
            elif kind == "at":
                result.append({"type": "mention", "account_id": str(data.get("qq", ""))})
            elif originals := self.media.get(kind):
                # Keep original media references, not the transport's base64 copy.
                result.append(originals.pop(0))
            else:
                result.append({**data, "type": kind})
        return result

    async def send_group_msg(self, **params):
        receipt = await self.bot.send_group_msg(**params)
        try:
            await self.record(receipt, self.sent_content(params["message"]))
        except Exception:
            logger.exception("MR: could not observe OneBot send receipt")
        return receipt

    async def call_action(self, action, **params):
        receipt = await self.bot.call_action(action, **params)
        if action == "send_group_forward_msg":
            try:
                content = [self.forward_content.pop(0)] if self.forward_content else [{"type": "nodes", "content": params.get("messages", [])}]
                await self.record(receipt, content)
            except Exception:
                logger.exception("MR: could not observe OneBot send receipt")
        return receipt


class MrMemoryPlugin(Star):
    """Connect group experience and one active memory agent to AstrBot."""

    def __init__(self, context: Context, config: dict):
        super().__init__(context)
        self.config = config = normalize_settings(config)
        self.data_dir = Path(get_astrbot_data_path()) / "plugin_data" / "astrbot_plugin_mr_memory"
        self.scope_dir = self.data_dir / "scopes"
        self.scope_dir.mkdir(parents=True, exist_ok=True)
        self.identities = IdentityBindings(self.data_dir / "platform_bindings.json")
        self.identity_lock = asyncio.Lock()
        self.stores: dict[str, Store] = {}
        self.vector_pool = VectorPool(config["vector_cache_mib"])
        self.active_scopes: set[str] = set()
        self.open_lock = asyncio.Lock()
        self.state_locks: dict[str, asyncio.Lock] = {}
        self.learning_locks: dict[str, asyncio.Lock] = {}
        self.tasks: set[asyncio.Task] = set()
        self.requests: dict[asyncio.Task, str] = {}
        self.waiting = {}
        self.previews = {}
        self.preview_gate = asyncio.Lock()
        self.observed_events = weakref.WeakSet()
        self.last_result: dict[str, dict] = {}
        self.learning_status: dict[str, dict] = {}
        self.stopping = False
        self.history = HistoryRecovery(self)
        embedding_options = dict(
            model_name=str(config["embedding_model_name"]),
            query_prompt=str(self.config["embedding_query_prompt_name"]),
            max_seq_length=int(config.get("embedding_max_seq_length", 512)),
        )
        if self.config["embedding_provider_id"]:
            self.embedder = SharedEmbedder(
                context, self.config["embedding_provider_id"],
                binding_path=self.data_dir / "shared_embedding_space.json", **embedding_options,
            )
        else:
            self.embedder = Embedder(
                cache_dir=self.data_dir / "models" / "sentence_transformers",
                threads=int(config.get("embedding_cpu_threads", 1)),
                batch_size=int(config.get("embedding_batch_size", 1)),
                **embedding_options,
            )
        self.console = register_console(self)

    def spawn(self, coroutine) -> asyncio.Task:
        task = asyncio.create_task(coroutine)
        self.tasks.add(task)
        task.add_done_callback(self.tasks.discard)
        return task

    async def initialize(self) -> None:
        if self.config["embedding_enabled"]:
            await self.embedder.warmup()
        # Deferred messages and unfinished work must wake even if a group stays
        # quiet after reload. Opening a scope does not start a model call.
        def reflection_scopes():
            scopes = []
            allowed = {self.identities.canonical(umo) for umo in self.config["allowed_umos"]}
            for path in self.scope_dir.glob("*.db"):
                try:
                    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
                        row = db.execute("SELECT umo FROM scope_meta WHERE singleton=1").fetchone()
                        if not row or self.identities.canonical(row[0]) != row[0] or (allowed and row[0] not in allowed):
                            continue
                        scopes.append((path, row[0]))
                except sqlite3.Error:
                    logger.exception("MR: could not reopen reflection scope %s", path.name)
            return scopes

        for path, umo in await asyncio.to_thread(reflection_scopes):
            async with self.open_lock:
                if umo not in self.stores:
                    self.stores[umo] = await asyncio.to_thread(Store, path, umo, vector_pool=self.vector_pool)
                    self.identities.configure(self.stores[umo])
                    self.state_locks[umo] = asyncio.Lock()
                self.active_scopes.add(umo)
        for umo in list(self.active_scopes):
            for alias in self.identities.aliases(umo):
                await self.refresh_identities(alias, self.stores[umo])
        self.spawn(self.maintain())
        self.spawn(self.maintain(indexing=True))
        self.history.start()
        logger.info("MR: active memory reconstruction ready")

    def allowed(self, event: AstrMessageEvent) -> bool:
        scopes = self.config.get("allowed_umos", [])
        umo = event.unified_msg_origin
        canonical = self.identities.canonical(umo) if hasattr(self, "identities") else umo
        return bool(event.get_group_id()) and (not scopes or umo in scopes or canonical in scopes)

    async def store_for(self, event: AstrMessageEvent) -> Store:
        async with self.open_lock:
            umo = self.identities.canonical(event.unified_msg_origin)
            self.active_scopes.add(umo)
            if umo not in self.stores:
                path = self.scope_dir / (hashlib.sha256(umo.encode()).hexdigest() + ".db")
                self.stores[umo] = await asyncio.to_thread(Store, path, umo, vector_pool=self.vector_pool)
                self.identities.configure(self.stores[umo])
                self.state_locks[umo] = asyncio.Lock()
        return self.stores[umo]

    @staticmethod
    def for_store(row, store):
        row = dict(row)
        if row["umo"] != store.umo:
            prefix = f"{row['platform_id']}|{row['umo']}|"
            row["source_key"] = row.get("source_key") or prefix + row["message_id"]
            if row.get("reply_to") and "|" not in str(row["reply_to"]):
                row["reply_to"] = prefix + str(row["reply_to"])
            row["umo"] = store.umo
        return row

    async def refresh_identities(self, current_umo, store, *, bot_id=""):
        if current_umo not in self.identities.groups:
            return
        async with self.identity_lock:
            platform = current_umo.split(":", 1)[0]
            def current_people():
                with store._lock:
                    ids = [r[0] for r in store.db.execute(
                        "SELECT account_id FROM participants WHERE umo=? AND platform_id=?",
                        (store.umo, platform))]
                    return store.profiles.members(ids)
            people = await asyncio.to_thread(current_people)
            if bot_id and not any(p["account_id"] == str(bot_id) and p["account_type"] == "BOT" for p in people):
                people.append({"account_id": str(bot_id), "account_type": "BOT"})
            if self.identities.refresh(current_umo, people):
                self.identities.configure(store)

    async def bind_scope(self, current, legacy):
        legacy.require_network()
        async with self.identity_lock, self.open_lock:
            affected = {current.umo, legacy.umo}
            active = set(self.requests.values()) | {e.unified_msg_origin for e in self.previews}
            if any(self.identities.canonical(umo) in affected for umo in active) or any(
                    lock.locked() for key, lock in self.learning_locks.items() if key in affected):
                raise ValueError("这两个群有记忆任务正在运行，请在任务结束后再执行接续")
            if not legacy.umo.rsplit(":", 1)[-1].isdigit():
                raise ValueError("请选择旧 QQ 群号对应的记忆库")
            if current.umo in self.identities.groups or self.identities.aliases(legacy.umo):
                raise ValueError("所选群已有绑定，请先查看已有关系")
            old_people = await asyncio.to_thread(legacy.profiles.members)
            copied = await asyncio.to_thread(import_unlearned_messages, current, legacy)
            self.identities.bind(current.umo, legacy.umo, old_people)
            self.identities.configure(legacy)
            self.active_scopes.discard(current.umo)
            self.active_scopes.add(legacy.umo)
        await self.refresh_identities(current.umo, legacy)
        return {"imported_messages": copied, "message": "已接续旧群记忆。后续消息静默进入同一记忆库，成员名称对照已启用。"}

    def agent(self, store: Store, *, background: bool = False) -> ModelSession:
        store.require_network()
        provider_id = str(self.config["subconscious_provider_id"])
        if not background:
            provider_id = self.config["local_serving_reader_provider_id"] or provider_id
        provider = self.context.get_provider_by_id(provider_id)
        if provider is None:
            raise RuntimeError(f"MR provider is unavailable: {provider_id}")
        embedder = self.embedder if self.config["embedding_enabled"] else None
        if background and isinstance(embedder, SharedEmbedder):
            embedder = embedder.background_view()
        return ModelSession(provider, store, embedder,
                           timeout_seconds=float(self.config["maintenance_llm_timeout_seconds"] if background
                                                 else self.config["local_serving_timeout_seconds"]),
                           max_turns=None if background else int(self.config["max_loop_steps"]),
                           max_output_tokens=int(self.config["distillation_max_output_tokens"] if background
                                                 else self.config["memory_max_tokens"]),
                           thinking_mode=self.config["distillation_thinking_mode"] if background else
                           self.config["local_serving_reader_thinking_mode"])

    @staticmethod
    def message(event: AstrMessageEvent) -> dict:
        obj = event.message_obj
        content = components(list(obj.message or []))
        raw = getattr(obj, "raw_message", None)
        platform_sender = raw.get("sender", {}) if isinstance(raw, dict) else {}
        stamp = raw.get("time") if isinstance(raw, dict) else None
        if event.get_platform_name() in ("qq_official", "qq_official_webhook"):
            payload = raw if isinstance(raw, dict) else getattr(raw, "raw_data", {})
            author = payload.get("author", {}) if isinstance(payload, dict) else {}
            platform_sender = {"nickname": author.get("username")} if isinstance(author, dict) else {}
            official_stamp = payload.get("timestamp") if isinstance(payload, dict) else None
            if official_stamp:
                try:
                    stamp = datetime.fromisoformat(str(official_stamp).replace("Z", "+00:00")).timestamp()
                except (TypeError, ValueError):
                    logger.warning("MR: invalid QQ official timestamp; using adapter receive time")
        stamp = stamp or obj.timestamp or time.time()
        if hasattr(stamp, "timestamp"):
            stamp = stamp.timestamp()
        return {"platform": event.get_platform_name(), "platform_id": event.get_platform_id(),
                "umo": event.unified_msg_origin, "group_id": str(event.get_group_id()),
                "message_id": str(obj.message_id), "sender_id": str(obj.sender.user_id),
                "sender_name": str(obj.sender.nickname or ""), "sent_at": int(stamp),
                "plain_text": str(obj.message_str or ""), "content": content + message_context(event, "input"), "role": "USER",
                "platform_nickname": platform_sender.get("nickname"), "group_card": platform_sender.get("card"),
                "reply_to": next((x["message_id"] for x in content if x["type"] == "reply"), "")}

    async def update_state(self, store: Store, changes: dict) -> None:
        async with self.state_locks[store.umo]:
            await asyncio.to_thread(store.update_working_state, changes)

    async def record_external_send(self, event: AstrMessageEvent, message) -> None:
        """Record a confirmed send made through Context rather than event.send."""
        if self.stopping:
            return
        try:
            chain = components(list(getattr(message, "chain", []) or []))
            await self.record_bot_event(event, "sent", readable(chain), chain)
        except Exception:
            logger.exception("MR: could not record sent response")

    def observe_sends(self, event: AstrMessageEvent) -> None:
        """Record successful sends on this event, including streamed segments."""
        if getattr(event, "_mr_memory_send_observed", None) is self:
            return
        async def update_input_context():
            if self.stopping or not self.config["capture_enabled"] or not self.allowed(event):
                return
            store = await self.store_for(event)
            row = self.for_store(self.message(event), store)
            source_key = row.get("source_key") or f"{row['platform_id']}|{store.umo}|{row['message_id']}"
            for context in message_context(event, "input"):
                await asyncio.to_thread(store.annotate_message_context, source_key, context)

        event._mr_update_input_context = update_input_context
        original_send = getattr(event, "_mr_memory_original_send", event.send)
        observes_receipts = isinstance(event, AiocqhttpMessageEvent)
        official = event.get_platform_name() in {"qq_official", "qq_official_webhook"}
        if official and hasattr(event, "_post_send_one"):
            observes_receipts = True
            original_post = getattr(event, "_mr_memory_original_post", event._post_send_one)

            async def record_official(receipt, chain):
                message_id = receipt.get("id") if isinstance(receipt, dict) else getattr(receipt, "id", None)
                if message_id and not self.stopping:
                    try:
                        await self.record_bot_event(event, "sent", readable(chain), chain, message_id=message_id)
                    except Exception:
                        logger.exception("MR: could not record confirmed QQ official response")

            async def post_and_record(message, *args, **kwargs):
                receipt = await original_post(message, *args, **kwargs)
                await record_official(receipt, components(list(message.chain)))
                return receipt

            event._post_send_one = post_and_record
            event._mr_memory_original_post = original_post
            event._mr_memory_post_wrapper = post_and_record
            event._mr_memory_record_official_receipt = record_official

        if isinstance(event, AiocqhttpMessageEvent):
            original_transport = getattr(event, "_mr_memory_original_send_message", event.send_message)

            async def record_receipt(receipt, chain):
                try:
                    message_id = receipt.get("message_id") if isinstance(receipt, dict) else None
                    await self.record_bot_event(event, "sent", readable(chain), chain, message_id=message_id)
                except Exception:
                    logger.exception("MR: could not record sent response")

            async def send_message_and_record(bot, message_chain, *args, **kwargs):
                try:
                    original_content = components(list(message_chain.chain))
                except Exception:
                    logger.exception("MR: could not read original media references")
                    original_content = []
                observer = OneBotSendObserver(bot, record_receipt, original_content)
                return await original_transport(observer, message_chain, *args, **kwargs)

            event.send_message = send_message_and_record
            event._mr_memory_original_send_message = original_transport
            event._mr_memory_send_message_wrapper = send_message_and_record

        async def send_and_record(message, *args, **kwargs):
            receipt = await original_send(message, *args, **kwargs)
            try:
                if not self.stopping and not observes_receipts:
                    chain = components(list(getattr(message, "chain", []) or []))
                    await self.record_bot_event(event, "sent", readable(chain), chain)
            except Exception:
                logger.exception("MR: could not record sent response")
            return receipt

        event.send = send_and_record
        event._mr_memory_send_observed = self
        event._mr_memory_original_send = original_send
        event._mr_memory_send_wrapper = send_and_record
        self.observed_events.add(event)

    @filter.event_message_type(filter.EventMessageType.GROUP_MESSAGE, priority=1000)
    async def capture_group_message(self, event: AstrMessageEvent) -> None:
        if self.stopping or not self.allowed(event) or not self.config["capture_enabled"]:
            return
        self.observe_sends(event)
        try:
            async with self.identity_lock:
                store = await self.store_for(event)
                raw = getattr(event.message_obj, "raw_message", {})
                if isinstance(raw, dict) and raw.get("notice_type") == "group_recall":
                    await asyncio.to_thread(store.delete_message, str(raw["message_id"]))
                else:
                    await asyncio.to_thread(store.append_message, self.for_store(self.message(event), store))
            await self.refresh_identities(event.unified_msg_origin, store, bot_id=event.get_self_id())
            if event.get_platform_id() not in self.history.clients:
                self.history.request(store)
        except Exception:
            logger.exception("MR: could not record group message")

    async def refresh_roster(self, store: Store, event: AstrMessageEvent) -> None:
        # This is the OneBot member-list API, not a generic QQ capability.
        # Official events still populate observed participants via append_message.
        if event.get_platform_name() != "aiocqhttp":
            return
        bot = getattr(event, "bot", None)
        if bot is None:
            return
        cached = await asyncio.to_thread(store.roster)
        if cached and time.time() - cached.get("fetched_at", 0) < 900:
            return
        try:
            routing = {}
            if self_id := getattr(event.message_obj, "self_id", None):
                routing["self_id"] = self_id
            async with asyncio.timeout(3):
                members = await bot.get_group_member_list(group_id=int(event.get_group_id()), **routing)
            await asyncio.to_thread(store.cache_roster, members, int(time.time()))
        except Exception as exc:
            logger.warning("MR: current group roster unavailable: %s", type(exc).__name__)

    @filter.on_waiting_llm_request(priority=-1100)
    async def prepare_waiting_query(self, event: AstrMessageEvent) -> None:
        if (self.stopping or not self.allowed(event) or not self.config["local_serving_enabled"]
                or not self.config["embedding_enabled"] or not self.config["capture_enabled"]
                or self.config["max_loop_steps"] < 2):
            return
        origin = event.unified_msg_origin
        active = self.waiting.setdefault(origin, {})
        if event in active:
            return
        previous = next(reversed(active.values()), None)
        active[event] = asyncio.Event()

        def finished(_):
            # The host can also stop or skip the event without calling on_llm_request.
            active.pop(event).set()
            if not active:
                self.waiting.pop(origin, None)
            preview = self.previews.pop(event, None)
            if preview:
                preview.task.cancel()

        asyncio.current_task().add_done_callback(finished)
        if not previous:
            return
        request = event.get_extra("provider_request")
        if request is not None:
            prompt = request.prompt
        else:
            config = self.context.get_config(umo=origin)
            prefix = config.get("provider_settings", {}).get("wake_prefix", "")
            for wake in config.get("wake_prefix", ()):
                prefix = prefix.removeprefix(wake)
            if not event.message_str or not event.message_str.startswith(prefix):
                return
            prompt = event.message_str[len(prefix):]
        if not prompt:
            return
        from .mr_memory.network.waiting import WaitingRecall
        preview = self.previews[event] = WaitingRecall()
        preview.task = self.spawn(self._preview(previous, preview, event, prompt))

    async def _preview(self, previous, preview, event, prompt):
        # Wait for the preceding MR pass. Only one speculative reader may own a draft.
        await previous.wait()
        async with self.preview_gate:
            if self.stopping or preview.resume.done():
                return None
            preview.started = True
            try:
                from .mr_memory.network.recall import reconstruct
                store = self.stores.get(self.identities.canonical(event.unified_msg_origin))
                if not store or not store.network_enabled or store.vector_cache is None:
                    return None
                current = self._current(event, store, prompt, time.time())
                saved = await asyncio.to_thread(store.waiting_input, current, self.config["member_prefix_capacity"])
                if not saved:
                    return None
                current["id"], members = saved
                current["content"] = await asyncio.to_thread(store.resolve_quotes, current["content"], current["platform_id"])
                current["bot_id"] = str(event.get_self_id() or "")
                await self._participants(store, current)
                recent = await asyncio.to_thread(store.recent, limit=int(self.config.get("recent_messages", 24)),
                                                 before=current["sent_at"] + 1)
                agent = self.agent(store)
                links = getattr(store, "identity_links", {})
                agent.member_prefix = self._prefix(current, directory_prefix(members, links))
                agent.member_accounts = [m["uid"] for m in members]
                agent.trace = preview
                current["request_context"] = request_view(current, members, links)
                return await reconstruct(agent, current, recent, waiting=preview)
            except Exception as exc:
                if preview.adopted:
                    raise
                logger.warning("MR: discarded queued pre-read (%s)", type(exc).__name__)
                return None

    @filter.on_llm_request()
    async def inject_subconscious_memory(self, event: AstrMessageEvent, req: ProviderRequest) -> None:
        if self.stopping:
            return
        task = asyncio.create_task(self.reconstruct_request(event, req))
        self.requests[task] = event.unified_msg_origin
        try:
            await task
        finally:
            self.requests.pop(task, None)
            done = self.waiting.get(event.unified_msg_origin, {}).get(event)
            if done:
                done.set()

    def _current(self, event, store, prompt, started_at):
        current = self.for_store(self.message(event), store)
        current["question"] = prompt or current["plain_text"]
        # AstrBot's request role is independent of the platform's group roster.
        # Give both models the live value rather than asking memory to infer it.
        # This role is not a claim that every tool is available or authorized.
        current["astrbot_runtime"] = {"requester_id": current["sender_id"], "is_admin": event.is_admin()}
        if event.get_platform_name() in ("qq_official", "qq_official_webhook"):
            current["astrbot_runtime"]["platform_context"] = {
                "identity_namespace": "QQ official OpenID; not a QQ account number",
                "member_directory": "observed senders only; full roster unavailable",
                "history_recovery": "unavailable on this adapter; missing messages are not recovered",
                "identity_binding_policy": "use linked_accounts maintained by the migration panel; raw source authors remain unchanged",
                "linked_accounts": getattr(store, "identity_links", {}),
                "memory_scope": store.umo,
            }
        current["clock"] = request_clock(started_at, current["sent_at"])
        return current

    @staticmethod
    async def _participants(store, current):
        account_ids = {current["sender_id"], current["bot_id"]}
        account_ids.update(str(part.get("account_id") or part.get("sender_id") or "")
                           for part in current["content"] if part["type"] in {"mention", "reply"})
        current["participants"] = await asyncio.to_thread(store.members, account_ids=sorted(account_ids - {""}))

    @staticmethod
    def _prefix(current, prefix):
        if 'platform_context' in current['astrbot_runtime']:
            prefix += '\nQQ官方接口不提供完整群名册或掉线历史补拉；OpenID与QQ号以表中ids关联。'
        return prefix

    async def reconstruct_request(self, event: AstrMessageEvent, req: ProviderRequest) -> None:
        if not self.allowed(event):
            return
        if self.config["capture_enabled"]:
            self.observe_sends(event)
        if not self.config["local_serving_enabled"]:
            return
        started = time.perf_counter()
        started_at = time.time()
        store = await self.store_for(event)
        current = self._current(event, store, req.prompt, started_at)
        main_context = RequestContext(req)
        current["main_context"] = main_context.directory()
        payload = {"status": "cancelled", "question": current["question"], "request_id": current["message_id"]}
        trace = RunTrace(store, "foreground", started_at, payload)
        await trace.start()
        prepared = False
        try:
            store.require_network()
            await trace.emit("input", "准备当前问题与群聊上下文", status="running", operation_id="prepare")
            recorded = await asyncio.to_thread(store.append_message, current) if self.config["capture_enabled"] else {}
            if "id" in recorded:
                current.update(id=recorded["id"], source_key=recorded["source_key"])
            current["content"] = await asyncio.to_thread(store.resolve_quotes, current["content"], current["platform_id"])
            current["bot_id"] = str(event.get_self_id() or "")
            roster_task = self.spawn(self.refresh_roster(store, event))
            recent, working = await asyncio.gather(
                asyncio.to_thread(store.recent, limit=int(self.config.get("recent_messages", 24)), before=current["sent_at"] + 1),
                asyncio.to_thread(store.load_working_state),
            )
            cached_roster = await asyncio.to_thread(store.roster)
            if not cached_roster:
                await roster_task
                cached_roster = await asyncio.to_thread(store.roster)
            await self._participants(store, current)
            current["bot_name"] = next((person["name"] for person in current["participants"]
                                        if person["account_id"] == current["bot_id"]), "")
            current["roster_fetched_at"] = cached_roster.get("fetched_at") if cached_roster else None
            pool = await asyncio.to_thread(store.member_pool, self.config["member_prefix_capacity"])
            prefix = self._prefix(current, pool['prefix'])
            req.system_prompt = prepend_directory(req.system_prompt or '', prefix)
            await trace.emit("input", "已提供活跃群友资料", prefix_members=len(pool["account_ids"]),
                             prefix_chars=len(prefix), refresh_day=pool["day"], account_ids=pool["account_ids"],
                             notice=pool["notice"])
            # Only send changes and out-of-pool people; the stable table is already first.
            req.extra_user_content_parts[:] = [part for part in req.extra_user_content_parts
                if not str(getattr(part, "text", "")).startswith(('<mr_current_members>', '<mr_request_context>'))]
            view = request_view(current, pool['members'], getattr(store, 'identity_links', {}))
            req.extra_user_content_parts.append(TextPart(text='<mr_request_context>\n' +
                json.dumps(view, ensure_ascii=False, separators=(',', ':')) + '\n</mr_request_context>').mark_as_temp())
            working = {key: working[key] for key in ("question", "request_at") if key in working}
            await trace.emit("input", "已准备问题、发言者与近期对话", current=current,
                             messages=recent, working=working, message_count=len(recent), operation_id="prepare")
            prepared = True
            agent = self.agent(store)
            agent.member_prefix = prefix
            agent.member_accounts = pool['account_ids']
            # Reuse precisely the identity information already supplied to the
            # main model, including this request's additions to the stable pool.
            links = getattr(store, 'identity_links', {})
            agent.handoff_people = [*compact_members(pool['members'], links),
                                    *compact_members(current['participants'], links)]
            agent.request_context = main_context
            agent.trace = trace
            agent.timeout_seconds = max(0.01, float(self.config["local_serving_timeout_seconds"]) - (time.perf_counter() - started))
            model_current = {key: value for key, value in current.items()
                             if key not in ('astrbot_runtime', 'clock', 'participants', 'roster_fetched_at')}
            model_current['request_context'] = view
            from .mr_memory.network.recall import reconstruct
            preview = self.previews.pop(event, None)
            result = None
            if preview and preview.started and not preview.resume.done():
                self.tasks.discard(preview.task)  # The foreground request now owns cancellation.
                preview.resume.set_result((agent, model_current, recent))
                try:
                    async with asyncio.timeout(agent.timeout_seconds):
                        result = await preview.task
                except TimeoutError:
                    if preview.adopted:
                        raise
                agent.timeout_seconds = float(self.config["local_serving_timeout_seconds"]) - (time.perf_counter() - started)
            elif preview:
                preview.task.cancel()
            if result is None:
                result = await reconstruct(agent, model_current, recent)
            payload.update(asdict(result))
            self.last_result[store.umo] = {"status": result.status, "seconds": result.elapsed_ms / 1000,
                                         "usage": result.usage, "tools": [call["name"] for call in result.tool_calls]}
            if result.background:
                limit = int(self.config["local_serving_max_chars"])
                injected = result.background[:limit] if limit > 0 else result.background
                prefix = "<mr_group_context>"
                req.extra_user_content_parts[:] = [part for part in req.extra_user_content_parts
                                                   if not str(getattr(part, "text", "")).startswith(prefix)]
                text = (f"{prefix}\n群聊记忆背景；保留原有不确定性，外部行动尚未执行。\n"
                        + injected + "\n</mr_group_context>")
                if result.status == "partial":
                    text = text.replace("\n</mr_group_context>", "\n本次记忆搜索尚未完成。\n</mr_group_context>")
                req.extra_user_content_parts.append(TextPart(text=text).mark_as_temp())
                payload["injected_chars"] = len(injected)
                await trace.emit("inject", "已将语义背景交给 AstrBot", text=injected,
                                 chars=len(injected), memory_status=result.status)
            else:
                payload["injected_chars"] = 0
                await trace.emit("inject", "本次没有可交付的语义背景", status="skipped", memory_status=result.status)
            if result.background:
                try:
                    async with self.state_locks[store.umo]:
                        state = await asyncio.to_thread(store.load_working_state)
                        if current["sent_at"] >= state.get("request_at", 0):
                            update = {
                                "background": result.background, "request_at": current["sent_at"],
                                "question": current["question"], "status": result.status}
                            await asyncio.to_thread(store.update_working_state, update)
                            await trace.emit("write", "已记录本次背景与记忆目录进度", target="working_state")
                except Exception as exc:
                    await trace.emit("write", "当次背景保存失败，已交付的背景仍有效", status="error",
                                     target="working_state", detail=str(exc))
                    logger.exception("MR: could not persist working memory")
            logger.info("MR: scope=%s request=%s background %s in %.2fs, tools=%s", store.umo,
                        current["message_id"], result.status, time.perf_counter() - started, len(result.tool_calls))
        except asyncio.CancelledError:
            payload.update(status="cancelled", detail="插件卸载或当前请求取消")
            if not prepared:
                await trace.emit("input", "准备上下文时请求取消", status="cancelled", operation_id="prepare")
            raise
        except Exception as exc:
            self.last_result[store.umo] = {"status": "error", "error": type(exc).__name__}
            payload.update(status="error", detail=str(exc))
            if not prepared:
                await trace.emit("input", "准备上下文失败", status="error", detail=str(exc), operation_id="prepare")
            logger.exception("MR: subconscious reconstruction failed")
            if not store.network_enabled:
                raise
        finally:
            payload["elapsed_ms"] = (time.perf_counter() - started) * 1000
            await trace.finish(payload)

    async def record_bot_event(self, event: AstrMessageEvent, kind: str, text: str, content: list[dict], *, message_id=None) -> None:
        if self.stopping or not self.allowed(event) or not self.config["capture_enabled"] or not (text or content):
            return
        store = await self.store_for(event)
        row = self.message(event)
        request_id = row["message_id"]
        bot_id = str(event.get_self_id() or "")
        bot = await asyncio.to_thread(store.members, account_ids=[bot_id])
        row.update(message_id=str(message_id) if message_id is not None else f"astrbot:{request_id}:{kind}:{time.time_ns()}",
                   sender_id=bot_id, sender_name=bot[0]["name"] if bot else "",
                   platform_nickname=None, group_card=None,
                   sent_at=int(time.time()), plain_text=text, role="BOT" if kind == "sent" else "SYSTEM",
                   content=[{"type": "response_to", "message_id": request_id},
                            {"type": "bot_event", "event": kind}, *content,
                            *message_context(event, "output")], reply_to=request_id)
        await asyncio.to_thread(store.append_message, self.for_store(row, store))
        await self.refresh_identities(event.unified_msg_origin, store, bot_id=bot_id)

    @filter.on_llm_response()
    async def capture_response(self, event: AstrMessageEvent, response: Any) -> None:
        try:
            await self.record_bot_event(event, "generated", str(getattr(response, "completion_text", "") or ""), [])
        except Exception:
            logger.exception("MR: could not record generated response")

    @filter.on_using_llm_tool()
    async def capture_tool_call(self, event: AstrMessageEvent, tool: Any, tool_args: dict | None) -> None:
        try:
            await self.record_bot_event(event, "tool_call", "", [{"type": "tool_call",
                "name": str(getattr(tool, "name", "")), "arguments": tool_args or {}}])
        except Exception:
            logger.exception("MR: could not record tool call")

    @filter.on_llm_tool_respond()
    async def capture_tool_result(self, event: AstrMessageEvent, tool: Any,
                                  tool_args: dict | None, tool_result: Any) -> None:
        try:
            value = json_value(tool_result)
            await self.record_bot_event(event, "tool_result", "", [{"type": "tool_result",
                "name": str(getattr(tool, "name", "")), "arguments": tool_args or {}, "result": value}])
        except Exception:
            logger.exception("MR: could not record tool result")

    async def consolidate(self, store: Store, *, force: bool = False) -> dict:
        # Manual console requests participate in plugin unload just like the
        # background loop, so their database is not closed during a model call.
        return await self.spawn(self.learn(store, force=force))

    async def learn(self, store: Store, *, force: bool = False, feedback: bool = False) -> dict:
        if feedback:
            return {"status": "disabled", "reason": "反馈学习已关闭"}
        kind = "background"
        if self.stopping or not self.config["subconscious_enabled"]:
            return {"status": "disabled", "reason": "后台潜意识已关闭"}
        allowed = {self.identities.canonical(umo) for umo in self.config["allowed_umos"]}
        if allowed and store.umo not in allowed:
            return {"status": "disabled", "reason": "此群未启用"}
        lock = self.learning_locks.setdefault(store.umo, asyncio.Lock())
        if lock.locked():
            return {"status": "busy", "reason": "此群正在整理记忆"}
        store.require_network()
        async with lock:
            from .mr_memory.network.writer import consolidate as consolidate_network
            from .mr_memory.manual_messages import pending_force
            force = force or await asyncio.to_thread(pending_force, store)
            try:
                status = await consolidate_network(self, store, force)
            except Exception as exc:
                self.learning_status.setdefault(store.umo, {})[kind] = {"status": "error", "reason": type(exc).__name__}
                raise
            self.learning_status.setdefault(store.umo, {})[kind] = status
            return status

    async def index_pending(self, store: Store) -> None:
        if not self.config["embedding_enabled"]:
            return
        store.require_network()
        model = self.embedder.model_id
        docs = await asyncio.to_thread(store.pending_embeddings, model, 16)
        if not docs:
            return
        await asyncio.to_thread(store.bind_network_space, model, self.embedder.dimensions)
        vectors = await self.embedder.texts([d["text"] for d in docs])
        for doc, vector in zip(docs, vectors, strict=True):
            await asyncio.to_thread(store.save_embedding, doc, model, vector)

    async def maintain(self, *, indexing: bool = False) -> None:
        while not self.stopping:
            await asyncio.sleep(float(self.config.get("background_interval_seconds", 60)))
            for store in list(self.stores.values()):
                if self.stopping:
                    return
                if store.umo not in self.active_scopes:
                    continue
                allowed = {self.identities.canonical(umo) for umo in self.config["allowed_umos"]}
                if allowed and store.umo not in allowed:
                    continue
                if not store.network_enabled:
                    status = self.learning_status.setdefault(store.umo, {})
                    if "background" not in status:
                        status["background"] = {"status": "error", "reason": store.MIGRATION_REQUIRED}
                        logger.error("MR: %s (%s)", store.MIGRATION_REQUIRED, store.umo)
                    continue
                try:
                    if indexing:
                        await self.index_pending(store)
                    else:
                        from .mr_memory.manual_messages import pending_force
                        if self.config["auto_distillation_enabled"] or await asyncio.to_thread(pending_force, store):
                            await self.consolidate(store)
                except asyncio.CancelledError:
                    raise
                except Exception:
                    logger.exception("MR: background update incomplete; remaining work stays pending")

    @filter.command_group("mr")
    def mr(self):
        """本群记忆与本人资料。"""

    @mr.command("uid")
    async def member_profile(self, event: AstrMessageEvent):
        """查看本人资料，可选填 QQ 号接续旧记忆。"""
        if not self.allowed(event):
            return
        store = await self.store_for(event)
        await asyncio.to_thread(store.append_message, self.for_store(self.message(event), store))
        await self.refresh_roster(store, event)
        # The account always comes from the adapter, never from command text.
        account = str(event.message_obj.sender.user_id)
        args = event.get_message_str().partition("uid")[2].strip()
        try:
            changes = parse_profile_changes(args)
            if "qqid" in changes:
                qqid = changes.pop("qqid")
                if event.get_platform_name() not in {"qq_official", "qq_official_webhook"}:
                    raise ValueError("QQ 号关联用于官方 QQ 迁移；此平台不需要填写。")
                async with self.identity_lock:
                    self.identities.member(event.unified_msg_origin, account, qqid, self_reported=True)
                    self.identities.configure(store)
            if changes:
                person = await asyncio.to_thread(store.edit_member, account, changes, actor="self:" + account)
            else:
                people = await asyncio.to_thread(store.members, account_ids=[account])
                person = next((p for p in people if p["account_id"] == account), people[0])
            binding = self.identities.groups.get(event.unified_msg_origin, {}).get("members", {}).get(account, {})
            method = {"manual": "管理员设置", "unchanged_name": "昵称自动关联", "self_reported": "群员自填", "ignored": "管理员设置为不关联", "self_ignored": "本人已取消"}.get(binding.get("method"), "未关联")
            text = (f"你的 UID：{account}\n关联 QQ 号：{binding.get('legacy_id') or '未填写'}（{method}）"
                    f"\n群名片：{person['card'] or '未提供'}\n平台昵称：{person['nickname'] or '未提供'}"
                    f"\n希望称呼：{person['preferred_name'] or '未设置'}\n别名：{', '.join(person['confirmed_aliases']) or '未设置'}"
                    f"\n不用的称呼：{', '.join(person['avoided_names']) or '未设置'}\n说明：{person['description'] or '未设置'}"
                    "\n修改：/uid 称呼 小林 别名 林同学（可连写 称呼 / 别名 / 不用 / 说明；填 - 清空）。只修改你在本群的资料。"
                    "\n可选关联旧记忆：/uid qqid 你的QQ号；/uid qqid - 取消本人关联。不填也能使用，管理员可在后台修正。/mr uid 同样可用。")
        except (ValueError, IndexError) as exc:
            text = str(exc) or "尚无本人资料"
        yield event.plain_result(text)

    @filter.command("uid")
    async def uid(self, event: AstrMessageEvent):
        """本人资料；可选 qqid 关联旧 QQ 记忆。"""
        async for result in self.member_profile(event):
            yield result

    @filter.command("mrmem")
    async def memory_status(self, event: AstrMessageEvent):
        if not self.allowed(event):
            return
        store = await self.store_for(event)
        if not store.network_enabled:
            yield event.plain_result(store.MIGRATION_REQUIRED)
            return
        last = dict(self.last_result.get(store.umo, {"status": "尚无本次加载后的调用"}))
        for kind, key in (("background", "private_daily_token_budget"), ("feedback", "feedback_daily_token_budget")):
            last[kind + "_tokens_rolling24h"] = await asyncio.to_thread(store.usage_total, kind)
            last[kind + "_budget"] = self.config[key]
        yield event.plain_result("MR 潜意识：" + json.dumps(last, ensure_ascii=False, default=str))

    @filter.command("mrforget")
    async def forget_me(self, event: AstrMessageEvent):
        if not self.allowed(event):
            return
        store = await self.store_for(event)
        await asyncio.to_thread(store.forget, str(event.message_obj.sender.user_id))
        yield event.plain_result("已删除并停止记录你在本群的个人记忆。")

    async def terminate(self) -> None:
        self.stopping = True
        self.history.close()
        self.console.close()
        for event in self.observed_events:
            if getattr(event, "_mr_memory_send_observed", None) is self:
                if event.send is event._mr_memory_send_wrapper:
                    event.send = event._mr_memory_original_send
                if hasattr(event, "_mr_memory_send_message_wrapper"):
                    if event.send_message is event._mr_memory_send_message_wrapper:
                        event.send_message = event._mr_memory_original_send_message
                    del event._mr_memory_original_send_message
                    del event._mr_memory_send_message_wrapper
                if hasattr(event, "_mr_memory_post_wrapper"):
                    if event._post_send_one is event._mr_memory_post_wrapper:
                        event._post_send_one = event._mr_memory_original_post
                    for name in ("_mr_memory_original_post", "_mr_memory_post_wrapper", "_mr_memory_record_official_receipt"):
                        delattr(event, name)
                for name in ("_mr_memory_send_observed", "_mr_memory_original_send", "_mr_memory_send_wrapper",
                             "_mr_update_input_context"):
                    delattr(event, name)
        self.observed_events.clear()
        self.previews.clear()
        self.waiting.clear()
        for task in list(self.tasks):
            task.cancel()
        if self.tasks:
            await asyncio.gather(*self.tasks, return_exceptions=True)
        # Hot reload drains bounded foreground searches without cancelling the
        # AstrBot response task or closing its database underneath a tool call.
        if self.requests:
            await asyncio.gather(*self.requests, return_exceptions=True)
        await self.embedder.close()
        for store in self.stores.values():
            await asyncio.to_thread(store.close)
        self.stores.clear()
