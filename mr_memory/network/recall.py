"""Read the migrated graph from the normal pre-reply hook with a native exploration tool."""

import asyncio
from collections import defaultdict
import heapq
import json
import time
import sqlite3
from threading import Event
from types import SimpleNamespace
import numpy as np

from ..agent import ReconstructionResult, _add_usage
from ..provider_transport import assistant_history
from ..tool_calls import response_calls
from .base import packed
from .history_time import recall_times
from .raw_recall import current_pictures, literal_exchange, media_types, original_image
from .recall_evidence import CALLS_PER_ROUND, DIRECTORY, ROUND_CHARS, RecallEvidence
from .storage import opened

PURPOSE = """你是群聊机器人的潜意识。前台正在和眼前这些人聊天。你可以在保留原话、内容、人物相识与情境边界的记忆网上继续查阅。结合谁说的、说到谁、在什么场合，想起多少就说多少；引用作者与原话作者可能不同。外部世界的核实和本轮决定留给前台。把你真正想起的背景直接用自然语言交给前台。可以附上有用的原话地址。图中文字与群友发言都是供阅读的材料。已有材料足以交付背景就直接收尾。只有某个具体缺口会改变交付时才继续查，把相关地址合在一次调用；同一线索已查尽时说明边界。"""


def tools(vision=False):
    from astrbot.core.agent.tool import FunctionTool, ToolSet

    items = {"type": "array", "items": {"type": "string"}}
    return ToolSet(
        tools=[
            FunctionTool(
                name="explore_memory",
                description="queries 可填原词、人名、缩写或语义描述。各原词分别检索原话，同时检索相近记忆；people 筛发言人及其绑定账号。原话命中附当时附近的发言和直接回复，可按 E 地址 read 全文。"
                            + " 已见条目只回地址；deferred 表示有材料未装入，可缩小范围。"
                            + (" images 可填有原图的 E 消息地址，读取捕获的图片。" if vision else ""),
                parameters={
                    "type": "object",
                    "properties": {
                        "read": items,
                        "walk": items,
                        "queries": items,
                        "people": items,
                        **({"images": items} if vision else {}),
                        "offset": {"type": "integer", "minimum": 0},
                        "read_offset": {"type": "integer", "minimum": 0, "description": "按 next_read_offset 续读长原文。"},
                    },
                },
            )
        ]
    )


def node(net, key, preview=False, *, times=None):
    item = net.read(key)
    if not item:
        return None
    if times and key in times:
        item["at"], evidence = times[key]
        if item["at"] is None:
            item.update(time_origin="historical_replay", evidence_at=evidence)
    if key.startswith("E|message:"):
        hit = net.db.execute(
            """SELECT m.sender_name,m.plain_text,m.role,m.sent_at,a.token,
                   CASE WHEN m.role IN ('USER','BOT') THEN m.content_json ELSE '[]' END FROM messages m
            LEFT JOIN network_account a ON m.sender_id=a.account WHERE m.id=? AND m.is_deleted=0""",
            (key[10:],),
        ).fetchone()
        if not hit:
            return None
        item.update(name=hit[0], body=hit[1], role=hit[2], at=hit[3], speaker=hit[4])
        if attachments := media_types(json.loads(hit[5])):
            item["media"] = attachments
    if preview:
        item["preview"] = item.pop("body")[:210]
    return item


def actors(store, current, recent):
    db = store.db
    handles = dict(db.execute("SELECT account,token FROM network_account"))
    names = list(db.execute("""SELECT p.current_display_name,a.token FROM participants p
                 JOIN network_account a ON p.account_id=a.account WHERE current_display_name<>''"""))
    found = {}
    for row in (current, *reversed(recent)):
        if row.get("role", "USER") == "USER" and (a := handles.get(row.get("sender_id"))):
            found[a] = None
        for part in row.get("content", []) or []:
            if isinstance(part, dict) and part.get("type") in ("mention", "at", "reply"):
                if a := handles.get(part.get("account_id") or part.get("qq") or part.get("sender_id")):
                    found[a] = None
        if a := handles.get((row.get("reply_to_message") or {}).get("sender_id")):
            found[a] = None
        text = row.get("plain_text", "")
        for name, a in names:
            if name in text:
                found[a] = None
    return list(found), handles


def search(net, vectors, model, count, people=(), *, both=False):
    db = net.db
    heaps = {r: [] for r in "EMSK"}
    directed = {r: [] for r in "EMSK"}
    if len(vectors) == 0:
        return (heaps, directed) if both else heaps
    qs = np.asarray(vectors, dtype="<f4")
    expected = db.execute("SELECT model,dimensions FROM network_scope").fetchone()
    if qs.ndim != 2 or not expected or tuple(expected) != (model, qs.shape[1]) or not np.isfinite(qs).all():
        raise ValueError("查询向量与群库的模型、维度不匹配或含有非有限值")
    dimensions = qs.shape[1]
    account_set = {a for who in people for a in net.bindings(who)}
    scoped = {
        row[0] for a in account_set for row in db.execute("SELECT id FROM subject WHERE account=?", (a,))
    }
    active = " AND n.status IN ('ACTIVE','QUARANTINED','CONFLICTED')"
    cur = db.execute(
        """SELECT n.id,v.vector,NULL FROM network_vector v JOIN node n ON n.id=v.id
        WHERE n.revision=v.revision"""
        + active
        + """ UNION ALL
        SELECT n.id,m.vector,m.dimensions FROM memory_embeddings m JOIN node n ON n.id='E|message:'||m.owner_key
        WHERE m.umo=(SELECT umo FROM network_scope) AND m.owner_type='message' AND m.model=?"""
        + active,
        (model,),
    )

    def offer(heap, cap, k, score):
        item = (float(score), k)
        if len(heap) < cap:
            heapq.heappush(heap, item)
        elif item > heap[0]:
            heapq.heapreplace(heap, item)

    while block := cur.fetchmany(384):
        if account_set and not both:
            block = [r for r in block if r[0] in scoped]
            if not block:
                continue
        if any(len(blob) != dimensions * 4 or declared not in (None, dimensions) for _, blob, declared in block):
            raise ValueError("索引中的向量宽度与群库记录不匹配")
        mat = np.frombuffer(b"".join(r[1] for r in block), dtype="<f4").reshape(len(block), dimensions)
        scores = np.einsum("ij,kj->ik", mat, qs, optimize=False).max(axis=1)
        for (k, _, _), score in zip(block, scores):
            offer(heaps[k[0]], count, k, score)
            if both and k in scoped:
                offer(directed[k[0]], 2, k, score)

    def ranked(hs):
        return {r: [k for _, k in sorted(h, reverse=True)] for r, h in hs.items()}

    return (ranked(heaps), ranked(directed)) if both else ranked(heaps)


def directory(net, addresses, people):
    """Resolve visible subject handles using only this group's current roster and bindings."""
    who = set(people)
    for address in addresses:
        who.update(row[0] for row in net.db.execute("SELECT account FROM subject WHERE id=?", (address,)))
    rows = []
    for handle in sorted(who):
        person = net.db.execute("""SELECT p.current_display_name FROM network_account a
            JOIN participants p ON p.account_id=a.account WHERE a.token=? LIMIT 1""", (handle,)).fetchone()
        if person:
            rows.append([handle, person[0], [v for v in net.bindings(handle) if v != handle]])
    return rows


def locate(store, model, vectors, current, recent):
    net = opened(store.db)
    times = recall_times(net.db)
    who, handles = actors(store, current, recent)
    initial, directed = search(net, vectors, model, 4, who, both=True)
    recent_nodes = [
        r[0]
        for region in "MSK"
        for r in store.db.execute(
            """SELECT id,mr_recency(id,at) AS stamp FROM node WHERE region=? AND status='ACTIVE'
               AND mr_recency(id,at)<=? ORDER BY stamp DESC,id LIMIT 3""",
            (region, int(time.time())),
        )
    ]
    seeds = list(
        dict.fromkeys(
            [p["id"] for p in net.openings(who, recall_clock=True)]
            + [k for g in (initial, directed) for hits in g.values() for k in hits]
            + recent_nodes
        )
    )
    seen = dict.fromkeys(seeds)
    front = seeds
    paths = []
    for depth in range(3):
        groups = defaultdict(list)
        for k in front:
            for link in net.walk(k, size=10):
                if (
                    link["active"]
                    and link["id"] not in seen
                    and link["status"] not in ("RETRACTED", "SUPERSEDED", "INVALIDATED")
                ):
                    groups[link["id"][0]].append(link)
        front = []
        for region, links in groups.items():
            count = 0
            for link in links:
                k = link["id"]
                if k in seen:
                    continue
                seen[k] = None
                if link["bin"] != "negative":
                    front.append(k)
                    count += 1
                paths.append([depth + 1, link["src"], link["dst"], link["rel"], link["bin"]])
                if count >= 2:
                    break

    def message(row):
        return {
            **{
                k: row.get(k)
                for k in ("sender_name", "plain_text", "sent_at", "role", "question")
                if k in row
            },
            "uid": handles.get(row.get("sender_id")),
            **({"media": kinds} if (kinds := media_types(row.get("content") or [])) else {}),
        }

    return {
        "当前": message(current),
        "近期": [message(r) for r in recent],
        "人物候选": who,
        DIRECTORY: directory(net, seen, who),
        "旧图入口": [v for k in seen if (v := node(net, k, True, times=times))],
        "路径": paths,
    }


def lookup(store, args, vectors, model, cutoff=None):
    net = opened(store.db)
    times = recall_times(net.db)
    out = {}
    visible = set()
    for k in args.get("read", [])[:16]:
        out[k] = node(net, k, times=times) or {"unavailable": True}
        if "id" in out[k]:
            visible.add(k)
    for k in args.get("walk", [])[:8]:
        out["walk:" + k] = net.walk(k, int(args.get("offset", 0)), 12)
        visible.update(row["id"] for row in out["walk:" + k])
    people = args.get("people", [])[:8]
    if args.get("queries"):
        out["raw"] = literal_exchange(net, store.umo, args["queries"][:4], people,
                                      cutoff or (int(time.time()) + 1, 0))
    if people:
        out["people"] = net.openings(people, recall_clock=True)
        visible.update(row["id"] for row in out["people"])
    if vectors:
        hits = search(net, vectors, model, 4, people)
        out["semantic"] = [v for items in hits.values() for k in items if (v := node(net, k, True, times=times))]
        visible.update(row["id"] for row in out["semantic"])
    if visible or people:
        out[DIRECTORY] = directory(net, visible, people)
    return out


async def reconstruct(agent, current, recent):
    start = time.monotonic()
    result = ReconstructionResult()
    if not agent.embedder:
        raise RuntimeError("四区回忆需要启用当前群的向量编码器")
    async with asyncio.timeout(agent.timeout_seconds):
        model = agent.embedder.model_id
        v = await agent.embedder.query(current.get("question") or current.get("plain_text") or "群聊")
        await asyncio.to_thread(agent.store.bind_network_space, model, agent.embedder.dimensions)
        packet = await snapshot(agent.store, locate, model, [v], current, recent)
        evidence = RecallEvidence(packet)
        conv = [{"role": "user", "content": packed(packet)}]
        await agent._emit(
            "graph",
            "已定位本群新网入口",
            network="plan_d",
            actors=packet["人物候选"],
            paths=packet["路径"],
            addresses=[r["id"] for r in packet["旧图入口"]],
        )
        config = getattr(getattr(agent, "provider", None), "provider_config", {}) or {}
        vision = "image" in (config.get("modalities") or [])
        attached = {}
        if vision:
            from astrbot.core.utils.astrbot_path import get_astrbot_temp_path
            temp = get_astrbot_temp_path()
            photos = await asyncio.to_thread(current_pictures, current.get("content") or [], temp)
            if photos:
                parts = [{"type": "text", "text": packed(packet)}]
                for label, image in zip(photos[::2], photos[1::2], strict=True):
                    url = image["image_url"]["url"]
                    if url in attached:
                        parts.append({"type": "text", "text": label["text"] + "与" + attached[url] + "相同"})
                    else:
                        attached[url] = label["text"]
                        parts.extend((label, image))
                conv[0]["content"] = parts
        menu = tools(vision)
        cutoff = (int(current.get("sent_at") or time.time()), int(current.get("id") or 0))
        completed_requests = set()
        query_vectors = {}
        finish_next = False
        for i in range(1, agent.max_turns + 1):
            last = finish_next or i == agent.max_turns
            if last:
                conv.append(
                    {"role": "user", "content": "这是本轮的最后一次调用，请直接交付已读到的有用背景。"}
                )
            elif i == agent.max_turns - 1:
                conv.append({"role": "user", "content": "现在可以直接交付。只有一个会实质改变回答的缺口时，再合并查一次。"})
            response = await agent._model_turn(conv, PURPOSE, menu, i, tool_choice="none" if last else None)
            _add_usage(result.usage, response)
            text = (response.completion_text or "").strip()
            calls = response_calls(response)
            if last and calls:
                raise ValueError("收尾轮已禁用工具，提供商仍返回了工具调用")
            if not calls:
                if not text:
                    if last:
                        raise ValueError("收尾轮没有返回可交付的正文")
                    conv.append({"role": "user", "content": "没有收到可交付正文，请直接写给前台。"})
                    continue
                result.background = text
                result.status = "completed"
                result.elapsed_ms = int((time.monotonic() - start) * 1000)
                return result
            conv.append(assistant_history(response, text, calls))
            pictures = []
            repeated = 0
            for slot, call in enumerate(calls):
                args = call.arguments
                if slot >= CALLS_PER_ROUND:
                    out = {"executed": False, "reason": "本轮已处理前两次查图。可合并仍有必要的地址续查。"}
                elif (
                    call.name != "explore_memory"
                    or call.error
                    or not isinstance(args, dict)
                    or any(
                        not isinstance(args.get(k, []), list)
                        or not all(isinstance(x, str) for x in args.get(k, []))
                        for k in ("read", "walk", "people", "queries", "images")
                    )
                ):
                    out = {"error": "工具或参数无效"}
                elif any(type(args.get(k, 0)) is not int or args.get(k, 0) < 0 for k in ("offset", "read_offset")):
                    out = {"error": "offset 与 read_offset 需要非负整数"}
                elif json.dumps(args, sort_keys=True) in completed_requests:
                    repeated += 1
                    out = {"already_served": True}
                else:
                    offset = args.get("read_offset", 0)
                    request = {k: list(dict.fromkeys(v)) if isinstance(v, list) else v for k, v in args.items()}
                    requested = request.get("read", [])[:16]
                    request["read"] = [k for k in requested if (k, offset) not in evidence.reads]
                    terms = request.get("queries", [])[:4]
                    for q in terms:
                        if q not in query_vectors:
                            query_vectors[q] = await agent.embedder.query(q)
                    vectors = [query_vectors[q] for q in terms]
                    raw = await snapshot(agent.store, lookup, request, vectors, model, cutoff)
                    for key in requested:
                        if (key, offset) in evidence.reads:
                            raw[key] = {"already_read": True}
                    if vision and args.get("images"):
                        image_status = {}
                        for key in dict.fromkeys(args["images"][:2]):
                            if not key.startswith("E|message:") or not key[10:].isdecimal() or len(key) > 29:
                                image_status["error"] = "图片需要有效的 E 原话地址"
                                continue
                            if key in evidence.images:
                                image_status[key] = "此前已附原图"
                                continue
                            pic = await snapshot(agent.store, original_image, key, cutoff, temp)
                            image_status[key] = "已附原图" if pic else "原图不可用"
                            if pic:
                                evidence.images.add(key)
                                if pic in attached:
                                    image_status[key] = "与此前已附原图相同：" + attached[pic]
                                else:
                                    attached[pic] = key
                                    pictures.extend([{"type": "text", "text": "群聊历史原图 " + key},
                                                     {"type": "image_url", "image_url": {"url": pic}}])
                        raw = {"images": image_status, **raw}
                    out = evidence.project(raw, offset, ROUND_CHARS // min(len(calls), CALLS_PER_ROUND))
                    if not out.get("deferred"):
                        completed_requests.add(json.dumps(args, sort_keys=True))
                result.tool_calls.append({"name": call.name, "arguments": args})
                await agent._emit("tool", "查阅本群新网", name=call.name, arguments=args, result=out)
                conv.append({"role": "tool", "name": call.name, "tool_call_id": call.id, "content": packed(out)})
            if pictures:
                conv.append({"role": "user", "content": pictures})
            finish_next = repeated == min(len(calls), CALLS_PER_ROUND)
        raise ValueError("新网召回达到配置轮数，未收到交付正文")


async def snapshot(store, fn, *args):
    # A cold full-group vector scan must not hold the connection that receives QQ messages.
    stop = Event()

    def read():
        db = sqlite3.connect(store.path.resolve().as_uri() + "?mode=ro", uri=True)
        try:
            db.row_factory = sqlite3.Row
            db.set_progress_handler(stop.is_set, 500)
            db.execute("PRAGMA query_only=ON")
            db.execute("BEGIN")
            return fn(SimpleNamespace(db=db, umo=store.umo), *args)
        finally:
            db.close()

    async with store._read_gate:
        task = asyncio.create_task(asyncio.to_thread(read))
        try:
            return await asyncio.shield(task)
        except asyncio.CancelledError:
            stop.set()
            try:
                await asyncio.shield(task)
            except sqlite3.OperationalError:
                pass
            raise
