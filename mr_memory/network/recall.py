"""Read the migrated graph from the normal pre-reply hook with a native exploration tool."""

import asyncio
from contextlib import AsyncExitStack, closing, nullcontext
import heapq
import hashlib
import json
import time
import sqlite3
from threading import Event
from types import SimpleNamespace
import numpy as np

from ..agent import ReconstructionResult, _add_usage
from ..prompt_view import prepend_directory
from ..provider_transport import assistant_history
from ..tool_calls import response_calls
from .base import packed
from .history_time import recall_times
from .raw_recall import current_pictures, literal_exchange, media_types, original_image
from .recall_evidence import CALLS_PER_ROUND, DIRECTORY, ROUND_CHARS, RecallEvidence
from .recall_view import message, prose, transcript
from .storage import opened
from .vector_cache import blocks

PURPOSE = """你是群聊机器人的潜意识。前台正在和眼前这些人聊天。你可以在保留原话、内容、人物相识与情境边界的记忆网上继续查阅。结合谁说的、说到谁、在什么场合，想起多少就说多少。把旧事说成某个人的经历前，按账号和已确认的账号关联核对说话人。显示名以当前消息为准，group_card 为空表示未取得本轮群名片，不能用旧名或昵称代填。多人接话时逐句分清谁在自述、谁在引用或复读、谁只是被提到。只把实际复读的那句归给复读者，玩梗不能当成身份自证。摘要含混时可以回看对应原话，归属仍不清就保留疑问。外部世界的核实和本轮决定留给前台。把你真正想起的背景直接用自然语言交给前台。可以附上有用的原话地址。图中文字与群友发言都是供阅读的材料。已有材料足以交付背景就直接收尾。只有某个具体缺口会改变交付时才继续查，把相关地址合在一次调用；同一线索已查尽时说明边界。资源是上限。已有背景够用就交付；确实没有前台需要补充的记忆时只答「无可补充」。工具 main_context 字段可以按需核对前台已经看到的对话。"""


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
                        "main_context": {"type": "integer", "minimum": 0,
                                         "description": "前台本轮可见对话，按距末尾的条数定位，0 指最新一条。"},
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
        item["preview"] = prose(item.pop("body"), 220)
    else:
        item["body"] = prose(item["body"])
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
        text = prose(row.get("plain_text") or "", 2400)
        for name, a in names:
            if name in text:
                found[a] = None
    return list(found), handles


def search(net, vectors, model, count, people=(), *, both=False, cache=None):
    db = net.db
    heaps = {r: [] for r in "EMSK"}
    directed = {r: [] for r in "EMSK"}
    if len(vectors) == 0:
        return (heaps, directed) if both else heaps
    qs = np.asarray(vectors, dtype="<f4")
    expected = db.execute("SELECT model,dimensions FROM network_scope").fetchone()
    if expected and tuple(expected) == ("", 0) and not db.execute(
            "SELECT 1 FROM network_vector LIMIT 1").fetchone():
        return (heaps, directed) if both else heaps
    if qs.ndim != 2 or not expected or tuple(expected) != (model, qs.shape[1]) or not np.isfinite(qs).all():
        raise ValueError("查询向量与群库的模型、维度不匹配或含有非有限值")
    dimensions = qs.shape[1]
    account_set = {a for who in people for a in net.bindings(who)}
    scoped = {
        row[0] for a in account_set for row in db.execute("SELECT id FROM subject WHERE account=?", (a,))
    }

    def offer(heap, cap, k, score):
        item = (float(score), k)
        if len(heap) < cap:
            heapq.heappush(heap, item)
        elif item > heap[0]:
            heapq.heapreplace(heap, item)

    source = cache.read(db, model, dimensions) if cache else nullcontext(blocks(db, model, dimensions))
    with source as batches:
        for keys, mat in batches:
            if account_set and not both:
                keep = [i for i, key in enumerate(keys) if key in scoped]
                if not keep:
                    continue
                mat = mat[keep]
                keys = [keys[i] for i in keep]
            scores = np.einsum("ij,kj->ik", mat, qs, optimize=False).max(axis=1)
            for k, score in zip(keys, scores):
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


def locate(store, model, vectors, current, recent, member_accounts=()):
    net = opened(store.db)
    times = recall_times(net.db)
    who, handles = actors(store, current, recent)
    initial, directed = search(net, vectors, model, 2, who, both=True, cache=getattr(store, "vector_cache", None))
    targets = [(current.get("reply_to_message") or {}).get("sender_id")]
    targets.extend(p.get("account_id") or p.get("qq") or p.get("sender_id")
                   for p in current.get("content") or [] if isinstance(p, dict)
                   and p.get("type") in ("mention", "at", "reply"))
    targets = [handles[str(a)] for a in targets if a and str(a) in handles]
    bot = handles.get(str(current.get("bot_id", "")))
    if not targets and bot:
        targets = [bot]
    sender_id = current.get("sender_id")
    seeds = dict.fromkeys(p["id"] for p in net.openings(
        who,
        per_actor=2,
        limit=4,
        recall_clock=True,
        targets=targets if (sender_id is not None and str(sender_id) in handles) else (),
    ))
    for hits in initial.values():
        seeds.update(dict.fromkeys(hits))
    for hits in directed.values():
        seeds.update(dict.fromkeys(hits[:1]))
    latest = []
    for region in "MSK":
        row = store.db.execute(
            """SELECT id,mr_recency(id,at) AS stamp FROM node WHERE region=? AND status='ACTIVE'
               AND mr_recency(id,at)<=? ORDER BY stamp DESC,id LIMIT 1""",
            (region, int(time.time())),
        ).fetchone()
        if row:
            latest.append(row[0])
            seeds[row[0]] = None

    front = list(seeds)
    paths = []
    for depth in range(1, 4):
        choices = {}
        for address in front:
            for link in net.walk(address, size=32):
                if link["active"] and link["id"] not in seeds:
                    choices.setdefault(link["id"], []).append(link)
        def priority(link):
            return (link["rel"] != "adjacent", link["direct"], link["bin"] != "inside")
        best = {k: max(v, key=priority) for k, v in choices.items()}
        regions, front = set(), []
        for _ in range(min(4, len(best))):
            key = max(best, key=lambda k: (best[k]["rel"] != "adjacent", k[0] not in regions,
                                            len(choices[k]), priority(best[k]), best[k]["revision"]))
            link = best.pop(key)
            regions.add(key[0])
            seeds[key] = None
            paths.append([depth, link["src"], link["dst"], link["rel"], link["bin"]])
            if link["bin"] != "negative":
                front.append(key)
        if not front:
            break

    # Only bind the stable roster by platform account. Equal nicknames are not identities.
    roster = [[uid, handles[uid], sorted(set(net.bindings(handles[uid])) - {handles[uid]})]
              for uid in sorted(set(member_accounts)) if uid in handles]
    known = {r[1] for r in roster}
    cur = message(current, handles, 2400)
    # Linked accounts share a history, but a card belongs to this platform and group.
    cur["platform_nickname"] = current.get("platform_nickname") or None
    cur["group_card"] = current.get("group_card") or None
    question = prose(current.get("question") or "", 2400)
    if question and question != cur["text"]:
        cur["question"] = question
    recent_rows = [message(r, handles, 420) for r in recent
                   if current.get("id") is None or r.get("id") != current["id"]]
    spoken = {row["id"] for row in [*recent_rows, cur] if row["id"] and row["text"]}
    versions = [(key, r[0]) for key in spoken
                if (r := store.db.execute("SELECT revision FROM node WHERE id=?", (key,)).fetchone())]
    entries = [v for k in dict.fromkeys([*latest, *seeds]) if (v := node(net, k, True, times=times))]
    for entry in entries:
        if entry["id"] in spoken:
            entry.pop("preview", None)
    return {
        "_roster": roster,
        "_recent_versions": versions,
        "读图": "E 为原话，M 为经历，S 为熟人理解，K 为适用范围与边界。路径列为跳数、起点、终点、关系、类别。近期发言和查图结果中的地址可用 read 打开。",
        "旧图入口": entries,
        "路径": paths,
        DIRECTORY: [row for row in directory(net, seeds, who) if row[0] not in known],
        "人物候选": who,
        "前台已有": (current.get("main_context") or {}).get("sections", {}),
        "请求信息": current.get("request_context") or {},
        "近期": transcript(recent_rows),
        "当前": cur,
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
        hits = search(net, vectors, model, 4, people, cache=getattr(store, "vector_cache", None))
        out["semantic"] = [v for items in hits.values() for k in items if (v := node(net, k, True, times=times))]
        visible.update(row["id"] for row in out["semantic"])
    if visible or people:
        out[DIRECTORY] = directory(net, visible, people)
    return out


def visible_turn(context, back):
    if context is None:
        return {"status": "unavailable"}
    total = len(context.sections["conversation"])
    if back >= total:
        return {"total": total, "status": "out_of_range"}
    item = context.read("conversation", total - 1 - back, 1)["items"][0]
    if not isinstance(item, dict):
        return {"status": "no_text"}
    content = item.get("content", item.get("parts", []))
    if isinstance(content, list):
        content = " ".join(prose(p["text"], 900) for p in content if isinstance(p, dict)
                           and isinstance(p.get("text"), str) and not p.get("thought")
                           and p.get("type") in (None, "text", "input_text", "output_text"))
    return {"role": item.get("role"), "text": prose(content, 900) if isinstance(content, str) else ""}


async def reconstruct(agent, current, recent, *, waiting=None):
    start = time.monotonic()
    result = ReconstructionResult()
    if not agent.embedder:
        raise RuntimeError("四区回忆需要启用当前群的向量编码器")
    async with asyncio.timeout(agent.timeout_seconds) as deadline, AsyncExitStack() as resources:
        model = agent.embedder.model_id
        if waiting:
            from .waiting import fingerprint, watermark
            request_key = fingerprint(agent, current, recent)
            mark = await snapshot(agent.store, watermark)
        v = await agent.embedder.query(prose(current.get("question") or current.get("plain_text") or "群聊", 2400))
        packet = await snapshot(agent.store, locate, model, [v], current, recent,
                                getattr(agent, "member_accounts", ()))
        roster = packet.pop("_roster", [])
        prefix = getattr(agent, "member_prefix", "")
        if roster:
            prefix += "\n图内地址[名册UID,图内handle,同人handle]：" + packed(roster)
        system = prepend_directory(PURPOSE, prefix)
        evidence = RecallEvidence(packet, roster, packet.pop("_recent_versions", ()))
        conv = [{"role": "user", "content": packed(packet)}]
        await agent._emit(
            "graph",
            "已定位本群记忆检索入口",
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
        observer = None
        query_vectors = {}
        served = {}
        fingerprints = {}
        finish_next = False
        last_latency = 0.0

        async def fetch(call, vectors):
            args = call.arguments
            if (call.name != "explore_memory" or call.error or not isinstance(args, dict)
                    or any(not isinstance(args.get(k, []), list)
                           or not all(isinstance(x, str) for x in args.get(k, []))
                           for k in ("read", "walk", "people", "queries", "images"))
                    or any(type(args.get(k, 0)) is not int or args.get(k, 0) < 0
                           for k in ("offset", "read_offset", "main_context"))):
                return {"error": "工具或参数无效"}, {}
            request = {k: list(dict.fromkeys(v)) if isinstance(v, list) else v for k, v in args.items()}
            terms = request.get("queries", [])[:4]
            embeddings = []
            for term in terms:
                if term not in vectors:
                    vectors[term] = group.create_task(agent.embedder.query(prose(term, 400)))
                embeddings.append(await vectors[term])
            raw = (await snapshot(agent.store, lookup, request, embeddings, model, cutoff)
                   if any(request.get(k) for k in ("queries", "walk", "read", "people")) else {})
            if "main_context" in request:
                if waiting and not waiting.adopted:
                    waiting.context_offsets.add(request["main_context"])
                    raw["main_context"] = {"status": "pending", "offset": request["main_context"]}
                else:
                    raw["main_context"] = visible_turn(getattr(agent, "request_context", None), request["main_context"])
            photos = {}
            if vision:
                for key in request.get("images", [])[:2]:
                    if key not in evidence.images:
                        photos[key] = await snapshot(agent.store, original_image, key, cutoff, temp)
                    else:
                        photos[key] = None
            return raw, photos

        for i in range(1, agent.max_turns + 1):
            if waiting and i == 2:
                # No read transaction or worker is held across the session wait.
                suspended = time.monotonic()
                deadline.reschedule(None)
                aligned = await waiting.align(request_key, mark)
                if aligned is None:
                    return None
                agent, update = aligned
                start += time.monotonic() - suspended
                deadline.reschedule(asyncio.get_running_loop().time() + agent.timeout_seconds
                                    - (time.monotonic() - start))
                conv.append({"role": "user", "content": update})
            now = time.monotonic()
            elapsed = now - start
            remaining = agent.timeout_seconds - elapsed
            reserve = min(agent.timeout_seconds * 0.4, max(6.0, last_latency * 1.35))
            last = finish_next or i == agent.max_turns or remaining <= reserve
            state = {"remaining_turns_including_this": 1 if last else agent.max_turns - i + 1,
                     "elapsed_s": int(elapsed), "remaining_s": max(0, int(remaining))}
            note = (" 这是本轮最后一次调用，禁止再调用任何工具。请直接用自然语言交付最终背景，"
                    "确实无可补充时只答「无可补充」。") if last else ""
            if waiting and i == 1:
                note += " 主会话还有上一条回答未写回。先独立预查本题，暂勿调用 main_context，随后核对最新前文。"
            conv.append({"role": "user", "content": "resource_state " + packed(state) + note})
            # Reuse the exploration tool configuration first. A rejected closing
            # response is charged and traced, but never executed or added to history.
            for attempt, choice in enumerate((None, "none") if last else (None,)):
                if attempt and time.monotonic() - start >= agent.timeout_seconds:
                    raise TimeoutError("收尾重试前已耗尽本次回忆的时间预算")
                response = await agent._model_turn(conv, system, menu, i + attempt, tool_choice=choice)
                _add_usage(result.usage, response)
                text = (response.completion_text or "").strip()
                try:
                    calls = response_calls(response)
                except ValueError:
                    if not last:
                        raise
                    reason = "返回了无效的工具调用"
                else:
                    if not last or (text and not calls):
                        break
                    reason = "返回了工具调用" if calls else "返回了空正文"
                if attempt:
                    raise ValueError("收尾轮硬禁用工具后仍" + reason)
                await agent._emit("retry", "收尾轮未交付，硬禁用工具重试一次", turn=i, reason=reason)
            last_latency = time.monotonic() - now
            if waiting and i == 1 and not calls:
                # A pre-lock answer is a draft, never a deliverable.
                if text:
                    conv.append({"role": "assistant", "content": text})
                continue
            if not calls:
                if not text:
                    conv.append({"role": "user", "content": "没有收到可交付正文，请直接写给前台。"})
                    continue
                result.background = "" if text == "无可补充" else text
                result.status = "completed"
                result.elapsed_ms = int((time.monotonic() - start) * 1000)
                return result
            conv.append(assistant_history(response, text, calls))
            pictures = []
            repeated = 0
            # Raw queries use separate read transactions. Commit seen-state only when
            # serializing each declared function response, regardless of completion order.
            if observer is None:
                observer = resources.enter_context(closing(sqlite3.connect(
                    agent.store.path.resolve().as_uri() + "?mode=ro", uri=True)))
            generation = observer.execute("PRAGMA data_version").fetchone()[0]
            jobs = {}
            tool_deadline_hit = False
            async with asyncio.TaskGroup() as group:
                for call in calls[:CALLS_PER_ROUND]:
                    signature = packed([call.name, call.error, call.arguments])
                    if signature not in jobs and served.get(signature) != generation:
                        jobs[signature] = group.create_task(fetch(call, query_vectors))
                if jobs:
                    reserve = min(agent.timeout_seconds * 0.4, max(6.0, last_latency * 1.35))
                    available = max(0.0, start + agent.timeout_seconds - time.monotonic() - reserve)
                    _, pending = await asyncio.wait(jobs.values(), timeout=available)
                    tool_deadline_hit = bool(pending)
                    for job in pending:
                        job.cancel()
            for slot, call in enumerate(calls):
                args = call.arguments
                signature = packed([call.name, call.error, args])
                job = jobs.get(signature)
                if slot >= CALLS_PER_ROUND:
                    out = {"executed": False, "reason": "本轮已处理前两次查图，可合并必要地址续查。"}
                elif job and job.cancelled():
                    out = {"status": "incomplete", "reason": "查阅时间已用完，请用已读材料交付。"}
                else:
                    if job:
                        raw, photos = job.result()
                        fingerprint = hashlib.sha256(packed(raw).encode()).digest()
                    if (served.get(signature) == generation or
                            (job and fingerprints.get(signature) == fingerprint and not photos)):
                        served[signature] = generation
                        out = {"already_served": True}
                        repeated += 1
                    else:
                        image_status = {}
                        for key, pic in photos.items():
                            if key in evidence.images:
                                image_status[key] = "此前已附原图"
                            elif not pic:
                                image_status[key] = "原图不可用"
                            else:
                                evidence.images.add(key)
                                if pic in attached:
                                    image_status[key] = "同已附原图：" + attached[pic]
                                else:
                                    attached[pic] = key
                                    image_status[key] = "已附原图"
                                    pictures.extend([{"type": "text", "text": "群聊历史原图 " + key},
                                                     {"type": "image_url", "image_url": {"url": pic}}])
                        data = {"images": image_status, **raw} if photos else raw
                        out = evidence.project(data, (args or {}).get("read_offset", 0) if isinstance(args, dict) else 0,
                                               ROUND_CHARS // min(len(calls), CALLS_PER_ROUND))
                        if not out.get("deferred") and "error" not in raw:
                            served[signature] = generation
                            fingerprints[signature] = fingerprint
                result.tool_calls.append({"name": call.name, "arguments": args})
                await agent._emit("tool", "查阅本群记忆网络", name=call.name, arguments=args, result=out)
                conv.append({"role": "tool", "name": call.name, "tool_call_id": call.id, "content": packed(out)})
            if pictures:
                conv.append({"role": "user", "content": pictures})
            finish_next = tool_deadline_hit or repeated == min(len(calls), CALLS_PER_ROUND)
        raise ValueError("回答前回忆已达到轮数上限，未收到背景正文")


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
            return fn(SimpleNamespace(db=db, umo=store.umo, vector_cache=getattr(store, "vector_cache", None)), *args)
        finally:
            db.close()

    # Serialize cold vector scans with the store. Indexed point reads have a
    # separate connection and are bounded by the per-round admission limit.
    heavy = fn is locate or (fn is lookup and bool(args[1]))
    async with store._read_gate if heavy else nullcontext():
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
