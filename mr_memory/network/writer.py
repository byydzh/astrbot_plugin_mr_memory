"""Scheduled, checkpointed L0 extraction followed by semantic integration of the same cohort."""

import asyncio
import hashlib
import json
import time

from ..agent import _add_usage
from ..provider_transport import finish_reason
from ..trace import RunTrace
from ..schedule import work_window
from .storage import opened, parse_plan
from .base import packed
from .consolidation import EXTRACT, SYSTEM, extract_ops, invalid_items, raw_packet, semantic_ops
from .live import raw_view
from .support import migrate
from .reflection import reflect, recall_evidence
from .integration import StaleMaterial, bundle, candidates, material_state, nearest_old
from .recall import snapshot


def extraction_key(digests):
    return "live-" + hashlib.sha256(packed(list(digests.items())).encode()).hexdigest()[:20]


def transaction(store, fn, *args):
    with store._lock:
        net = opened(store.db)
        with net.db:
            return fn(net, store, *args)


def plan(net, store, force, config):
    db = net.db
    window = work_window(config)
    if not force and not window["open"]:
        return {"status": "deferred", "reason": "waiting_window"}
    cutoff = None if force else window.get("window_start")
    bound, cutoff_params = (" AND m.sent_at<?", (cutoff,)) if cutoff is not None else ("", ())
    migrate(db)
    work = db.execute("SELECT horizon,started FROM network_work").fetchone()
    if not work:
        count, oldest, horizon = db.execute(
            f"""SELECT count(*),min(m.sent_at),max(m.id) FROM messages m JOIN message_processing p
            ON m.id=p.message_id WHERE m.is_deleted=0 AND p.status<>'DISTILLED'{bound}""",
            cutoff_params,
        ).fetchone()
        if not count:
            return {"status": "idle", "reason": "没有待整理消息"}
        if (
            not force
            and count < config["auto_distillation_min_pending"]
            and time.time() - oldest < config["maintenance_interval_seconds"]
        ):
            return {"status": "waiting", "reason": "等待积累材料"}
        started = int(time.time())
        db.execute("INSERT INTO network_work VALUES(1,?,?)", (horizon, started))
    else:
        horizon, started = work
    # A failed receipt must not monopolise later work. Resume intact inputs
    # first, including messages arriving after a failed night's horizon,
    # while never pulling in messages sent after the current window started.
    if work and db.execute("""SELECT 1 FROM message_processing p JOIN messages m ON m.id=p.message_id
                               WHERE p.status='FAILED' AND NOT m.is_deleted AND m.id<=? LIMIT 1""",
                           (horizon,)).fetchone():
        latest = db.execute(
            f"SELECT max(id) FROM messages m WHERE m.is_deleted=0{bound}",
            cutoff_params,
        ).fetchone()[0]
        if latest and latest > horizon:
            horizon = latest
            db.execute("UPDATE network_work SET horizon=?", (horizon,))
    rows = db.execute(
        """SELECT m.*,
          CASE WHEN p.status='FAILED' THEN p.attempts ELSE 0 END AS failures,
          unixepoch(p.updated_at) AS last_try,p.last_error
       FROM messages m JOIN message_processing p ON m.id=p.message_id
       LEFT JOIN network_inputs i ON i.message_id=m.id AND i.digest=m.content_sha256 WHERE m.id<=? AND m.is_deleted=0
       AND i.message_id IS NULL AND p.status<>'DISTILLED'
       ORDER BY failures,p.status='FAILED',m.sent_at,m.id LIMIT ?""",
        (horizon, config["distillation_max_messages"]),
    ).fetchall()
    source = db.execute("""SELECT i.run_id,max(CASE WHEN m.status='FAILED' THEN m.attempts ELSE 0 END) failures,
        max(unixepoch(m.updated_at)) last_try,max(m.last_error) last_error FROM network_inputs i
        LEFT JOIN message_processing m USING(message_id)
        GROUP BY i.run_id ORDER BY failures,i.run_id LIMIT 1""").fetchone()
    extract = bool(rows) and (not source or rows[0]["failures"] <= source["failures"])
    first = rows[0] if extract else source
    if first and first["failures"] and not force:
        # Only the same failing work waits. Fresh batches go first, and a
        # manual retry after fixing the provider is always immediately eligible.
        retry_at = first["last_try"] + first["failures"] * float(config.get("background_interval_seconds", 60))
        if time.time() < retry_at:
            return {"status": "error", "reason": first["last_error"], "next_start": retry_at}
    if extract:
        rows = [row for row in rows if row["failures"] == first["failures"]]
        ids = {row["id"]: row["content_sha256"] for row in rows}
        key = extraction_key(ids)
        return dict(
            phase="extract",
            key=key,
            rows=[
                raw_view(store, r)
                for r in rows
                if not db.execute(
                    "SELECT 1 FROM message_relations WHERE source_message_id=? AND relation='SAME_DELIVERY'",
                    (r["id"],),
                ).fetchone()
            ],
            digests=ids,
            at=started,
            horizon=horizon,
        )
    # Each extraction settles independently, including partially finished old nights.
    run_id = source[0] if source else None
    digests = dict(db.execute("SELECT message_id,digest FROM network_inputs WHERE run_id=?", (run_id,)))
    ids = db.execute("""SELECT p.id,b.receipt FROM network_l1_pending p LEFT JOIN batch b ON b.k=p.day
                         WHERE p.run_id=? ORDER BY p.rowid""", (run_id,)).fetchall()
    raw = {}
    ops = []
    locators = {}
    for k, receipt in ids:
        z = net.read(k)
        if not z or z["status"] != "ACTIVE":
            db.execute("DELETE FROM network_l1_pending WHERE id=?", (k,))
            continue
        if receipt not in locators:
            locators[receipt] = json.loads(receipt or "{}").get("locators", {})
        meta = locators[receipt].get(k, {})
        basis = [
            r[0] for r in db.execute("SELECT dst FROM edge WHERE src=? AND rel='source' ORDER BY dst", (k,))
        ]
        for addr in basis:
            if addr in raw:
                continue
            row = db.execute(
                "SELECT * FROM messages WHERE id=? AND is_deleted=0", (int(addr[10:]),)
            ).fetchone()
            if row:
                raw[addr] = raw_view(store, row)
        ops.append(
            dict(
                id=k,
                kind=z["kind"],
                revision=z["revision"],
                cues=meta.get("cues", [z["body"]]),
                runs=meta.get("runs", []),
                cohort=f"delta:integrate-{horizon}-{started}-",
                replies=[raw[a]["reply"] for a in basis if a in raw and raw[a]["reply"]],
                subjects=z["subjects"],
                text=z["body"],
                basis=[a for a in basis if a in raw],
            )
        )
    return dict(
        phase="integration",
        key=f"integrate-{horizon}-{started}-{run_id}",
        at=started,
        horizon=horizon,
        rows=raw,
        ops=ops,
        traces=recall_evidence(store, ops, horizon),
        digests=digests,
        source_run=run_id,
    )


def capture_edges(db):
    db.execute("CREATE TEMP TABLE IF NOT EXISTS mr_changed_edges(src,dst,rel,old,new)")
    db.execute("DELETE FROM mr_changed_edges")
    # Only this group connection sees TEMP triggers, and only during its graph write.
    for name, action, fields in (
        ("added", "INSERT", "new.src,new.dst,new.rel,NULL,new.active"),
        ("removed", "DELETE", "old.src,old.dst,old.rel,old.active,NULL"),
        ("updated", "UPDATE OF active", "new.src,new.dst,new.rel,old.active,new.active"),
    ):
        db.execute(f"""CREATE TEMP TRIGGER mr_net_{name} AFTER {action} ON main.edge
              BEGIN INSERT INTO mr_changed_edges VALUES({fields}); END""")


def write(net, store, p, ops, visible, vectors, run):
    db = net.db
    phase = p["phase"]
    if phase == "extract":
        for mid, digest in p["digests"].items():
            r = db.execute("SELECT content_sha256,is_deleted FROM messages WHERE id=?", (mid,)).fetchone()
            if not r or tuple(r) != (digest, 0):
                raise StaleMaterial("材料在本次调用中发生变更，须重读")
        if db.execute("""SELECT 1 FROM message_relations
                         WHERE relation='SAME_DELIVERY'
                         AND source_message_id IN (SELECT value FROM json_each(?)) LIMIT 1""",
                      (packed([int(r["id"][10:]) for r in p["rows"]]),)).fetchone():
            raise StaleMaterial("生成消息已有送达原文，须按合并后的地址重读")
    else:
        if visible and material_state(db, p["material"][0]) != p["material"]:
            raise StaleMaterial("本轮读到的依据或成员绑定已改变，须重读")
    ops["vectors"] = vectors
    for op in ops["changes"]:
        for uid in op.get("subjects", []):
            if not db.execute("SELECT 1 FROM network_account WHERE token=?", (uid,)).fetchone():
                raise ValueError("主体不在本群账户表：" + str(uid)[:40])
    capture_edges(db)
    prior = [net.read(op["id"]) for op in ops["changes"]]
    rec = net.apply(p["key"], p["at"], p["rows"] if phase == "extract" else [], visible, ops)
    edits = [e["id"] for e in rec["edits"]]
    aliases = {op["id"]: k for op, k in zip(ops["changes"], edits)}
    if phase == "extract":
        rec["locators"] = {
            k: {"cues": op["cues"], "runs": op["runs"]} for k, op in zip(edits, ops["changes"], strict=True)
        }
        db.execute("UPDATE batch SET receipt=? WHERE k=?", (packed(rec), p["key"]))
    changes = [
        {
            "address": k,
            "before": before["body"] if before else None,
            "after": net.read(k)["body"],
            "before_node": before,
            "after_node": net.read(k),
            "basis_addresses": [aliases.get(b, b) for b in op["basis"]],
        }
        for k, before, op in zip(edits, prior, ops["changes"], strict=True)
    ]
    for k in rec.get("retired", []):
        after = net.read(k)
        before = json.loads(
            db.execute(
                "SELECT previous FROM change WHERE id=? AND revision=?", (k, after["revision"])
            ).fetchone()[0]
        )
        changes.append(
            dict(
                address=k,
                before=before["body"],
                after=after["body"],
                before_node=before,
                after_node=after,
                basis_addresses=[],
            )
        )
    edges = {}
    for a, b, r, old, new in db.execute("SELECT * FROM mr_changed_edges ORDER BY rowid"):
        init = edges.get((a, b, r), (old, None))[0]
        edges[a, b, r] = (init, new)
    diff = {
        "changes": changes,
        "edges": [
            {
                "source": a,
                "target": b,
                "relation": r,
                "action": (
                    "added"
                    if old is None
                    else "removed"
                    if new is None
                    else "activated"
                    if new
                    else "deactivated"
                ),
                "active_before": old,
                "active_after": new,
            }
            for (a, b, r), (old, new) in edges.items()
            if old != new
        ],
    }
    for name in ("added", "removed", "updated"):
        db.execute("DROP TRIGGER temp.mr_net_" + name)
    db.execute("INSERT INTO mr_network_run_changes VALUES(?,?)", (run, packed(diff)))
    if phase == "extract":
        # If a pending episode's original was edited, keep it with the new
        # extraction for comparison. Replacing its sole input would orphan it.
        db.execute("""UPDATE network_l1_pending SET run_id=? WHERE id IN (
                       SELECT e.src FROM json_each(?) q JOIN network_inputs i ON i.message_id=q.value
                       JOIN edge e ON e.dst='E|message:'||i.message_id AND e.rel='source')""",
                   (run, packed(list(p["digests"]))))
        db.executemany(
            "INSERT OR REPLACE INTO network_inputs VALUES(?,?,?)",
            [(mid, d, run) for mid, d in p["digests"].items()],
        )
        db.executemany(
            "UPDATE mr_manual_items SET run_id=? WHERE message_id=?", [(run, mid) for mid in p["digests"]]
        )
        db.executemany(
            "UPDATE message_processing SET status='PROCESSING',last_error='',attempts=0 WHERE message_id=?",
            [(mid,) for mid in p["digests"]],
        )
        db.executemany(
            "INSERT OR REPLACE INTO network_l1_pending VALUES(?,?,?)",
            [
                (k, run, p["key"])
                for k, op in zip(edits, ops["changes"], strict=True)
                if op["cues"] or op["runs"]
            ],
        )
    else:
        db.executemany("DELETE FROM network_l1_pending WHERE id=?", [(op["id"],) for op in p["ops"]])
        source = p["source_run"]
        if db.execute("SELECT 1 FROM network_l1_pending WHERE run_id=?", (source,)).fetchone():
            db.execute("""UPDATE message_processing SET attempts=0 WHERE message_id IN
                          (SELECT message_id FROM network_inputs WHERE run_id=?)""", (source,))
            return len(edits)
        db.execute(
            """INSERT OR REPLACE INTO network_consumed SELECT i.message_id,i.digest,? FROM network_inputs i
               JOIN message_processing p ON p.message_id=i.message_id AND p.content_sha256=i.digest
               JOIN messages m ON m.id=i.message_id AND m.is_deleted=0 WHERE i.run_id=?""",
            (run, source),
        )
        settled = """SELECT i.message_id FROM network_inputs i JOIN network_consumed c USING(message_id)
                     WHERE i.run_id=? AND c.run_id=? AND i.digest=c.digest"""
        db.execute(f"""UPDATE message_processing SET status='DISTILLED',distilled_at=unixepoch(),last_error='',attempts=0
                   WHERE message_id IN ({settled})""", (source, run))
        db.execute(f"""INSERT OR IGNORE INTO mr_manual_run_history SELECT message_id,run_id FROM mr_manual_items
                   WHERE run_id IS NOT NULL AND message_id IN ({settled})""", (source, run))
        db.execute(f"UPDATE mr_manual_items SET run_id=? WHERE message_id IN ({settled})", (run, source, run))
        db.execute("DELETE FROM network_inputs WHERE run_id=?", (source,))
        if not db.execute("SELECT 1 FROM network_inputs LIMIT 1").fetchone():
            db.execute("DELETE FROM network_work")
    return len(edits)


def attempt(net, store, p, run, state, reason=""):
    db = net.db
    for mid, digest in p["digests"].items():
        db.execute(
            """UPDATE message_processing SET status=?,last_error=?,attempts=attempts+?,updated_at=CURRENT_TIMESTAMP
               WHERE message_id=? AND content_sha256=? AND status<>'DISTILLED'""",
            (state, reason, state == "FAILED", mid, digest),
        )
        db.execute(
            """INSERT OR IGNORE INTO mr_manual_run_history SELECT message_id,run_id FROM mr_manual_items
                    WHERE message_id=? AND run_id IS NOT NULL""",
            (mid,),
        )
        db.execute("UPDATE mr_manual_items SET run_id=? WHERE message_id=?", (run, mid))


async def encode(emb, texts):
    # A transport or vector error cannot be corrected by another paid generation.
    try:
        return await emb.texts(texts)
    except (KeyError, TypeError, ValueError) as exc:
        raise RuntimeError("整理结果向量编码失败") from exc


async def inspect_material(store, emb, requested, ids, packet, previous):
    if not isinstance(requested, list) or not all(isinstance(k, str) and k.strip() for k in requested):
        raise ValueError("inspect 应为非空地址或语境的数组")
    originals = {f"E{mid}": f"E|message:{mid}" for row in packet["更多原话号(用E加数字查阅)"].values() for mid in row}
    opened = dict.fromkeys(previous)
    for query in dict.fromkeys(k.strip() for k in requested):
        addr = ids.get(query) or originals.get(query)
        if addr:
            opened[addr] = None
        else:
            try:
                vector = await emb.query(query)
            except (KeyError, TypeError, ValueError) as exc:
                raise RuntimeError("查旧语境向量编码失败") from exc
            opened.update(dict.fromkeys(await snapshot(store, nearest_old, vector, set(opened))))
    return list(opened)


def request_size(prompt, conv):
    return len(packed([{"role": "system", "content": prompt}, *conv]).encode())


async def prepare_input(store, p, matches, capacity):
    """Keep the extraction together unless even a fresh allowance cannot hold it."""
    extracting = p["phase"] == "extract"
    field, prompt = ("rows", EXTRACT) if extracting else ("ops", SYSTEM)
    items = p[field]
    count = len(items)
    while count:
        part = items[:count]
        if extracting:
            history = await asyncio.to_thread(transaction, store, lambda net, s: reflect(s, {**p, "rows": part}))
            inp = raw_packet(part)
            if history:
                inp["白天调用"] = history
            ids = {}
        else:
            inp, ids, p["material"] = await snapshot(store, bundle, part, matches, p["traces"])
            history = {}
        size = request_size(prompt, [{"role": "user", "content": packed(inp)}])
        if capacity <= 0 or size < capacity or count == 1:
            p[field] = part
            if extracting and count < len(items):
                # Include coalesced delivery receipts before the first deferred row.
                deferred = int(items[count]["id"][10:])
                keep = list(p["digests"])
                p["digests"] = {k: p["digests"][k] for k in keep[:keep.index(deferred)]}
                p["key"] = extraction_key(p["digests"])
            if not extracting:
                p["key"] += "-" + hashlib.sha256(packed([op["id"] for op in part]).encode()).hexdigest()[:16]
            return prompt, inp, ids, history
        count = max(1, count * (capacity - 1) // size)
    return prompt, None, {}, {}


async def consolidate(plugin, store, force):
    p = await asyncio.to_thread(transaction, store, plan, force, plugin.config)
    if "phase" not in p:
        return p
    budget = plugin.config["private_daily_token_budget"]
    if budget > 0 and (p["rows"] or p.get("ops")):
        if await asyncio.to_thread(store.usage_total, "background") >= budget:
            return {"status": "budget_exhausted", "reason": "budget_exhausted"}
    agent = plugin.agent(store, background=True)
    emb = plugin.embedder
    if emb is None or not plugin.config["embedding_enabled"]:
        raise RuntimeError("四区整理需要启用当前群的向量编码器")
    phase = p["phase"]
    await asyncio.to_thread(store.bind_network_space, emb.model_id, emb.dimensions)
    matches = {}
    if p.get("ops"):
        cues = [op["cues"] or [op["text"]] for op in p["ops"]]
        texts = list(dict.fromkeys(text for row in cues for text in row))
        encoded = dict(zip(texts, await emb.texts(texts), strict=True))
        queries = [[encoded[t] for t in row] for row in cues]
        matches = await snapshot(store, lambda s: candidates(s.db, p["ops"], queries, p["traces"]))
    prompt, inp, ids, history = await prepare_input(store, p, matches, budget)
    visible = list(ids.values())
    trace = RunTrace(store, "background", time.time(), {"phase": phase, "network": "plan_d"})
    await trace.start()
    if trace.id is None:
        raise RuntimeError("未能建立整理收据")
    agent.trace = trace
    result = {"phase": phase, "network": "plan_d", "run_id": trace.id, "status": "error"}
    started = False
    try:
        conv = [{"role": "user", "content": packed(inp)}]
        await trace.emit(
            "input",
            "读取本群待整理材料",
            phase_name=phase,
            source_ids=list(p.get("digests", {})),
            opened=visible,
            incoming=[x["id"] for x in p.get("ops", ())],
            packet_chars=len(packed(inp)) if inp else 0,
        )
        total = result["usage"] = {}
        extra, repair = [], None
        pending_items, repair_indices = [], {}
        i = 0
        truncated_at = 0
        while True:
            i += 1
            ops = {"changes": [], "edges": []}
            if inp is not None:
                used = await asyncio.to_thread(store.usage_total, "background")
                # A budget is shared across calls. Shrink this request to the remaining
                # allowance, rather than requiring room for a full configured maximum.
                input_bytes = request_size(prompt, conv)
                room = min(agent.max_output_tokens, budget - used - input_bytes) if budget > 0 else agent.max_output_tokens
                if room <= truncated_at:
                    result.update(status="budget_exhausted", reason="budget_exhausted")
                elif not force and not work_window(plugin.config)["open"]:
                    result.update(status="deferred", reason="waiting_window")
                if result["status"] in ("budget_exhausted", "deferred"):
                    if started:
                        await asyncio.to_thread(transaction, store, attempt, p, trace.id, "PENDING", result["reason"])
                    return result
                # Size the first response from the material actually being rewritten.
                # An expanded lookup adds context, not a second copy of the work.
                material = p["rows"] if phase == "extract" else p["ops"]
                initial = len(prompt.encode()) + len(packed(material))
                limit = min(room, max(initial, truncated_at * 2))
                reserve = limit + input_bytes
                if not started:
                    await asyncio.to_thread(transaction, store, attempt, p, trace.id, "PROCESSING")
                    started = True
                claim = await asyncio.to_thread(store.reserve_usage, "background", reserve)
                async with asyncio.timeout(agent.timeout_seconds):
                    answer = await agent._model_turn(
                        conv,
                        prompt,
                        None,
                        i,
                        max_output_tokens=limit,
                        response_format={"type": "json_object"},
                    )
                use = {}
                _add_usage(use, answer)
                if sum(use.values()):
                    await asyncio.to_thread(store.settle_usage, claim, sum(use.values()))
                for k, v in use.items():
                    total[k] = total.get(k, 0) + v
                if finish_reason(answer) == "length":
                    if limit >= room:
                        raise ValueError("整理输出被截断，未写入。请检查模型与本群剩余额度")
                    truncated_at = limit
                    continue
                truncated_at = 0
            try:
                if inp is not None:
                    obj = parse_plan(answer.completion_text or "")
                    if phase == "integration" and obj.get("inspect"):
                        requested = obj["inspect"]
                        expanded = await inspect_material(store, emb, requested, ids, inp, extra)
                        if expanded == extra:
                            raise ValueError("这次查旧没有新依据，按已有材料提交或标明未决")
                        extra = expanded
                        inp, ids, p["material"] = await snapshot(store, bundle, p["ops"], matches, p["traces"], extra)
                        repair = None
                        visible = list(ids.values())
                        conv = [{"role": "user", "content": packed(inp)}]
                        prompt = SYSTEM + "\n已附查旧结果。已有材料够用就直接提交，允许未决。"
                        await trace.emit("inspect", "按请求查旧", requested=requested,
                                         opened=[ids[name] for name in inp["查旧补充"]])
                        continue
                    if phase == "extract":
                        # Retain every previously valid row in memory until the whole
                        # batch validates. Only ask to regenerate the malformed rows.
                        if not isinstance(obj["items"], list):
                            raise ValueError("items 须为数组")
                        if repair_indices:
                            if len(repair_indices) != len(obj["items"]):
                                raise ValueError("应逐项纠正，数量不符")
                            for idx, item in zip(repair_indices, obj["items"], strict=True):
                                pending_items[idx] = item
                        else:
                            pending_items = obj["items"]
                        repair_indices = invalid_items(pending_items, p["rows"], history)
                        if repair_indices:
                            raise ValueError("提取项格式不符")
                        ops = extract_ops({"items": pending_items}, p["rows"])
                    else:
                        ops = semantic_ops(obj, ids)
                    if phase == "integration" and obj.get("unresolved"):
                        result["unresolved"] = obj["unresolved"]
                texts = [op["text"] for op in ops["changes"]]
                values = await encode(emb, texts) if texts else []
                count = await asyncio.to_thread(transaction, store, write, p, ops, visible, values, trace.id)
                result.update(status="completed", written_count=count, usage=total)
                return result
            except (KeyError, TypeError, ValueError) as exc:
                # A changed prompt can repair malformed output. Repeating an
                # unsuccessful repair without resolving any item buys no progress.
                if inp is None or (repair is not None and len(repair_indices) >= repair):
                    raise
                repair = len(repair_indices)
                if phase == "integration":
                    conv = [{"role": "user", "content": packed(inp)}]
                    prompt = SYSTEM + "\n上次未提交，请修正：" + str(exc)[:200]
                    continue
                if repair_indices:
                    broken = [[pending_items[k], err] for k, err in repair_indices.items()]
                    prompt = EXTRACT + "\n本次仅按顺序逐一修正所列错误项，保留原话序号，返回等长 items 数组。"
                    conv = [{"role": "user", "content": packed(inp)}, {"role": "user", "content": packed(broken)}]
                else:
                    prompt = EXTRACT + "\n上次未提交，请直接给出修正后的紧凑完整操作。" + str(exc)[:250]
    except BaseException as exc:
        result.update(reason=type(exc).__name__)
        if started:
            state = "PENDING" if isinstance(exc, asyncio.CancelledError) else "FAILED"
            await asyncio.to_thread(transaction, store, attempt, p, trace.id, state, result["reason"])
        raise
    finally:
        await trace.finish(result)
