"""Scheduled, checkpointed L0 extraction followed by semantic integration of the same cohort."""

import asyncio
import hashlib
import json
import time
import numpy as np

from ..agent import _add_usage
from ..trace import RunTrace
from ..schedule import work_window
from .storage import opened, parse_plan, upsert_vectors
from .base import packed
from .consolidation import EXTRACT, SYSTEM, extract_ops, invalid_items, raw_packet, semantic_ops
from .live import raw_view
from .support import migrate
from .reflection import reflect, recall_evidence
from .integration import bundle
from .recall import snapshot


class StaleMaterial(RuntimeError):
    """The next consolidation must reopen the changed evidence."""


def transaction(store, fn, *args):
    with store._lock:
        net = opened(store.db)
        with net.db:
            return fn(net, store, *args)


def plan(net, store, force, config):
    db = net.db
    if not force and not work_window(config)["open"]:
        return {"status": "deferred", "reason": "waiting_window"}
    migrate(db)
    work = db.execute("SELECT horizon,started FROM network_work").fetchone()
    if not work:
        count, oldest, horizon = db.execute(
            """SELECT count(*),min(m.sent_at),max(m.id) FROM messages m JOIN message_processing p
            ON m.id=p.message_id WHERE m.is_deleted=0 AND p.status<>'DISTILLED'"""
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
    rows = db.execute(
        """SELECT m.* FROM messages m JOIN message_processing p ON m.id=p.message_id
       LEFT JOIN network_inputs i ON i.message_id=m.id AND i.digest=m.content_sha256 WHERE m.id<=? AND m.is_deleted=0
       AND i.message_id IS NULL AND p.status<>'DISTILLED' ORDER BY m.sent_at,m.id LIMIT ?""",
        (horizon, config["distillation_max_messages"]),
    ).fetchall()
    if rows:
        ids = {row["id"]: row["content_sha256"] for row in rows}
        key = "live-" + hashlib.sha256(packed(list(ids.items())).encode()).hexdigest()[:20]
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
    ids = db.execute("""SELECT p.id,b.receipt FROM network_l1_pending p LEFT JOIN batch b ON b.k=p.day
                         ORDER BY p.rowid""").fetchall()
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
        key=f"integrate-{horizon}-{started}",
        at=started,
        horizon=horizon,
        rows=raw,
        ops=ops,
        traces=recall_evidence(store, ops, horizon),
        graph_rev=db.execute("SELECT graph_rev FROM network_scope").fetchone()[0],
    )


def local_projection(db, key, ops, raw, vectors):
    rows = {r["id"]: r["at"] for r in raw}
    own = {}
    for i, (v, op) in enumerate(zip(vectors, ops, strict=True), 1):
        addr = f"M|delta:{key}:{i}"
        refs = set(op["basis"])
        stamp = max(rows[r] for r in refs)
        own[addr] = (refs, np.asarray(v, dtype="<f4"))
        db.execute("INSERT OR REPLACE INTO network_l1_clock VALUES(?,?)", (addr, stamp))
    affected = set(own)
    for addr in own:
        at = db.execute("SELECT at FROM network_l1_clock WHERE id=?", (addr,)).fetchone()[0]
        affected.update(
            r[0]
            for r in db.execute(
                """SELECT c.id FROM network_l1_clock c WHERE EXISTS (
                SELECT 1 FROM node n WHERE n.id=c.id AND n.status IN ('ACTIVE','CONFLICTED'))
            AND (at,id)>(?,?)
            AND at<=? ORDER BY at,id LIMIT 64""",
                (at, addr, at + 86400),
            )
        )

    def evidence(k):
        if k not in own:
            refs = {r[0] for r in db.execute("SELECT dst FROM edge WHERE src=? AND rel='source'", (k,))}
            hit = db.execute("SELECT vector FROM network_vector WHERE id=?", (k,)).fetchone()
            own[k] = (refs, np.frombuffer(hit[0], dtype="<f4") if hit else None)
        return own[k]

    result = []
    for addr in sorted(affected):
        at = db.execute("SELECT at FROM network_l1_clock WHERE id=?", (addr,)).fetchone()[0]
        previous = db.execute(
            """SELECT c.id FROM network_l1_clock c WHERE EXISTS (
                SELECT 1 FROM node n WHERE n.id=c.id AND n.status IN ('ACTIVE','CONFLICTED'))
            AND (at,id)<(?,?) AND at>=?
                                ORDER BY at DESC,id DESC LIMIT 64""",
            (at, addr, at - 86400),
        ).fetchall()
        refs, v = evidence(addr)
        candidates = []
        for r in reversed(previous):
            old, vec = evidence(r[0])
            sim = float(v @ vec) if v is not None and vec is not None else -1
            candidates.append([r[0], len(old & refs), sim])
        top = sorted(candidates, key=lambda x: (x[1], x[2]), reverse=True)[:2]
        scores = [r[2] for r in candidates if r[2] > -1]
        threshold = np.quantile(scores, 0.90) if len(scores) > 1 else float("inf")
        result.append({"id": addr, "selected": [r for r in top if r[1] or r[2] >= threshold]})
    return result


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
        ops["program_local_projection"] = local_projection(db, p["key"], ops["changes"], p["rows"], vectors)
    else:
        if p["graph_rev"] != db.execute("SELECT graph_rev FROM network_scope").fetchone()[0]:
            raise StaleMaterial("图在整理期间已更新")
        ops["incoming_l1"] = [op["id"] for op in p["ops"]]
        if db.execute("""SELECT 1 FROM network_inputs i JOIN messages m ON i.message_id=m.id
             WHERE m.is_deleted=0 AND m.content_sha256<>i.digest LIMIT 1""").fetchone():
            raise StaleMaterial("已提炼的原话出现新版本，下一批重读")
        for k in visible:
            if not net.read(k):
                raise StaleMaterial("本轮依据已撤回，须重读")
    for op in ops["changes"]:
        for uid in op.get("subjects", []):
            if not db.execute("SELECT 1 FROM network_account WHERE token=?", (uid,)).fetchone():
                raise ValueError("主体不在本群账户表：" + str(uid)[:40])
    capture_edges(db)
    prior = [net.read(op["id"]) for op in ops["changes"]]
    rec = net.apply(p["key"], p["at"], p["rows"] if phase == "extract" else [], visible, ops)
    edits = [e["id"] for e in rec["edits"]]
    aliases = {op["id"]: k for op, k in zip(ops["changes"], edits)}
    upsert_vectors(db, edits, vectors)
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
        db.executemany(
            "INSERT OR REPLACE INTO network_inputs VALUES(?,?,?)",
            [(mid, d, run) for mid, d in p["digests"].items()],
        )
        db.executemany(
            "UPDATE mr_manual_items SET run_id=? WHERE message_id=?", [(run, mid) for mid in p["digests"]]
        )
        db.executemany(
            "UPDATE message_processing SET status='PROCESSING',last_error='' WHERE message_id=?",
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
        if db.execute("SELECT 1 FROM network_l1_pending LIMIT 1").fetchone():
            return len(edits)
        db.execute(
            """INSERT OR REPLACE INTO network_consumed SELECT i.message_id,i.digest,? FROM network_inputs i
               JOIN message_processing p ON p.message_id=i.message_id AND p.content_sha256=i.digest""",
            (run,),
        )
        db.execute("""UPDATE message_processing SET status='DISTILLED',distilled_at=unixepoch(),last_error=''
            WHERE EXISTS(SELECT 1 FROM network_inputs i WHERE i.message_id=message_processing.message_id
                    AND i.digest=message_processing.content_sha256)""")
        db.execute(
            """INSERT OR IGNORE INTO mr_manual_run_history SELECT i.message_id,i.run_id FROM mr_manual_items i
                 JOIN network_inputs n ON i.message_id=n.message_id WHERE i.run_id IS NOT NULL"""
        )
        db.execute(
            "UPDATE mr_manual_items SET run_id=? WHERE message_id IN (SELECT message_id FROM network_inputs)",
            (run,),
        )
        for t in ("network_inputs", "network_l1_pending", "network_work"):
            db.execute("DELETE FROM " + t)
    return len(edits)


def attempt(net, store, p, run, state, reason=""):
    db = net.db
    mids = (
        list(p["digests"])
        if p["phase"] == "extract"
        else [r[0] for r in db.execute("SELECT message_id FROM network_inputs")]
    )
    for mid in mids:
        db.execute(
            "UPDATE message_processing SET status=?,last_error=? WHERE message_id=? AND status<>'DISTILLED'",
            (state, reason, mid),
        )
        db.execute(
            """INSERT OR IGNORE INTO mr_manual_run_history SELECT message_id,run_id FROM mr_manual_items
                    WHERE message_id=? AND run_id IS NOT NULL""",
            (mid,),
        )
        db.execute("UPDATE mr_manual_items SET run_id=? WHERE message_id=?", (run, mid))


def integration_available(store, reserve=False):
    # One persisted ticket per actual integration call, including inspections and retries.
    with store._lock, store.db:
        day = time.strftime("%Y%m%d")
        prefix = "night-call-" + day + "-"
        count = store.db.execute("SELECT count(*) FROM batch WHERE k GLOB ?", (prefix + "*",)).fetchone()[0]
        if count >= 8:
            return False
        if reserve:
            store.db.execute(
                "INSERT INTO batch VALUES(?,?,?)", (prefix + str(count + 1), int(time.time()), "{}")
            )
        return True


async def consolidate(plugin, store, force):
    p = await asyncio.to_thread(transaction, store, plan, force, plugin.config)
    if "phase" not in p:
        return p
    agent = plugin.agent(store, background=True)
    emb = plugin.embedder
    if emb is None or not plugin.config["embedding_enabled"]:
        raise RuntimeError("四区整理需要启用当前群的向量编码器")
    phase = p["phase"]
    visible = []
    await asyncio.to_thread(store.bind_network_space, emb.model_id, emb.dimensions)
    if phase == "extract":
        history = await asyncio.to_thread(transaction, store, lambda net, s: reflect(s, p))
        inp = raw_packet(p["rows"]) if p["rows"] else None
        if history:
            inp["白天调用"] = history
        prompt = EXTRACT
    elif p["ops"]:
        if not await asyncio.to_thread(integration_available, store):
            return {"status": "budget_exhausted", "reason": "integration_limit"}
        cues = [op["cues"] or [op["text"]] for op in p["ops"]]
        enc = iter(await emb.texts([text for row in cues for text in row]))
        queries = [[next(enc) for _ in row] for row in cues]
        group, inp, ids = await snapshot(store, bundle, p["ops"], queries, p["traces"])
        lookup = {op["id"]: v for op, v in zip(p["ops"], queries)}
        queries = [lookup[op["id"]] for op in group]
        p["ops"] = group
        p["key"] += "-" + hashlib.sha256(packed([op["id"] for op in group]).encode()).hexdigest()[:16]
        visible = list(ids.values())
        prompt = SYSTEM
    else:
        inp = None
    trace = RunTrace(store, "background", time.time(), {"phase": phase, "network": "plan_d"})
    await trace.start()
    if trace.id is None:
        raise RuntimeError("未能建立整理收据")
    agent.trace = trace
    result = {"phase": phase, "network": "plan_d", "run_id": trace.id, "status": "error"}
    started = False
    try:
        conv = [{"role": "user", "content": packed(inp)}]
        limit = min(
            agent.max_output_tokens,
            (
                max(5500, min(24000, len(p["rows"]) * 52))
                if phase == "extract"
                else max(16000, len(p["ops"]) * 650)
            ),
        )
        await trace.emit(
            "input",
            "读取本群待整理材料",
            phase_name=phase,
            source_ids=list(p.get("digests", {})),
            opened=visible,
            incoming=[x["id"] for x in p.get("ops", ())],
            packet_chars=len(packed(inp)) if inp else 0,
        )
        total = {}
        inspected = False
        pending_items, repair_indices = [], {}
        for i in range(4):
            ops = {"changes": [], "edges": []}
            if inp is not None:
                used = await asyncio.to_thread(store.usage_total, "background")
                budget = plugin.config["private_daily_token_budget"]
                reserve = limit + len(packed(conv).encode()) + len(prompt.encode()) + 1200
                if budget > 0 and used + reserve > budget:
                    result.update(status="budget_exhausted", reason="budget_exhausted")
                    if started:
                        await asyncio.to_thread(
                            transaction, store, attempt, p, trace.id, "PENDING", "budget_exhausted"
                        )
                    return result
                if not force and not work_window(plugin.config)["open"]:
                    result.update(status="deferred", reason="waiting_window")
                    return result
                if phase == "integration" and not await asyncio.to_thread(integration_available, store, True):
                    result.update(status="budget_exhausted", reason="integration_limit")
                    return result
                if not started:
                    await asyncio.to_thread(transaction, store, attempt, p, trace.id, "PROCESSING")
                    started = True
                claim = await asyncio.to_thread(store.reserve_usage, "background", reserve)
                async with asyncio.timeout(agent.timeout_seconds):
                    answer = await agent._model_turn(
                        conv,
                        prompt,
                        None,
                        i + 1,
                        max_output_tokens=limit,
                        response_format={"type": "json_object"},
                    )
                use = {}
                _add_usage(use, answer)
                if sum(use.values()):
                    await asyncio.to_thread(store.settle_usage, claim, sum(use.values()))
                for k, v in use.items():
                    total[k] = total.get(k, 0) + v
            try:
                if inp is not None:
                    obj = parse_plan(answer.completion_text or "")
                    if phase == "integration" and obj.get("inspect"):
                        if inspected or i == 3:
                            raise ValueError("只能查旧一次，必须提交或标未决")
                        inspected = True
                        extra = []
                        for query in obj["inspect"][:2]:
                            if not isinstance(query, str):
                                raise ValueError("inspect expects short addresses or text")
                            if (
                                query.startswith("E")
                                and query[1:].isdigit()
                                and any(
                                    int(query[1:]) in v
                                    for v in inp.get("更多原话号(用E加数字查阅)", {}).values()
                                )
                            ):
                                extra.append("E|message:" + query[1:])
                            elif query in ids:
                                extra.append(ids[query])
                            else:
                                vector = await emb.query(query)

                                def find(s):
                                    q = np.asarray(vector, dtype="<f4")
                                    return [
                                        k
                                        for _, k in sorted(
                                            (
                                                (float(q @ np.frombuffer(v, dtype="<f4")), k)
                                                for k, v in s.db.execute("""SELECT v.id,v.vector FROM network_vector v
                                        JOIN node n ON n.id=v.id AND n.revision=v.revision
                                        WHERE n.status IN ('ACTIVE','CONFLICTED')""")
                                            ),
                                            reverse=True,
                                        )[:2]
                                    ]

                                extra.extend(await snapshot(store, find))
                        _, inp, ids = await snapshot(store, bundle, p["ops"], queries, p["traces"], extra)
                        visible = list(ids.values())
                        conv = [{"role": "user", "content": packed(inp)}]
                        prompt = SYSTEM + "\n已经完成一次查旧，请直接提交，允许未决。"
                        await trace.emit("inspect", "按请求查旧", opened=extra)
                        continue
                    if phase == "extract":
                        # Retain every previously valid row in memory until the whole
                        # batch validates. Never pay to regenerate an entire long day
                        # because one row exceeded the cue limit.
                        if repair_indices:
                            if len(repair_indices)!=len(obj["items"]):
                                raise ValueError("应逐项纠正，数量不符")
                            for idx,item in zip(repair_indices,obj["items"],strict=True):
                                pending_items[idx] = item
                        else:
                            pending_items = obj["items"]
                        repair_indices = invalid_items(pending_items, p["rows"], history)
                        if repair_indices:
                            raise ValueError("提取项格式不符")
                        ops=extract_ops({"items":pending_items},p["rows"])
                    else:
                        ops=semantic_ops(obj,ids)
                    if phase == "integration" and obj.get("unresolved"):
                        result["unresolved"] = obj["unresolved"]
                texts = [op["text"] for op in ops["changes"]]
                values = await emb.texts(texts) if texts else []
                count = await asyncio.to_thread(transaction, store, write, p, ops, visible, values, trace.id)
                result.update(status="completed", written_count=count, usage=total)
                return result
            except (KeyError, TypeError, ValueError) as exc:
                if i == 3 or inp is None or inspected:
                    raise
                if phase == "integration":
                    conv = [{"role": "user", "content": packed(inp)}]
                    prompt = SYSTEM + "\n上次未提交，请修正：" + str(exc)[:200]
                    continue
                if repair_indices:
                    broken=[[pending_items[k],err] for k,err in repair_indices.items()]
                    prompt=EXTRACT+"\n本次仅按顺序逐一修正所列错误项，保留原话序号，返回等长 items 数组。"
                    conv=[{"role":"user","content":packed(inp)},{"role":"user","content":packed(broken)}]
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
