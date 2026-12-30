"""Night-only evidence. Join actual deliveries to recall traces, never infer a reply from proximity."""

import json
import re
from bisect import bisect_right
from .base import packed
from .recall_view import prose

ADDRESS = re.compile(r"[EMSK]\|[\w:.-]+")


def trace_rows(store, rows, horizon, wanted=None):
    if not rows and not wanted:
        return {}
    db = store.db
    # A quote belongs to the reply it actually names. Other messages in this
    # packet are context up to the next delivery, not proof of a correction.
    # Find the actual request across packet boundaries, even for a much later quote.
    material = db.execute(
        """SELECT m.sent_at,m.id,m.role,m.plain_text,a.token,b.id
           FROM json_each(?) j JOIN messages m ON m.id=j.value
           LEFT JOIN message_relations reply ON reply.source_message_id=m.id AND reply.relation='REPLY_TO'
           LEFT JOIN messages b ON b.id=reply.target_message_id AND b.umo=m.umo AND b.role='BOT'
                                   AND NOT b.is_deleted AND b.id<=?
           LEFT JOIN network_account a ON a.account=m.sender_id
           WHERE m.umo=? AND m.id<=? AND NOT m.is_deleted AND m.role IN ('USER','BOT')
           ORDER BY m.sent_at,m.id""",
        (packed([int(k[10:]) for k in rows if k.startswith("E|message:")]), horizon, store.umo, horizon),
    ).fetchall()
    following, requests = {}, {}
    if material:
        # Walk the delivery timeline once, including the last reply before a batch cut.
        times = list(map(tuple, db.execute(
            """SELECT sent_at,id FROM messages WHERE umo=? AND role='BOT' AND NOT is_deleted AND id<=?
               AND sent_at BETWEEN COALESCE((SELECT sent_at FROM messages WHERE umo=? AND role='BOT'
                   AND NOT is_deleted AND id<=? AND sent_at<? ORDER BY sent_at DESC,id DESC LIMIT 1),?) AND ?
               ORDER BY sent_at,id""",
            (store.umo, horizon, store.umo, horizon, material[0][0], material[0][0], material[-1][0]))))
        grouped = {}
        for at, mid, role, body, speaker, quote in material:
            pos = bisect_right(times, (at, mid))
            target = quote if role == "USER" and quote else times[pos-1][1] if pos else None
            if target is not None:
                entries = grouped.setdefault(target, [])
                if role == "USER":
                    entries.append([mid, speaker, prose(body)])
        for request, mid, sent, start in db.execute(
            """SELECT r.target_platform_message_id,b.id,b.sent_at,q.sent_at
               FROM json_each(?) j JOIN messages b ON b.id=j.value
               JOIN message_relations r ON r.source_message_id=b.id AND r.relation='RESPONDS_TO' AND r.umo=b.umo
               LEFT JOIN messages q ON q.id=r.target_message_id ORDER BY b.sent_at,b.id""",
            (packed(list(grouped)),),
        ):
            requests[request] = (start, sent)
            following.setdefault(request, []).extend(grouped[mid])
    if wanted is not None:
        runs = db.execute("""SELECT id,payload_json FROM mr_runs WHERE umo=? AND kind='foreground'
                          AND id IN (SELECT value FROM json_each(?)) ORDER BY id""", (store.umo, packed(sorted(wanted))))
    elif requests:
        # Restrict large payload reads to the actual exchanges. Some imported
        # histories have a platform request ID but no local request row.
        runs = db.execute("""SELECT id,payload_json FROM mr_runs WHERE umo=? AND kind='foreground'
                          AND started_at>=? AND started_at<? ORDER BY id""",
                          (store.umo, min(t or 0 for t, _ in requests.values()),
                           max(t for _, t in requests.values()) + 1))
    else:
        return {}
    traces = {}
    for rid, payload in runs:
        request = str(json.loads(payload).get("request_id") or "")
        if not request or (wanted is None and request not in requests):
            continue
        events = [r for r in store.response_events(request) if r["id"] <= horizon and r["role"] == "BOT"]
        if not events:
            continue
        hits, reads, background = {}, {}, ""
        for phase, data in db.execute(
            """SELECT phase,data_json FROM mr_run_steps WHERE run_id=?
                    AND phase IN ('graph','tool','inject') ORDER BY seq""",
            (rid,),
        ):
            step = json.loads(data)
            if phase == "graph":
                hits.update(dict.fromkeys(step.get("addresses", [])))
                for path in step.get("paths", []):
                    hits.update(dict.fromkeys(path[1:3]))
            elif phase == "tool":
                result = step.get("result", {})
                if isinstance(result, dict):
                    reads.update(dict.fromkeys(ADDRESS.findall(json.dumps(result, ensure_ascii=False))))
            else:
                background = step.get("text", "")
        traces[rid] = dict(
            answer=[[r["id"], prose(r["plain_text"])] for r in events],
            feedback=following.get(request, []),
            handoff=prose(background),
            read=list(reads),
            hits=list(hits),
        )
    return traces


def reflect(store, p):
    rows = {r["id"]: r for r in p["rows"]}
    traces = trace_rows(store, rows, p["horizon"])
    numbers = {int(key[10:]): i for i, key in enumerate(rows, 1)}

    def line(parts):
        mid = parts[0]
        return numbers[mid] if mid in numbers else ["跨批", *parts]

    return {
        rid: [row["handoff"], list(map(line, row["answer"])), list(map(line, row["feedback"]))]
        for rid, row in traces.items()
    }


def recall_evidence(store, ops, horizon):
    wanted = {rid for op in ops for rid in op["runs"]}
    if not wanted:
        return {}
    rows = {k: None for op in ops for k in op["basis"] if k.startswith("E|message:")}
    return trace_rows(store, rows, horizon, wanted)
