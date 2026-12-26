"""Night-only evidence. Join actual deliveries to recall traces, never infer a reply from proximity."""

import json
import re
from .recall_view import prose

ADDRESS = re.compile(r"[EMSK]\|[\w:.-]+")


def trace_rows(store, rows, horizon):
    if not rows:
        return {}
    db = store.db
    start = min(r["at"] for r in rows.values())
    end = max(r["at"] for r in rows.values())
    traces = {}
    for rid, payload in db.execute(
        """SELECT id,payload_json FROM mr_runs
            WHERE umo=? AND kind='foreground' AND started_at BETWEEN ? AND ? ORDER BY id""",
        (store.umo, start - 86400, end + 1),
    ):
        request = json.loads(payload).get("request_id")
        if not request:
            continue
        events = [r for r in store.response_events(request) if r["id"] <= horizon and r["role"] == "BOT"]
        if not events:
            continue
        last = events[-1]
        follow = db.execute(
            """SELECT m.id,m.plain_text,a.token FROM messages m
               LEFT JOIN network_account a ON a.account=m.sender_id
               WHERE m.umo=? AND m.role='USER' AND NOT m.is_deleted AND m.id<=?
               AND (m.sent_at,m.id)>(?,?) ORDER BY m.sent_at,m.id LIMIT 3""",
            (store.umo, horizon, last["sent_at"], last["id"]),
        ).fetchall()
        if last["sent_at"] < start and not any(f"E|message:{r[0]}" in rows for r in follow):
            continue
        if last["sent_at"] > end:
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
            answer=[[r["id"], prose(r["plain_text"], 500)] for r in events],
            feedback=[[mid, uid, prose(text, 300)] for mid, text, uid in follow],
            handoff=prose(background, 520),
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
    records = []
    for rid in wanted:
        row = store.db.execute(
            "SELECT started_at,payload_json FROM mr_runs WHERE id=? AND kind='foreground'", (rid,)
        ).fetchone()
        if row:
            records.append(row[0])
    if not records:
        return {}
    # Reopen the actual trace, including the graph and tool results, after a process restart.
    rows = {"first": {"at": min(records)}, "last": {"at": max(records) + 86400}}
    return {k: v for k, v in trace_rows(store, rows, horizon).items() if k in wanted}
