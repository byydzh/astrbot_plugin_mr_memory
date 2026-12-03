"""Read literal witnesses and the nearby exchange from the group's live E layer."""

import base64
import json
from pathlib import Path


def media_types(parts):
    kinds = []
    for part in parts:
        if not isinstance(part, dict):
            continue
        kind = part.get("type")
        if kind in ("image", "audio", "record", "video", "file", "nodes", "node"):
            kinds.append(kind)
        elif kind == "reply":
            kinds.extend("quoted_" + k for k in media_types(part.get("content") or []))
    return list(dict.fromkeys(kinds))


# The message is the authority for text and author; the graph owns its visibility.
_VISIBLE = """ FROM messages m JOIN node n ON n.id='E|message:'||m.id
    WHERE m.umo=? AND m.is_deleted=0 AND m.role IN ('USER','BOT') AND n.status='ACTIVE'
    AND NOT EXISTS (SELECT 1 FROM withdrawn w WHERE w.id=n.id)
    AND (m.sent_at,m.id)<(?,?) """


def literal_exchange(net, umo, terms, people, cutoff):
    db = net.db
    args = [umo, *cutoff]
    handles = {h for who in people for h in net.bindings(who)}
    authors = [a for h in handles for (a,) in db.execute("SELECT account FROM network_account WHERE token=?", (h,))]
    author_filter = ""
    if people:
        if not authors:
            return {"matches": {}, "exchange": []}
        author_filter = " AND m.sender_id IN (" + ",".join("?" for _ in authors) + ")"
    hits, related = {}, {}
    for term in dict.fromkeys(q.strip() for q in terms if q.strip()):
        rows = db.execute("SELECT m.id,m.sent_at" + _VISIBLE + author_filter +
                          " AND instr(lower(m.plain_text),lower(?))>0 ORDER BY m.sent_at DESC,m.id DESC LIMIT 3",
                          [*args, *authors, term]).fetchall()
        hits[term] = [f"E|message:{mid}" for mid, _ in rows]
        for mid, at in rows:
            if mid in related:
                continue
            related[mid] = {mid}
            # Adjacency is context, never an assertion that two messages refer to each other.
            for interval, order in (("AND (m.sent_at,m.id)<(?,?)", "DESC"), ("AND (m.sent_at,m.id)>(?,?)", "ASC")):
                neighbor = db.execute("SELECT m.id" + _VISIBLE + interval + " AND m.sent_at BETWEEN ? AND ?"
                                      + f" ORDER BY m.sent_at {order},m.id {order} LIMIT 1",
                                      [*args, at, mid, at-300, at+300]).fetchone()
                if neighbor:
                    related[mid].add(neighbor[0])
            replies = db.execute("SELECT m.id" + _VISIBLE + """ AND m.id IN (
                SELECT source_message_id FROM message_relations WHERE umo=? AND target_message_id=?
                AND relation IN ('RESPONDS_TO','REPLY_TO')) ORDER BY m.sent_at,m.id LIMIT 2""",
                                 [*args, umo, mid])
            related[mid].update(r[0] for r in replies)
    records = []
    for mid in sorted({i for ids in related.values() for i in ids}):
        row = db.execute("""SELECT m.sender_name,a.token,m.role,m.sent_at,m.plain_text,m.content_json
            FROM messages m LEFT JOIN network_account a ON a.account=m.sender_id WHERE m.id=?""", (mid,)).fetchone()
        records.append(dict(id=f"E|message:{mid}", name=row[0], speaker=row[1], role=row[2], at=row[3],
                            preview=row[4][:360], media=media_types(json.loads(row[5]))))
    records.sort(key=lambda row: row["at"])
    return {"matches": hits, "exchange": records}


def original_image(store, key, cutoff, temp):
    """Return only an image captured on this visible original; never fetch a URL supplied to the tool."""
    if not key.startswith("E|message:") or not key[10:].isdecimal():
        return None
    row = store.db.execute("SELECT m.content_json" + _VISIBLE + " AND m.id=?", (store.umo, *cutoff, key[10:])).fetchone()
    if not row:
        return None
    for part in json.loads(row[0]):
        if isinstance(part, dict) and part.get("type") == "image" and (url := capture_url(part, temp)):
            return url
    return None


def current_pictures(parts, temp):
    """Preserve which images the speaker sent and which accompanied the quoted message."""
    result = []
    for part in parts:
        if not isinstance(part, dict):
            continue
        quoted = part.get("type") == "reply"
        for img in (part.get("content") or []) if quoted else [part]:
            if isinstance(img, dict) and img.get("type") == "image" and (url := capture_url(img,temp)):
                result.extend([{"type":"text","text":"本轮引用消息附图" if quoted else "本轮发言附图"},
                               {"type":"image_url","image_url":{"url":url}}])
                if len(result) == 4:
                    return result
    return result


def capture_url(part, temp):
    ref = part.get("path") or part.get("file")
    if not isinstance(ref, str) or not ref or not Path(ref).is_absolute():
        return None
    try:
        path = Path(ref).resolve()
        if path.parent != Path(temp).resolve() or not path.name.startswith("media_image_") or not path.is_file():
            return None
        with path.open("rb") as stream:
            data = stream.read(8 * 1024 * 1024 + 1)
    except (OSError, ValueError, RuntimeError):
        return None
    if len(data) > 8 * 1024 * 1024:
        return None
    signatures = ((b"\xff\xd8\xff", "image/jpeg"), (b"\x89PNG\r\n\x1a\n", "image/png"), (b"GIF8", "image/gif"))
    mime = next((mt for prefix, mt in signatures if data.startswith(prefix)), None)
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        mime = "image/webp"
    if mime:
        return "data:" + mime + ";base64," + base64.b64encode(data).decode("ascii")
    return None
