"""Translate the canonical scope's real messages into graph handles and back."""

from .base import packed
from .support import advance, redirect, remove, release
from .storage import opened
from .projection import repair


def token(db, account):
    if not account:
        return ""
    row = db.execute("SELECT token FROM network_account WHERE account=?", (account,)).fetchone()
    if row:
        return row[0]
    last = db.execute("SELECT max(CAST(substr(token,2) AS INTEGER)) FROM network_account").fetchone()[0] or 0
    handle = f"u{last + 1:04d}"
    db.execute("INSERT INTO network_account VALUES(?,?)", (account, handle))
    return handle


def raw_view(store, row):
    db = store.db
    account = row["sender_id"]
    actor = token(db, account)
    people = [
        token(db, p[0])
        for p in db.execute(
            """SELECT p.account_id FROM message_participants m JOIN participants p
       ON p.id=m.participant_id WHERE m.message_id=? AND m.relation='MENTIONED' ORDER BY m.position""",
            (row["id"],),
        )
    ]
    reply = db.execute(
        """SELECT target_message_id FROM message_relations WHERE source_message_id=?
        AND relation IN ('REPLY_TO','RESPONDS_TO') AND target_message_id IS NOT NULL LIMIT 1""",
        (row["id"],),
    ).fetchone()
    return dict(
        id=f"E|message:{row['id']}",
        uid=actor,
        name=row["sender_name"],
        text=row["plain_text"],
        at=row["sent_at"],
        role=row["role"],
        mentions=people,
        reply=f"E|message:{reply[0]}" if reply else None,
    )


def sync_accounts(store):
    # The identity panel is authoritative even when a previous binding is removed.
    before = set(map(tuple, store.db.execute("SELECT a,b FROM identity")))
    store.db.execute("DELETE FROM identity")
    for a, b in getattr(store, "identity_links", {}).items():
        store.db.execute(
            "INSERT OR IGNORE INTO identity VALUES(?,?)", (token(store.db, a), token(store.db, b))
        )

    if before != {tuple(row) for row in store.db.execute("SELECT a,b FROM identity")}:
        advance(store.db)


def merge_deliveries(db, mid=None):
    # A reply target alone is not sufficient: require both producer events and exact body.
    sql = """SELECT g.id,b.id,b.source_key FROM message_relations x
        JOIN messages g ON g.id=x.source_message_id
        JOIN message_relations y ON y.umo=x.umo AND y.target_platform_message_id=x.target_platform_message_id
        JOIN messages b ON b.id=y.source_message_id
        WHERE x.relation='REPLY_TO' AND y.relation='RESPONDS_TO' AND x.target_platform_message_id!=''
        AND g.role='SYSTEM' AND b.role='BOT' AND g.plain_text=b.plain_text AND g.plain_text!=''
        AND NOT g.is_deleted AND NOT b.is_deleted
        AND EXISTS(SELECT 1 FROM json_each(g.content_json) WHERE json_extract(value,'$.type')='bot_event'
                   AND json_extract(value,'$.event')='generated')
        AND EXISTS(SELECT 1 FROM json_each(b.content_json) WHERE json_extract(value,'$.type')='bot_event'
                   AND json_extract(value,'$.event')='sent')"""
    args = ()
    if mid is not None:
        sql += """ AND x.umo=? AND x.target_platform_message_id IN (
            SELECT target_platform_message_id FROM message_relations WHERE source_message_id=?)"""
        args = (db.execute("SELECT umo FROM messages WHERE id=?", (mid,)).fetchone()[0], mid)
    aliases = {}
    for g, b, key in db.execute(sql + " ORDER BY b.id", args).fetchall():
        if not db.execute("SELECT 1 FROM node WHERE id=?", (f"E|message:{g}",)).fetchone():
            continue
        if not db.execute("SELECT 1 FROM node WHERE id=?", (f"E|message:{b}",)).fetchone():
            continue
        if f"E|message:{g}" in aliases:
            continue
        db.execute(
            """INSERT OR IGNORE INTO message_relations
            (umo,source_message_id,relation,target_message_id,target_source_key)
            SELECT umo,?,'SAME_DELIVERY',?,? FROM messages WHERE id=?""",
            (g, b, key, g),
        )
        aliases[f"E|message:{g}"] = f"E|message:{b}"
    if aliases:
        db.execute("CREATE TEMP TABLE mr_generated(id TEXT PRIMARY KEY)")
        db.executemany("INSERT INTO mr_generated VALUES(?)", [(k,) for k in aliases])
        touched = set(aliases.values())
        for a, b in db.execute("SELECT src,dst FROM edge WHERE src IN mr_generated OR dst IN mr_generated"):
            touched.update((a, b))
        redirect(db, aliases, "mr_generated")
        db.execute("DROP TABLE mr_generated")
        if mid is not None:
            advance(db)
        return touched - aliases.keys()
    return set()


def captured(store, row):
    db = store.db
    val = raw_view(store, row)
    k, at = val["id"], val["at"]
    prior = db.execute("SELECT at,revision FROM node WHERE id=?", (k,)).fetchone()
    if prior and prior[1] == row["revision_no"]:
        return
    net = opened(db)
    net.touched = {k}
    if prior and prior[0] != at:
        prev = db.execute("SELECT dst FROM edge WHERE src=? AND rel='adjacent'", (k,)).fetchall()
        nxt = db.execute("SELECT src FROM edge WHERE dst=? AND rel='adjacent'", (k,)).fetchall()
        db.execute("DELETE FROM edge WHERE rel='adjacent' AND (src=? OR dst=?)", (k, k))
        if len(prev) == len(nxt) == 1 and prev[0][0] != nxt[0][0]:
            net._link(nxt[0][0], prev[0][0], "adjacent", prior[0], False)
    db.execute(
        """INSERT INTO node VALUES(?,'E','message',?,?,?,'ACTIVE',?)
       ON CONFLICT(id) DO UPDATE SET body=excluded.body,at=excluded.at,subjects=excluded.subjects,
       revision=excluded.revision""",
        (k, val["text"], at, packed([val["uid"]]), row["revision_no"]),
    )
    db.execute("INSERT OR IGNORE INTO subject VALUES(?,?)", (val["uid"], k))
    if not prior or prior[0] != at:
        net.timeline(k, at)
    if val["reply"] and net.read(val["reply"]):
        net._link(k, val["reply"], "REPLY_TO", at, True)
    if prior:
        advance(db)
    if row["role"] in ("SYSTEM", "BOT"):
        net.touched.update(merge_deliveries(db, row["id"]))
        if k not in net.touched or not net.read(k):
            net.touched.discard(k)
    repair(db, net.touched)


def catch_up(store):
    db = store.db
    cursor = db.execute("SELECT cursor FROM network_ingest").fetchone()
    floor = (
        cursor[0]
        if cursor
        else db.execute("SELECT watermark FROM network_scope WHERE umo=?", (store.umo,)).fetchone()[0]
    )
    with db:
        for row in db.execute(
            "SELECT * FROM messages WHERE id>? AND is_deleted=0 ORDER BY id", (floor,)
        ).fetchall():
            captured(store, row)
        db.execute("INSERT OR REPLACE INTO network_ingest SELECT 1,coalesce(max(id),0) FROM messages")


def invalidate(store, mids, account=None):
    db = store.db
    db.execute("CREATE TEMP TABLE IF NOT EXISTS mr_invalid_graph(id TEXT PRIMARY KEY)")
    db.execute("DELETE FROM mr_invalid_graph")
    db.executemany(
        "INSERT OR IGNORE INTO mr_invalid_graph VALUES(?)", [(f"E|message:{mid}",) for mid in mids]
    )
    if account:
        db.execute(
            """INSERT OR IGNORE INTO mr_invalid_graph SELECT id FROM subject WHERE account=(
                   SELECT token FROM network_account WHERE account=?)""",
            (account,),
        )
    while db.execute(
        """INSERT OR IGNORE INTO mr_invalid_graph SELECT e.src FROM edge e
          JOIN mr_invalid_graph x ON e.dst=x.id WHERE e.rel IN
          ('source','same_l1','witness','backed_by','grounded_in','anchor','inherits','formed_from','recalls','interprets','inherited_anchor')"""
    ).rowcount:
        pass
    touched = {
        r[0]
        for r in db.execute("""SELECT src FROM edge WHERE dst IN mr_invalid_graph
              UNION SELECT dst FROM edge WHERE src IN mr_invalid_graph""")
    }
    for key, rev in db.execute(
        "SELECT id,revision FROM node WHERE id IN mr_invalid_graph AND region!='E'"
    ).fetchall():
        release(db, key, rev, touched)
    remove(
        db,
        db.execute("""SELECT src,dst,rel FROM edge
           WHERE src IN mr_invalid_graph OR dst IN mr_invalid_graph""").fetchall(),
        touched,
    )
    db.execute("DELETE FROM derived_shortcut WHERE src IN mr_invalid_graph OR dst IN mr_invalid_graph")
    db.execute("DELETE FROM edge_basis WHERE src IN mr_invalid_graph OR dst IN mr_invalid_graph")
    db.execute("INSERT OR IGNORE INTO withdrawn SELECT id FROM mr_invalid_graph")
    advance(db)
    db.execute("UPDATE node SET status='INVALIDATED',body='',subjects='[]' WHERE id IN mr_invalid_graph")
    for table in ("subject", "change", "network_vector", "network_l1_pending", "network_l1_clock"):
        db.execute(f"DELETE FROM {table} WHERE id IN mr_invalid_graph")
    if "imported_detail" in store.tables:
        db.execute("DELETE FROM imported_detail WHERE id IN mr_invalid_graph")
    db.execute("""DELETE FROM mr_network_run_changes WHERE EXISTS (SELECT 1 FROM json_tree(diff) j
                    JOIN mr_invalid_graph x ON x.id=j.atom)""")
    repair(db, touched)
