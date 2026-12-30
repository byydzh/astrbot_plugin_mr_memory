"""Versioned support for semantic links. Only structural links between E vertices are intrinsic."""

import json

from .base import packed


def advance(db):
    db.execute("UPDATE network_scope SET graph_rev=graph_rev+1")


def remove(db, keys, touched):
    for a, b, rel in keys:
        touched.update((a, b))
        for table in ("edge_support", "edge_basis", "edge"):
            db.execute(f"DELETE FROM {table} WHERE src=? AND dst=? AND rel=?", (a, b, rel))


def release(db, key, revision, touched):
    """Release this revision only. Legacy outbound links are adopted at first edit."""
    params = (key, revision)
    edges = list(
        map(tuple, db.execute("SELECT src,dst,rel FROM edge_support WHERE owner=? AND owner_rev=?", params))
    )
    edges.extend(
        map(
            tuple,
            db.execute(
                """SELECT src,dst,rel FROM edge e WHERE src=? AND
        NOT EXISTS(SELECT 1 FROM edge_support s WHERE (s.src,s.dst,s.rel)=(e.src,e.dst,e.rel))""",
                (key,),
            ),
        )
    )
    db.execute("DELETE FROM edge_support WHERE owner=? AND owner_rev=?", params)
    db.execute("DELETE FROM derived_shortcut WHERE via=?", (key,))
    remove(
        db,
        [
            e
            for e in edges
            if not db.execute("SELECT 1 FROM edge_support WHERE src=? AND dst=? AND rel=?", e).fetchone()
        ],
        touched,
    )
    return edges


def retire(db, key, at, touched):
    row = db.execute("SELECT * FROM node WHERE id=?", (key,)).fetchone()
    if not row or row["region"] == "E" or row["status"] not in ("ACTIVE", "CONFLICTED"):
        raise ValueError("supersedes requires a current interpretation")
    old = dict(row)
    old["subjects"] = json.loads(old["subjects"])
    old["links"] = release(db, key, old["revision"], touched)
    rev = old["revision"] + 1
    db.execute("INSERT INTO change VALUES(?,?,?,?)", (key, rev, at, packed(old)))
    db.execute("UPDATE node SET status='HISTORICAL',revision=?,at=? WHERE id=?", (rev, at, key))
    db.execute("UPDATE network_vector SET revision=? WHERE id=? AND revision=?", (rev, key, rev - 1))
    touched.add(key)
    return key


def support(db, src, dst, rel, owner=None):
    if src[0] == dst[0] == "E":
        return
    owner = owner or (dst if src[0] == "E" else src)
    if not db.execute(
        """INSERT OR IGNORE INTO edge_support
        SELECT id,revision,?,?,? FROM node WHERE id=? AND region!='E'
        AND status NOT IN ('INVALIDATED','RETRACTED','HISTORICAL','SUPERSEDED')""",
        (src, dst, rel, owner),
    ).rowcount:
        if not db.execute(
            """SELECT 1 FROM edge_support WHERE owner=? AND src=? AND dst=? AND rel=?""",
            (owner, src, dst, rel),
        ).fetchone():
            raise ValueError("Inactive support owner " + owner)


def migrate(db):
    """Run once inside the first maintenance transaction, never on a foreground open."""
    if db.execute("SELECT 1 FROM batch WHERE k='routing-v2'").fetchone():
        return
    from .graph import prepare
    from .projection import rebuild

    adopted = not db.execute("SELECT 1 FROM batch WHERE k='support-v1'").fetchone()
    if adopted:
        adopt_support(db)
    # Restore missing co-witness links from existing evidence only. Do not
    # reinterpret historical text or recompute the semantic neighbourhood.
    added = db.execute("""INSERT INTO edge(src,dst,rel,bin,w,strength,at,active,direct)
        SELECT a.src,b.src,'local','inside',1,count(*),ca.at,0,1
        FROM edge a JOIN edge b ON b.dst=a.dst AND b.rel='source'
        JOIN network_l1_clock ca ON ca.id=a.src JOIN network_l1_clock cb ON cb.id=b.src
        JOIN node x ON x.id=a.src JOIN node y ON y.id=b.src
        WHERE a.rel='source' AND (ca.at,a.src)>(cb.at,b.src)
          AND x.status IN ('ACTIVE','CONFLICTED') AND y.status IN ('ACTIVE','CONFLICTED')
          AND NOT EXISTS(SELECT 1 FROM edge p WHERE p.rel='local'
              AND ((p.src=a.src AND p.dst=b.src) OR (p.src=b.src AND p.dst=a.src)))
        GROUP BY a.src,b.src RETURNING src,dst""").fetchall()
    db.executemany("""INSERT INTO edge_support SELECT id,revision,id,?,'local' FROM node WHERE id=?""",
                   [(b, a) for a, b in added])
    changed = prepare(db) if adopted else rebuild(db)
    if adopted or changed or added:
        advance(db)
    db.execute("INSERT INTO batch VALUES('routing-v2',unixepoch(),?)",
               (packed({"changed": changed, "co_witness": len(added)}),))


def adopt_support(db):
    from .live import merge_deliveries

    twins = {
        k: "M" + k[1:]
        for (k,) in db.execute(
            "SELECT id FROM node WHERE region='K' AND kind IN ('episode','event','semantic')"
        )
    }
    if twins:
        if not set(twins.values()) <= {k for (k,) in db.execute("SELECT id FROM node WHERE region='M'")}:
            raise ValueError("Missing canonical M in imported graph")
        db.execute("CREATE TEMP TABLE IF NOT EXISTS mr_twins(id TEXT PRIMARY KEY)")
        db.executemany("INSERT OR IGNORE INTO mr_twins VALUES(?)", [(k,) for k in twins])
        redirect(db, twins, "mr_twins")
        db.execute("DROP TABLE mr_twins")
    merge_deliveries(db)
    db.execute("""DELETE FROM edge WHERE src IN (SELECT id FROM node WHERE status IN ('INVALIDATED','RETRACTED'))
                  OR dst IN (SELECT id FROM node WHERE status IN ('INVALIDATED','RETRACTED'))""")
    db.execute("""DELETE FROM derived_shortcut WHERE NOT EXISTS
               (SELECT 1 FROM edge WHERE src=derived_shortcut.src AND dst=derived_shortcut.dst AND rel='bridge')""")
    db.execute("""INSERT OR IGNORE INTO edge_support SELECT n.id,n.revision,d.src,d.dst,'bridge'
        FROM derived_shortcut d JOIN node n ON n.id=d.via WHERE n.status='ACTIVE'""")
    db.execute("""INSERT OR IGNORE INTO edge_support
        SELECT n.id,n.revision,e.src,e.dst,e.rel FROM edge e JOIN node n
        ON n.id=CASE WHEN substr(e.src,1,1)='E' THEN e.dst ELSE e.src END WHERE n.region!='E'
        AND (e.rel!='bridge' OR NOT EXISTS(SELECT 1 FROM derived_shortcut d
            WHERE d.src=e.src AND d.dst=e.dst AND d.preexisting=0))""")
    for table in ("subject", "change", "network_vector", "network_l1_clock", "network_l1_pending"):
        db.execute(f"DELETE FROM {table} WHERE id IN (SELECT id FROM node WHERE status='INVALIDATED')")
    db.execute("UPDATE node SET body='',subjects='[]' WHERE status='INVALIDATED'")
    db.execute("""DELETE FROM edge_basis WHERE src IN (SELECT id FROM node WHERE status='INVALIDATED')
               OR dst IN (SELECT id FROM node WHERE status='INVALIDATED')""")
    archive_imported(db)
    db.execute("INSERT INTO batch VALUES('support-v1',unixepoch(),?)", (packed({"folded": len(twins)}),))


def archive_imported(db):
    for key, rev in db.execute("""SELECT id,revision FROM node WHERE region!='E'
                                AND status IN ('SUPERSEDED','HISTORICAL')""").fetchall():
        for a, b, rel in release(db, key, rev, set()):
            db.execute(
                """INSERT OR IGNORE INTO edge_basis VALUES(?,?,?,?)""",
                (a, b, rel, packed([{"historical": key, "revision": rev}])),
            )


def redirect(db, aliases, table):
    """Collapse historical duplicates without deleting other owners' facts."""
    # The endpoints are indexed on edge. Find the incident keys once, so a single
    # delivered reply never scans all historic assertions or all support owners.
    db.execute("CREATE TEMP TABLE mr_redirect_edges(src,dst,rel, PRIMARY KEY(src,dst,rel)) WITHOUT ROWID")
    db.execute(f"""INSERT INTO mr_redirect_edges SELECT src,dst,rel FROM edge
                   WHERE src IN {table} OR dst IN {table}""")
    for name, cols in (
        ("edge", "src,dst,rel,bin,w,strength,at,active,direct"),
        ("edge_basis", "src,dst,rel,history"),
        ("edge_support", "src,dst,rel,owner,owner_rev"),
    ):
        where = "(src,dst,rel) IN mr_redirect_edges"
        rows = db.execute(f"SELECT {cols} FROM {name} WHERE {where}").fetchall()
        db.execute(f"DELETE FROM {name} WHERE {where}")
        new = []
        for a, b, r, *rest in rows:
            x, y = aliases.get(a, a), aliases.get(b, b)
            if x == y or r == "same_l1":
                continue
            if name == "edge_support" and rest[0] in aliases:
                continue
            if name == "edge" and a[0] == b[0] and x[0] != y[0] and rest[0] == "inside":
                rest[0] = "cross"
            if name == "edge_basis":
                rest[0] = packed(
                    [
                        {**item, "basis": [aliases.get(v, v) for v in item.get("basis", [])]}
                        for item in json.loads(rest[0])
                    ]
                )
            new.append((x, y, r, *rest))
        db.executemany(
            f"INSERT OR IGNORE INTO {name}({cols}) VALUES({','.join('?' for _ in cols.split(','))})", new
        )
    db.execute("DROP TABLE mr_redirect_edges")
    for name in ("subject", "change", "network_vector", "node"):
        db.execute(f"DELETE FROM {name} WHERE id IN {table}")
