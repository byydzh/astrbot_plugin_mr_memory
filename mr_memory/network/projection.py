"""Route live relations independently. The reader, not a degree cap, budgets previews."""

# The same predicate applies to the full rebuild and each incident edge.
# Withdrawing a message also invalidates it and its dependent nodes.
_ELIGIBLE = """bin!='source_only' AND src<>dst
    AND EXISTS (SELECT 1 FROM node WHERE id=edge.src AND status IN ('ACTIVE','CONFLICTED'))
    AND EXISTS (SELECT 1 FROM node WHERE id=edge.dst AND status IN ('ACTIVE','CONFLICTED'))"""


def rebuild(db):
    return db.execute(f"UPDATE edge SET active=({_ELIGIBLE}) WHERE active!=({_ELIGIBLE})").rowcount


def full(db, write=False):
    selected = set()
    changed = 0
    for a, b, rel, was, on in db.execute(f"SELECT src,dst,rel,active,{_ELIGIBLE} FROM edge"):
        if on:
            selected.add((a, b, rel))
        changed += was != on
    if write and changed:
        rebuild(db)
    return selected, changed


def repair(db, touched):
    """Changing endpoints cannot displace unrelated links, even at a hub."""
    examined = 0
    changes = []
    for key in touched:
        for a, b, rel, was, on in db.execute(
            f"SELECT src,dst,rel,active,{_ELIGIBLE} FROM edge WHERE src=? OR dst=?", (key, key)
        ):
            if a != key and a in touched:
                continue
            examined += 1
            if was != on:
                changes.append((on, a, b, rel))
    db.executemany("UPDATE edge SET active=? WHERE src=? AND dst=? AND rel=?", changes)
    return {"examined": examined, "changed": len(changes)}
