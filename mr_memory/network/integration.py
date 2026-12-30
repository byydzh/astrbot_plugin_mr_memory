"""Night packets for the operator-selected extraction batch. Alias names exist only in the packet, not in the graph."""

import json
from itertools import groupby
import numpy as np

from .base import packed
from .graph import L1
from .history_time import recall_times
from .recall_view import prose
from .storage import opened


class StaleMaterial(RuntimeError):
    """This work must be reopened against the current evidence."""


def candidates(db, ops, vectors, traces):
    net = opened(db)
    keys, tags, matrix, dates = [], [], [], []
    recall_times(db)
    for key, kind, subjects, blob, stamp in db.execute("""SELECT n.id,n.kind,n.subjects,v.vector,mr_recency(n.id,n.at)
        FROM node n JOIN network_vector v ON v.id=n.id AND v.revision=n.revision
        WHERE n.region!='E' AND n.status IN ('ACTIVE','CONFLICTED') AND n.id NOT IN
        (SELECT id FROM network_l1_pending) ORDER BY n.id"""):
        keys.append(key)
        dates.append(stamp or 0)
        tags.append((kind, set(json.loads(subjects))))
        matrix.append(np.frombuffer(blob, dtype="<f4"))
    pos = {k: i for i, k in enumerate(keys)}
    matrix = np.asarray(matrix)
    matches = {}
    for op, queries in zip(ops, vectors, strict=True):
        if not keys:
            matches[op["id"]] = []
            continue
        # A strong match for one cue must not erase another cue.
        scores = matrix @ np.asarray(queries, dtype="<f4").T
        groups = {tuple(sorted(net.bindings(a))) for a in op["subjects"]}
        who = {u for group in groups for u in group}

        def leaders(indices):
            pool = sorted(indices)
            if not pool:
                return []
            values = scores[pool]
            return [i for i, hit in zip(pool, (values == values.max(axis=0)).any(axis=1)) if hit]

        def social_history(pool):
            # Keep the current interpretation and progressively closer earlier
            # matches for each cue. Several revisions may share the same clock.
            earlier = sorted(pool, key=dates.__getitem__, reverse=True)
            best = np.full(scores.shape[1], -np.inf)
            for _, group in groupby(earlier, key=dates.__getitem__):
                indices = list(group)
                values = scores[indices]
                peak = values.max(axis=0)
                for i, hit in zip(indices, ((values == peak) & (peak > best)).any(axis=1)):
                    if hit:
                        yield i
                best = np.maximum(best, peak)

        reads, hits = set(), set()
        for rid in op["runs"]:
            t = traces.get(rid, {})
            for field, into in (("read", reads), ("hits", hits)):
                for k in t.get(field, []):
                    if (
                        k not in pos
                        and k.startswith("K|")
                        and "M" + k[1:] in pos
                        and tags[pos["M" + k[1:]]][0] in L1
                    ):
                        k = "M" + k[1:]
                    if k in pos:
                        into.add(pos[k])
        linked = {
            pos[k]
            for b in op["replies"]
            for (k,) in db.execute("SELECT src FROM edge WHERE dst=? AND rel='source'", (b,))
            if k in pos
        }
        people = {i for i, k in enumerate(keys) if k[0] == "S" and who & tags[i][1]}
        by_person = [{i for i in people if tags[i][1].intersection(group)} for group in sorted(groups)]
        pairs = {i for i in people if sum(i in pool for pool in by_person) > 1}
        earlier = {i for i, k in enumerate(keys) if k.split("|", 1)[1].startswith(op["cohort"])
                   and who & tags[i][1]}
        # Explicit testimony and the real trace are never subject to a similarity cut.
        found = sorted(linked | reads | hits)
        for pool in [pairs, *by_person]:
            found.extend(social_history(pool))
        for pool in (range(len(keys)), earlier, [i for i, (kind, _) in enumerate(tags) if kind in L1]):
            found.extend(leaders(pool))
        matches[op["id"]] = list(dict.fromkeys(keys[i] for i in found))
    return matches


def packet(db, ops, matches, traces, extra=(), width=220):
    net = opened(db)
    ids = {f"m{i}": op["id"] for i, op in enumerate(ops, 1)}
    names = {k: v for v, k in ids.items()}
    raws, prior, links = {}, {}, []

    def offer(k):
        if k not in names:
            n = net.read(k)
            if not n or n["status"] in ("RETRACTED", "INVALIDATED"):
                return None
            if k.startswith("E|message:"):
                h = "r" + str(len(raws) + 1)
                row = db.execute(
                    """SELECT m.id,a.token,m.sender_name,m.role,m.sent_at,m.plain_text
                        FROM messages m LEFT JOIN network_account a ON m.sender_id=a.account
                        WHERE m.id=? AND m.is_deleted=0""",
                    (k[10:],),
                ).fetchone()
                if not row:
                    return None
                raws[h] = [*row[:-1], prose(row[-1], None if k in extra else width)]
            else:
                h = "o" + str(len(prior) + 1)
                prior[h] = [
                    n["region"],
                    n["kind"],
                    n["revision"],
                    n["status"],
                    n["subjects"],
                    prose(n["body"], None if k in extra else width),
                ]
            names[k] = h
            ids[h] = k
        return names[k]

    def replies(h, k):
        for col, other in (("src", "dst"), ("dst", "src")):
            for (z,) in db.execute(
                f"""SELECT {other} FROM edge WHERE {col}=? AND rel IN
                    ('REPLY_TO','RESPONDS_TO','reply_to') ORDER BY at""", (k,)):
                if peer := offer(z):
                    links.append([h, "回复", peer] if col == "src" else [peer, "回复", h])

    today = []
    reflection = {}
    focus = {}
    more = {}
    deferred = {}
    for op in ops:
        # The full episode is already in this packet. Keep all source addresses,
        # and share a single copy of each delivered answer and subsequent comment.
        origins = op["basis"]
        refs = list(filter(None, map(offer, origins)))
        old = matches[op["id"]]
        focus.update(dict.fromkeys(old))
        today.append(
            [
                names[op["id"]],
                op["kind"],
                op["revision"],
                op["subjects"],
                op["text"],
                refs,
                list(filter(None, map(offer, old))),
                op["runs"],
            ]
        )
        for rid in op["runs"]:
            if rid in traces:
                row = traces[rid]

                def cite(event):
                    key = offer(f"E|message:{event[0]}")
                    if key and key in raws:
                        raws[key][-1] = max(raws[key][-1], prose(event[-1]), key=len)
                    return key

                touched = []
                for x in dict.fromkeys([*row["read"], *row["hits"]]):
                    # Recorded E reads have no upper-layer embedding. Resolve the historic
                    # mirror name only if it maps to the canonical L1 in this lookup.
                    addr = x
                    if x.startswith("K|") and not net.read(x) and "M" + x[1:] in old:
                        if net.read("M" + x[1:])["kind"] in L1:
                            addr = "M" + x[1:]
                    if handle := offer(addr):
                        touched.append(handle)
                if rid in reflection:
                    touched = list(dict.fromkeys(reflection[rid][3] + touched))
                reflection[rid] = [
                    row["handoff"],
                    list(map(cite, row["answer"])),
                    list(map(cite, row["feedback"])),
                    touched,
                ]
    focus.update(dict.fromkeys(extra))
    for k in focus:
        h = offer(k)
        if not h:
            continue
        if k.startswith("E|message:"):
            replies(h, k)
            if k not in extra:
                continue
        # Every direct dependency is addressable. Leave the original IDs compact
        # until the reader opens the supporting episode or a particular witness.
        for a, rel in db.execute(
            """SELECT e.src,e.rel FROM edge e JOIN node n ON n.id=e.src
               WHERE e.dst=? AND n.status IN ('ACTIVE','CONFLICTED') AND n.region!='E'
               AND (e.rel IN ('anchor','inherited_anchor','backed_by','inherits','interprets',
                    'grounded_in','formed_from','recalls','source','witness') OR e.bin='negative'
                    OR e.direct OR ?) ORDER BY e.src,e.rel""", (k, k in extra)):
            if src := offer(a):
                links.append([src, rel, h])
        for b, rel, slot in db.execute(
            """SELECT e.dst,e.rel,e.bin FROM edge e JOIN node n ON n.id=e.dst
               WHERE e.src=? AND n.status NOT IN ('INVALIDATED','RETRACTED')
               ORDER BY n.at,e.dst,e.rel""", (k,)):
            if k not in extra and b not in names and slot != "negative":
                if b.startswith("E|message:"):
                    more.setdefault(h, []).append(int(b[10:]))
                else:
                    counts = deferred.setdefault(h, {})
                    counts[rel] = counts.get(rel, 0) + 1
            elif dest := offer(b):
                links.append([h, rel, dest])
                if b.startswith("E|message:"):
                    replies(dest, b)
    data = {
        "当夜[地址,类型,版本,主体,经历,依据,查到的旧址,反思编号]": today,
        "旧图[区,类型,版本,状态,主体,正文]": prior,
        "证据[消息号,主体,名,身份,时间,正文]": raws,
        "关系": list(dict.fromkeys(map(tuple, links))),
        "更多原话号(用E加数字查阅)": more,
        "反思[当时交付,实际回答,随后原话,当时触及]": reflection,
    }
    if deferred:
        data["其余出边(用起点短地址inspect展开)"] = deferred
    if extra:
        data["查旧补充"] = [names[k] for k in extra if k in names]
    return data, ids


def material_state(db, addresses):
    """Track the versions and identity links actually used, including unchanged E evidence."""
    versions = {}
    people = set()
    for key, rev, status, actors in db.execute(
        """SELECT id,revision,status,subjects FROM node
           WHERE id IN (SELECT value FROM json_each(?)) AND status!='INVALIDATED'
           AND id NOT IN withdrawn""", (packed(list(addresses)),)
    ):
        versions[key] = (rev, status)
        people.update(json.loads(actors))
    links = [(a, b) for a, b in db.execute("SELECT a,b FROM identity ORDER BY a,b")
             if a in people or b in people]
    return versions, links


def bundle(store, ops, matches, traces, extra=()):
    data, ids = packet(store.db, ops, matches, traces, extra)
    used = set(ids.values()) | {k for op in ops for k in op["basis"]}
    state = material_state(store.db, used)
    if used != state[0].keys() or any(state[0][op["id"]] != (op["revision"], "ACTIVE") for op in ops):
        raise StaleMaterial("整理材料已变更，须重新取材")
    return data, ids, state


def nearest_old(store, vector, seen=()):
    q = np.asarray(vector, dtype="<f4")
    rows = store.db.execute("""SELECT v.id,v.vector FROM network_vector v
        JOIN node n ON n.id=v.id AND n.revision=v.revision
        WHERE n.status IN ('ACTIVE','CONFLICTED') AND n.id NOT IN
        (SELECT id FROM network_l1_pending)""")
    # Repeating a query continues through the remaining graph in each region.
    ranked = {}
    for k, v in rows:
        if k not in seen:
            score = float(q @ np.frombuffer(v, dtype="<f4"))
            ranked.setdefault(k[0], []).append((score, k))
    result = []
    for group in ranked.values():
        best = max(s for s, _ in group)
        result.extend(k for s, k in group if s == best)
    return result
