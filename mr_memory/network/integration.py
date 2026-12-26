"""Bounded night packets. Alias names exist only in the packet, not in the graph."""

import json
import numpy as np

from .base import packed
from .graph import L1
from .recall_view import prose
from .storage import opened

LIMIT = 24000


def candidates(db, ops, vectors, traces):
    net = opened(db)
    keys, tags, matrix = [], [], []
    for key, kind, subjects, blob in db.execute("""SELECT n.id,n.kind,n.subjects,v.vector
        FROM node n JOIN network_vector v ON v.id=n.id AND v.revision=n.revision
        WHERE n.region!='E' AND n.status IN ('ACTIVE','CONFLICTED') AND n.id NOT IN
        (SELECT id FROM network_l1_pending) ORDER BY n.id"""):
        keys.append(key)
        tags.append((kind, set(json.loads(subjects))))
        matrix.append(np.frombuffer(blob, dtype="<f4"))
    pos = {k: i for i, k in enumerate(keys)}
    matrix = np.asarray(matrix)
    matches = {}
    for op, queries in zip(ops, vectors, strict=True):
        if not keys:
            matches[op["id"]] = []
            continue
        sims = (matrix @ np.asarray(queries, dtype="<f4").T).max(axis=1)
        order = np.argsort(-sims, kind="stable")
        who = {u for a in op["subjects"] for u in net.bindings(a)}
        # Rank in this scope and embedding space, combining semantic order with
        # evidence from the real exchange. No type or participant has a fixed score.
        rank = np.empty(len(order), dtype=int)
        rank[order] = np.arange(len(order))

        def nearest(indices, n=1):
            return sorted(set(indices), key=rank.__getitem__)[:n]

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
        people = [i for i in order if keys[i][0] == "S" and who & tags[i][1]]
        pairs = [i for i in people if len(who & tags[i][1]) >= 2]
        earlier = [i for i in order if keys[i].split("|", 1)[1].startswith(op["cohort"]) and who & tags[i][1]]
        # A single hit on a later summary must not hide the episode it came from.
        original = next((i for i in order if tags[i][0] in L1), None)
        # Top two global candidates plus direct grounding in the addressed interaction,
        # recorded recall, prior packets and the actual reply chain. Surface multiple
        # existing S interpretations for the involved subjects so fragmented duplicates
        # can be seen together and consolidated instead of spawning new copies.
        found = [
            *order[:2],
            *nearest(linked),
            *nearest(reads or hits),
            *nearest(pairs, 2),
            *nearest(people, 3),
            *nearest(earlier),
            *([original] if original is not None else []),
        ]
        matches[op["id"]] = list(dict.fromkeys(keys[i] for i in found))
    return matches


def cluster(ops, matches):
    pending = ops.copy()
    group = [pending.pop(0)]
    while pending and len(group) < 12:
        seen = {k for op in group for k in matches[op["id"]][:2]}
        people = {s for op in group for s in op["subjects"]}
        refs = {b for op in group for b in op["basis"] + op["replies"]}

        def affinity(op):
            return (
                len(refs.intersection(op["basis"] + op["replies"])),
                len(seen.intersection(matches[op["id"]][:2])),
                len(people.intersection(op["subjects"])),
            )

        nxt = max(pending, key=affinity)
        pending.remove(nxt)
        group.append(nxt)
    return group


def packet(db, ops, matches, traces, extra=(), width=90):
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
                raws[h] = [*row[:-1], prose(row[-1], 1600 if k in extra else width)]
            else:
                h = "o" + str(len(prior) + 1)
                prior[h] = [
                    n["region"],
                    n["kind"],
                    n["revision"],
                    n["status"],
                    n["subjects"],
                    prose(n["body"], 1200 if k in extra else width * 2 if k in focus else width),
                ]
            names[k] = h
            ids[h] = k
        return names[k]

    today = []
    reflection = {}
    focus = dict.fromkeys(extra)
    more = {}
    for op in ops:
        # The full episode is already in this packet. Keep all source addresses,
        # and share a single copy of each delivered answer and subsequent comment.
        origins = op["basis"]
        refs = list(filter(None, map(offer, origins[:2])))
        if len(origins) > 2:
            more[names[op["id"]]] = [int(k[10:]) for k in origins[2:]]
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
                        raws[key][-1] = max(raws[key][-1], prose(event[-1], width * 3), key=len)
                    return key

                touched = [offer(x) for x in old if x in row["read"] + row["hits"]]
                reflection[rid] = [
                    prose(row["handoff"], width * 3),
                    list(map(cite, row["answer"])),
                    list(map(cite, row["feedback"])),
                    touched,
                ]
    for k in focus:
        h = offer(k)
        if not h:
            continue
        for a, rel in db.execute(
            """SELECT e.src,e.rel FROM edge e JOIN node n ON n.id=e.src
                 WHERE e.dst=? AND n.status IN ('ACTIVE','CONFLICTED') AND n.region!='E'
                 AND (e.active OR e.rel IN ('anchor','backed_by','inherits','interprets','grounded_in'))
                 AND n.kind NOT IN ('episode','semantic','event') ORDER BY e.active DESC,e.src""",
            (k,),
        ):
            links.append([offer(a), prose(rel, 40), h])
        if k[0] not in "MS" and k not in extra:
            continue
        refs = db.execute(
            """SELECT e.dst,e.rel FROM edge e JOIN node n ON n.id=e.dst
              WHERE e.src=? AND e.rel IN ('source','witness','backed_by','anchor','interprets','grounded_in','corrects','recalls','formed_from')
              AND n.status!='INVALIDATED' ORDER BY e.direct DESC,e.active DESC,n.at DESC,e.dst""",
            (k,),
        ).fetchall()
        # Denormalised witnesses can number in the hundreds. Preserve direct source IDs
        # for inspection; pack the primary originals together with their reply chain.
        sources = [(b, rel) for b, rel in refs if b.startswith("E|message:")]
        # A social understanding can cite an episode instead of denormalising
        # its witnesses. Bring the cited episode and direct testimony together.
        if not sources:
            for b, rel in refs:
                if (
                    b.startswith("M|")
                    and db.execute("SELECT 1 FROM edge WHERE src=? AND rel='source'", (b,)).fetchone()
                    and (parent := offer(b))
                ):
                    links.append([h, rel, parent])
                    sources = list(
                        db.execute(
                            "SELECT dst,rel FROM edge WHERE src=? AND rel='source' AND dst LIKE 'E|message:%' ORDER BY at DESC,dst",
                            (b,),
                        )
                    )
                    if sources:
                        h = parent
                        break
        count = 8 if k in extra else 2
        if len(sources) > count:
            more[h] = [int(b[10:]) for b, _ in sources[count:]]
        for b, rel in sources[:count]:
            if dest := offer(b):
                links.append([h, rel, dest])
                for col, other in (("src", "dst"), ("dst", "src")):
                    for (z,) in db.execute(
                        f"""SELECT {other} FROM edge WHERE {col}=? AND rel IN
                          ('REPLY_TO','RESPONDS_TO','reply_to') ORDER BY at LIMIT 2""",
                        (b,),
                    ):
                        if peer := offer(z):
                            links.append([dest, "回复", peer] if col == "src" else [peer, "回复", dest])
    data = {
        "当夜[地址,类型,版本,主体,经历,依据,查到的旧址,反思编号]": today,
        "旧图[区,类型,版本,状态,主体,正文]": prior,
        "证据[消息号,主体,名,身份,时间,正文]": raws,
        "关系": links,
        "更多原话号(用E加数字查阅)": more,
        "反思[当时交付,实际回答,随后原话,当时触及]": reflection,
    }
    if extra:
        data["查旧补充"] = [names[k] for k in extra if k in names]
    return data, ids


def bundle(store, ops, vectors, traces, extra=()):
    matches = candidates(store.db, ops, vectors, traces)
    group = ops if extra else cluster(ops, matches)
    while True:
        data, ids = packet(store.db, group, matches, traces, extra)
        if len(packed(data)) <= LIMIT:
            return group, data, ids
        if len(group) == 1 or extra:
            for width in (62, 36, 18):
                data, ids = packet(store.db, group, matches, traces, extra, width)
                if len(packed(data)) <= LIMIT:
                    return group, data, ids
            raise ValueError("单项材料超过整合上限，保持待处理")
        group = group[: (len(group) + 1) // 2]
