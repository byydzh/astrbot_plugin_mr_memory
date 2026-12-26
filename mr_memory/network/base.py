"""Incremental writes and inspection against the migrated Plan D address space."""

import math
import hashlib
import json
import sqlite3


def packed(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


class Network:
    def __init__(self, db):
        self.db = db
        db.row_factory = sqlite3.Row
        db.execute("pragma foreign_keys=on")
        exists = db.execute("select 1 from sqlite_master where type='table' and name='withdrawn'").fetchone()
        self.withdrawn = {r[0] for r in db.execute("select id from withdrawn")} if exists else set()

    def bindings(self, actor):
        return [
            r[0]
            for r in self.db.execute(
                """WITH RECURSIVE accounts(uid) AS (
            VALUES(?) UNION SELECT i.b FROM identity i JOIN accounts a ON i.a=a.uid
            UNION SELECT i.a FROM identity i JOIN accounts a ON i.b=a.uid) SELECT uid FROM accounts""",
                (actor,),
            )
        ]

    def openings(self, actors, per_actor=4, limit=16, *, recall_clock=False, targets=()):
        order = "mr_recency(n.id,n.at)" if recall_clock else "n.at"
        actors = list(dict.fromkeys(actors))
        if not actors:
            return []
        groups = {a: set(self.bindings(a)) for a in dict.fromkeys([*actors, *targets])}
        other = {uid for a in targets for uid in groups[a]} - groups[actors[0]]
        pages, matched = [], set()
        for actor in actors:
            if actor in matched:
                continue
            group = groups[actor]
            matched.update(group)
            # Fetch the actor's S rows once, regardless of the number of bound accounts.
            rows = self.db.execute(f"""SELECT DISTINCT n.id,n.kind,n.body,n.revision,n.subjects,
                {order},(SELECT count(*) FROM edge e WHERE e.src=n.id AND e.rel IN
                  ('backed_by','witness','interprets','grounded_in','anchor','inherits')
                  AND EXISTS(SELECT 1 FROM node w WHERE w.id=e.dst AND w.status='ACTIVE'))
                FROM subject s JOIN node n ON n.id=s.id
                WHERE s.account IN ({','.join('?' for _ in group)}) AND s.id GLOB 'S|*'
                AND n.status='ACTIVE'""", tuple(group))
            items = []
            for key, kind, body, rev, people, stamp, count in rows:
                pair = actor == actors[0] and bool(other.intersection(json.loads(people)))
                # Logarithmic evidence and revision credit; a heavily cited S can still age out.
                merit = (stamp or 0) / 86400 + math.log2(rev * (1 + count))
                items.append(((pair, merit, key), dict(id=key, kind=kind, preview=body[:220], revision=rev)))
            pages.append([v for _, v in sorted(items, reverse=True)[:per_actor]])
        result = {}
        for i in range(per_actor):
            for page in pages:
                if i < len(page):
                    result[page[i]["id"]] = page[i]
                    if len(result) >= limit:
                        return list(result.values())
        return list(result.values())

    def read(self, key):
        if key in self.withdrawn:
            return None
        r = self.db.execute("select * from node where id=?", (key,)).fetchone()
        if not r or r["status"] == "INVALIDATED":
            return None
        node = dict(r) | {"subjects": json.loads(r["subjects"])}
        if r["status"] in ("HISTORICAL","SUPERSEDED"):
            prev = self.db.execute("SELECT previous FROM change WHERE id=? AND revision=?",
                                   (key,r["revision"])).fetchone()
            node["historical_links"] = (json.loads(prev[0] or "{}").get("links") if prev else None) or [
                list(e) for e in self.db.execute("SELECT src,dst,rel FROM edge_basis WHERE src=?", (key,))]
        return node

    def walk(self, key, start=0, size=12):
        # Stored direction and availability travel with each edge, including source-only links.
        if not self.read(key):
            return []
        rows = self.db.execute(
            """select * from (
            select e.src,e.dst,e.rel,e.bin,e.active,e.direct,n.id,n.kind,n.body,n.revision,n.status
            from edge e join node n on n.id=e.dst where e.src=?
            union all
            select e.src,e.dst,e.rel,e.bin,e.active,e.direct,n.id,n.kind,n.body,n.revision,n.status
            from edge e join node n on n.id=e.src where e.dst=? and e.src<>e.dst)
            where status<>'INVALIDATED' order by active desc,direct desc,src,dst,rel limit ? offset ?""",
            (key, key, min(32, max(1, size)), max(0, start)),
        )
        return [
            {k: v for k, v in dict(r).items() if k != "body"} | {"preview": r["body"][:220]}
            for r in rows
            if r["id"] not in self.withdrawn and r["status"] != "RETRACTED"
        ]

    def apply(self, batch, at, material, old, output):
        """Advance the input cursor and graph as one transaction. Replayed batches are idempotent."""
        digest = hashlib.sha256(packed(material).encode()).hexdigest()
        saved = self.db.execute("select receipt from batch where k=?", (batch,)).fetchone()
        if saved:
            receipt = json.loads(saved[0])
            if receipt["digest"] != digest:
                raise ValueError("Batch ID reused with different input")
            return receipt
        known = set(old)
        changes = output["changes"]
        edges = output["edges"]
        aliases = {}
        if not isinstance(changes, list) or not isinstance(edges, list):
            raise ValueError("Expected change and edge arrays")
        receipt = {
            "digest": digest,
            "input": len(material),
            "old_seen": len(known),
            "edits": [],
            "edges": [],
            "raw": [],
        }
        with self.db:
            previous = (
                self.db.execute(
                    """select id,at from node where region='E' and kind='message'
                and at<=? order by at desc limit 1""",
                    (material[0]["at"],),
                ).fetchone()
                if material
                else None
            )
            for raw in material:
                key = raw["id"]
                if self.read(key):
                    # Live capture publishes L0 before its scheduled consolidation.
                    # The queue transaction checks its revision and consumes it once.
                    existing = self.read(key)
                    if (existing["region"], existing["kind"], existing["at"], existing["subjects"]) != (
                        "E",
                        "message",
                        raw["at"],
                        [raw["uid"]],
                    ):
                        raise ValueError("Original address changed before consolidation: " + key)
                    known.add(key)
                    receipt["raw"].append(key)
                    previous = (key, raw["at"])
                    continue
                self.db.execute(
                    "insert into node values(?,?,?,?,?,?,?,1)",
                    (key, "E", "message", raw["text"], raw["at"], packed([raw["uid"]]), "ACTIVE"),
                )
                self.db.execute("insert into subject values(?,?)", (raw["uid"], key))
                if previous and 0 <= raw["at"] - previous[1] <= 600:
                    self._link(key, previous[0], "adjacent", at, True)
                if raw.get("reply") and self.read(raw["reply"]):
                    self._link(key, raw["reply"], "REPLY_TO", at, True)
                previous = (key, raw["at"])
                known.add(key)
                receipt["raw"].append(key)
            for i, op in enumerate(changes):
                addr = op["id"]
                if addr in aliases:
                    raise ValueError("Repeated local address")
                existing = self.read(addr)
                if existing:
                    if addr not in known or existing["revision"] != op.get("revision"):
                        raise ValueError("Read the current revision before editing " + addr)
                    key, region = addr, existing["region"]
                    if existing["kind"] in ("message", "encounter", "interaction"):
                        raise ValueError("Evidence is immutable")
                else:
                    if not addr.startswith("+") or op.get("region") not in ("M", "S", "K"):
                        raise ValueError("New addresses start with + and require region M, S or K")
                    region = op["region"]
                    key = f"{region}|delta:{batch}:{i+1}"
                basis = op.get("basis", [])
                if not basis or any(b not in known and b not in aliases for b in basis):
                    raise ValueError("A change must cite available evidence")
                if not op.get("text", "").strip() or not isinstance(op.get("subjects", []), list):
                    raise ValueError("Provide text and an array of actual subject IDs")
                subjects = list(dict.fromkeys(op.get("subjects", [])))
                if any(not isinstance(a, str) or not a.strip() for a in subjects):
                    raise ValueError("Invalid subject account")
                status = op.get("status", "ACTIVE")
                if status not in ("ACTIVE", "QUARANTINED", "RETRACTED", "CONFLICTED", "HISTORICAL"):
                    raise ValueError("Invalid status")
                rev = existing["revision"] + 1 if existing else 1
                self.db.execute(
                    "insert into change values(?,?,?,?)",
                    (key, rev, at, packed(existing) if existing else None),
                )
                self.db.execute(
                    """insert into node values(?,?,?,?,?,?,?,?)
                    on conflict(id) do update set body=excluded.body, subjects=excluded.subjects,
                    status=excluded.status,revision=excluded.revision,at=excluded.at""",
                    (
                        key,
                        region,
                        existing["kind"] if existing else op["kind"],
                        op["text"],
                        at,
                        packed(subjects),
                        status,
                        rev,
                    ),
                )
                self.db.execute("delete from subject where id=?", (key,))
                self.db.executemany("insert into subject values(?,?)", [(u, key) for u in subjects])
                if status in ("RETRACTED", "HISTORICAL"):
                    basis = []
                for b in basis:
                    self._link(key, aliases.get(b, b), "formed_from", at, True)
                aliases[addr] = key
                receipt["edits"].append({"id": key, "revision": rev, "status": status})
            for edge in edges:
                endpoints = [aliases.get(edge[side], edge[side]) for side in ("source", "target")]
                if any(k not in known and k not in aliases.values() for k in endpoints):
                    raise ValueError("Edge endpoint outside the visible neighborhood")
                if not isinstance(edge["relation"], str) or not edge["relation"].strip():
                    raise ValueError("Empty relation")
                self._link(*endpoints, edge["relation"], at, False, edge.get("effect") == "limits")
                receipt["edges"].append([*endpoints, edge["relation"]])
            self.db.execute("insert into batch values(?,?,?)", (batch, at, packed(receipt)))
        return receipt

    def _link(self, source, target, relation, at, direct, negative=False):
        if source == target:
            raise ValueError("Self link")
        slot = "negative" if negative else "inside" if source[0] == target[0] else "cross"
        self.db.execute(
            "insert or ignore into edge values(?,?,?,?,?,?,?,?,?)",
            (source, target, relation, slot, 1.0, 1, at, 1, int(direct)),
        )
