"""Persist semantic writes and derive the routing table in the same SQLite transaction."""

import json
from .base import Network, packed
from .support import advance, release, retire, support
from .projection import month_ranks, repair, full

L1 = {"episode", "event", "semantic"}
KINDS = {
    "M": L1 | {"bridge", "field"},
    "K": {"content", "scope", "veto"},
    "S": {
        "observation",
        "understanding",
        "situated_knowledge",
        "relationship",
        "atmosphere",
        "familiarity",
        "longitudinal_familiarity",
        "shared_social_state",
        "shared_social_state_verified",
    },
}


NEGATIVE = ("limits", "counterexample", "local_veto", "corrects", "disputes")


def prepare(db):
    db.execute("create index if not exists routing_far on edge(strength,at) where bin='far'")
    db.execute("UPDATE edge SET bin='negative' WHERE rel IN (?,?,?,?,?)", NEGATIVE)
    db.execute("""UPDATE edge SET bin='source_only' WHERE bin<>'negative'
        AND rel IN ('witness','backed_by') AND dst LIKE 'E|%'""")
    db.execute("""UPDATE edge SET bin=CASE WHEN substr(src,1,1)=substr(dst,1,1)
        THEN 'inside' ELSE 'cross' END WHERE bin='source_only'
        AND NOT(rel IN ('witness','backed_by') AND dst LIKE 'E|%')""")
    return full(db, write=True)[1]


class Graph(Network):
    def project_claims(self, rec, ops, lookup, at):
        pass

    def _link(self, a, b, rel, at, direct, negative=False):
        if a == b:
            raise ValueError("Self link")
        self.touched.update((a, b))
        raw = b.startswith("E|message:")
        kind = self.db.execute("select kind from node where id=?", (a,)).fetchone()[0]
        if rel == "formed_from":
            rel = ("source" if a[0] == "M" and kind in L1 else "witness") if raw else "grounded_in"
        slot = (
            "negative"
            if negative or rel in NEGATIVE
            else "cross" if a[0] != b[0] else "inside"
        )
        if slot != "negative" and rel in ("witness", "backed_by") and b.startswith("E|"):
            slot = "source_only"
        if slot != "negative" and rel == "bridge" and a[0] == b[0] == "M":
            slot = "far"
        weight, strength = (
            (0.6, 0)
            if rel == "adjacent"
            else (1.0, 3) if rel in ("source", "REPLY_TO") else (0.85, 1)
        )
        self.db.execute(
            """insert into edge values(?,?,?,?,?,?,?,0,?) on conflict(src,dst,rel) do update set
            bin=excluded.bin,strength=max(edge.strength,excluded.strength),at=max(edge.at,excluded.at),direct=max(edge.direct,excluded.direct)""",
            (a, b, rel, slot, weight, strength, at, int(direct and rel != "adjacent")),
        )

        support(self.db, a, b, rel, getattr(self, "_owner", None))

    def apply(self, batch, at, material, old, ops):
        existing = self.db.execute("select 1 from batch where k=?", (batch,)).fetchone()
        if existing:
            return super().apply(batch, at, material, old, ops)
        self.touched = set()
        far = month_ranks(self.db)
        with self.db:
            for edge in ops["edges"]:
                if edge.get("relation") == "same_l1" or all(edge[k].startswith("E|") for k in ("source", "target")):
                    raise ValueError("Model relations require an interpretation and cannot create L1 mirrors")
            former = {}
            for op in ops["changes"]:
                prev = self.read(op["id"])
                region = prev["region"] if prev else op.get("region")
                kind = op.get("kind", prev["kind"] if prev else None)
                if kind not in KINDS.get(region, set()):
                    raise ValueError(f"Unknown or immutable {region}/{kind}")
                if prev and region == "M" and (kind in L1) != (prev["kind"] in L1):
                    raise ValueError("Keep the shared L1 address; create an abstraction supported by it")
                if prev:
                    former[prev["id"]] = release(self.db, prev["id"], prev["revision"], self.touched)
            rec = super().apply(batch, at, material, old, ops)
            lookup = {op["id"]: e["id"] for op, e in zip(ops["changes"], rec["edits"], strict=True)}
            rec["retired"] = []
            for op, edit in zip(ops["changes"], rec["edits"], strict=True):
                key = edit["id"]
                self.touched.add(key)
                if op.get("kind"):
                    self.db.execute("update node set kind=? where id=?", (op["kind"], key))
                if key in former:
                    self.db.execute("""UPDATE change SET previous=json_set(previous,'$.links',json(?))
                        WHERE id=? AND revision=?""", (packed(former[key]), key, edit["revision"]))
            for edge in ops["edges"]:
                k = tuple(lookup.get(edge[s], edge[s]) for s in ("source", "target")) + (edge["relation"],)
                if k[2] == "supersedes":
                    if k[1] in lookup.values() or k[0][0] == "E" or self.read(k[0])["status"] != "ACTIVE":
                        raise ValueError("Replacement needs an active successor and an unedited predecessor")
                    rec["retired"].append(retire(self.db, k[1], at, self.touched))
                evidence = [lookup.get(x, x) for x in edge.get("basis", [])]
                if not evidence:
                    evidence = list(
                        dict.fromkeys(
                            lookup.get(b, b)
                            for op in ops["changes"]
                            if lookup[op["id"]] in k[:2]
                            for b in op["basis"]
                        )
                    )
                allowed = set(old) | set(rec["raw"]) | set(lookup.values())
                if not evidence or not set(evidence) <= allowed:
                    raise ValueError("Relation needs available evidence")
                v = self.db.execute(
                    "select history from edge_basis where src=? and dst=? and rel=?", k
                ).fetchone()
                history = json.loads(v[0]) if v else []
                history.append({"batch": batch, "basis": evidence})
                self.db.execute("insert or replace into edge_basis values(?,?,?,?)", (*k, packed(history)))
                self.db.execute(
                    "update edge set strength=max(strength,?),direct=max(direct,?) where src=? and dst=? and rel=?",
                    (len(set(evidence)), int(any(i.startswith("E|message:") for i in evidence)), *k),
                )
            if rec["edits"] or rec["edges"]:
                advance(self.db)
            self.project_claims(rec, ops, lookup, at)
            rec["projection"] = repair(self.db, self.touched, far)
            self.db.execute("update batch set receipt=? where k=?", (packed(rec), batch))
        return rec
